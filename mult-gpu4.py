from data_loaders import *
from options import parse_args
from my_train_test_sota import train, test
import pickle
import matplotlib.pyplot as plt
import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import gc
def process_fold(l, k, datapath, opt,result_path):
    s=[l,l+1,l+2,l+3,l+4]
    # s=[l,l,l,l,l]
    if k==1 :
        gpu_id,p=2,s[0]
    elif k==4:
        gpu_id,p = 3,s[3]
    elif k==2:
        # gpu_id,p=0,s[1]
        gpu_id,p=1,s[1]
    elif k==5:
        gpu_id,p=2,s[4]
    else:
        gpu_id,p=1,s[2]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"为第 {k} 折分配 GPU {gpu_id}")
    with open(datapath, 'rb') as file:
        data_cv = pickle.load(file)
        data_cv_splits = data_cv['cv_splits']
        data=data_cv_splits[1]#1
        # 训练模型
        split = ['train_HE', 'train_HE_20x', 'test_HE', 'test_HE_20x', 'test_HE', 'test_HE_20x']

        (model_best, optimizer, metric_logger, pred_train, pred_test, n, epoch_best, auc_best,
         accuracy_best, precision_best, sensitivity_best, specificity_best, f1_best,train_char,s0,s1,s2,s3,train_id)\
            = train(p, k,l, opt, data, device, split)
        train_info = (f'seed:{p} lr:{0.01} fold:{k} epoch_best:{epoch_best} {auc_best:.3f} {accuracy_best:.3f}'
                      f' {sensitivity_best:.3f} {precision_best:.3f} {f1_best:.3f} {s0:.3f} {s1:.3f} {s2:.3f} {s3:.3f}')
        with open('log6.txt', 'a') as f:
             print(train_info, file=f)

        #内部集训练
        # os.makedirs(opt.model_save+'/924/924_7_1_2/manual_5/dua_best_model', exist_ok=True)#332
        os.makedirs(opt.model_save+'/924/sota_transmil/2', exist_ok=True)#332
        with open(opt.model_save+'/924/sota_transmil/2'+str(k)+'.pkl', 'wb') as f:
            pickle.dump(model_best, f)

        epochs_list = range(opt.epoch_count, opt.niter + opt.niter_decay + 1)
        plt.figure(figsize=(24, 16))
        for i, metric in enumerate(['loss', 'accuracy', 'precision', 'sensitivity', 'specificity', 'f1']):
        # for i, metric in enumerate(['loss_all','loss_hard','loss_task','loss_mac','loss_mic','loss_test']):
            plt.subplot(2, 3, i + 1)
            # plt.plot(epochs_list, metric_logger['loss'][metric],label=metric)
            plt.plot(epochs_list, metric_logger['train'][metric], label='Training_' + metric)
            plt.plot(epochs_list, metric_logger['test'][metric], label='Validation_' + metric)
            plt.legend()
            plt.title(metric)
            plt.grid(True)
            plt.xticks(range(epochs_list[0], epochs_list[-1] + 1, 5))
        os.makedirs(os.path.join(result_path, opt.exp_name, opt.model_name), exist_ok=True)
        plt.savefig(os.path.join(result_path, opt.exp_name, opt.model_name, 'loss_%d_fold.png' % k), dpi=300)
        plt.close()
        pred_train_np = np.array(pred_train[0])
        df2 = pd.DataFrame({'labels': pred_train_np[:, 0], 'class0': pred_train_np[:, 1], 'class1': pred_train_np[:, 2], 'class2': pred_train_np[:, 3],'class3': pred_train_np[:, 4],'id':train_id})
        df2.to_excel(os.path.join(result_path, "%d-fold_train.xlsx" % k), index=0, header=1)


        pred_test_np = np.array(pred_test[0])
        df = pd.DataFrame({'labels': pred_test_np[:, 0], 'class0': pred_test_np[:, 1], 'class1': pred_test_np[:, 2], 'class2': pred_test_np[:, 3], 'class3': pred_test_np[:, 4]})
        df.to_excel(os.path.join(result_path, "%d-fold_val.xlsx" % k), index=0, header=1)

        # 测试模型
        _, pred_val_best, _, _, _, _, char_string_dict_val, _, _,_,_,_,_,_= test(opt, model_best,data, split[2],split[3], device)
        _, pred_test_best, _, _, _, _, char_string_dict_test, _, _,id,_,_,_,_= test(opt,model_best,data, split[4],split[5],device)
        pred_val_best_np = np.array(pred_val_best)
        df3 = pd.DataFrame(
            {'labels': pred_val_best_np[:, 0], 'class0': pred_val_best_np[:, 1], 'class1': pred_val_best_np[:, 2],'class2': pred_val_best_np[:, 3],'class3': pred_val_best_np[:, 4]})
        df3.to_excel(os.path.join(result_path, "%d-fold_val_best.xlsx" % k), index=0, header=1)
        pred_test_best_np = np.array(pred_test_best)
        df4 = pd.DataFrame(
            {'labels': pred_test_best_np[:, 0], 'class0': pred_test_best_np[:, 1], 'class1': pred_test_best_np[:, 2],'class2': pred_test_best_np[:, 3],'class3': pred_test_best_np[:, 4],'id':np.array(id)})
        df4.to_excel(os.path.join(result_path, "%d-fold_test_best.xlsx" % k), index=0, header=1)

        return train_info


opt = parse_args()
# datatype2=opt.datatype2
for i in ['../../924/924_7_1_2/manual_5']:
    datatype2=f"{i}.pkl"
    for l in [13]:
        result_path = os.path.join(opt.results,'924','sota_transmil','2',str(l))
        # print(result_path)
        os.makedirs(result_path, exist_ok=True)
        train_info_list = []  # 创建空列表存储训练信息p
        results = Parallel(n_jobs=5)(delayed(process_fold)(l, k, datatype2, opt,result_path) for k in [1,2,3,4,5])

        for k, train_info in enumerate(results):
            train_info_list.append(train_info)  # 将训练信息添加到列表中
            print(train_info)  # 打印每个折的训练信息
        del results
        del train_info_list
        gc.collect()
