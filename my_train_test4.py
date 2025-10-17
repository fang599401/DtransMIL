import random

# from networkx.algorithms.isomorphism.tests.test_vf2pp import labels_many
from sklearn import metrics
from tqdm import tqdm
import torch.backends.cudnn as cudnn

# from coda.ctl.test4 import features
from model import *
from torch.utils.data import DataLoader
from data_loaders import *
from utils import *
import gc
from torch.optim.lr_scheduler import LambdaLR
from TransMIL2 import *
from sklearn.metrics import confusion_matrix,roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from torch import nn
from copy import deepcopy
# from scipy import interp
import warnings
warnings.filterwarnings("ignore")
def train(p,k,l,opt,data,device,split):
    cudnn.deterministic = True
    seed=p
    torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    model = HE_model2(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.5, betas=(0.9, 0.999), eps=1e-08,weight_decay=0, amsgrad=True)
    print("Number of Trainable Parameters: %d" % count_parameters(model))
    custom_data_loader_10x = Dataset_loader(data, split=split[0])
    train_loader_10x = DataLoader(dataset = custom_data_loader_10x, batch_size =  1, shuffle = False)# len(custom_data_loader)
    custom_data_loader_20x = Dataset_loader(data, split=split[1])
    train_loader_20x = DataLoader(dataset = custom_data_loader_20x, batch_size =  1, shuffle = False)# len(custom_data_loader)
    scheduler = LambdaLR(optimizer, lr_lambda)
    criterion = nn.CrossEntropyLoss()
    pred_train2, pred_test2,train_ids = [], [],[]
    metric_logger = {
        'train': {'loss': [], 'accuracy': [], 'precision': [], 'sensitivity': [], 'specificity': [], 'f1': []},
        'test': {'loss': [], 'accuracy': [], 'precision': [], 'sensitivity': [], 'specificity': [], 'f1': []},
        'loss': {'loss_all': [], 'loss_hard': [], 'loss_task': [], 'loss_mac': [], 'loss_mic': [], 'loss_test': []}}
    auc_best,auc_little_best ,auc_big_best,s0_best,s1_best,s2_best,s3_best= 0,0,0,0,0,0,0
    epoch_best,epoch1,epoch2,a1,a2,accuracy_best,precision_best,sensitivity_best, specificity_best,f1_best=0,0,0,0,0,0,0,0,0,0
    model_best = None
    min_val_loss = np.inf
    delay = 0
    n=0
    train_char={}
    for epoch in tqdm(range(opt.epoch_count, opt.niter+opt.niter_decay+1), desc='Training Progress', dynamic_ncols=True):
        model.train()
        loss_epoch = 0
        gc.collect()#内存回收
        all_labels=[]
        all_scores=[]
        train_ids = []
        char_string_dict = {}
        for batch_idx, ((id, data_10x, labels), (_,data_20x,_)) in enumerate(zip(train_loader_10x, train_loader_20x)):
            data_10x = data_10x.to(device)
            data_20x = data_20x.to(device)
            labels = labels.to(device).long()
            output = model(data_10x,data_20x)
            outputs_prob=output
            loss = f1_loss(outputs_prob, labels)
            # loss =  criterion(outputs_prob, labels)
            loss = loss / len(custom_data_loader_10x)# 2. backward
            loss_epoch += loss.data.item()
            loss.backward()
            if (batch_idx + 1) % len(custom_data_loader_10x) == 0:# 3. update parameters of net
                optimizer.step() # 4.1 update parameters of net
                optimizer.zero_grad()# 4.2 reset gradient
                scheduler.step()
                torch.cuda.empty_cache()
            all_labels.extend(labels.cpu().numpy())
            all_scores.extend(outputs_prob.detach().cpu().numpy())
            train_ids.extend([''.join(chr(ascii_code) for ascii_code in id.flatten().numpy())])
        pred_train = np.column_stack((np.array(all_labels), np.array(all_scores)))
        loss_epoch /= len(train_loader_10x.dataset)
        roc_auc = dict()
        roc_auc["macro"] = calculate_macro_roc_auc2(pred_train)
        accuracy_train=0
        precision = 0
        sensitivity =0
        f1 =0
        specificity =0

        # 四分类
        # loss_test,pred_test, precision2, sensitivity2, f12, specificity2,_,accuracy_test,auc_test,id,s0,s1,s2,s3= test(opt, model, data,split[2], split[3],device)
        loss_test, pred_test, precision2, sensitivity2, f12, specificity2, _, accuracy_test, auc_test, id, s0, s1, s2, s3 = test(
            opt, model, data, split[2], split[3], device)

        #早停
        if loss_test <= min_val_loss:
            min_val_loss = loss_test
            n=n+1
            delay = 0
        else:
            delay = delay + 1
            n=n+1
        if delay>120:
            pred_train2.append(pred_train)
            pred_test2.append(pred_test)
            break
        else:
            metric_logger['train']['loss'].append(loss_epoch)
            metric_logger['test']['loss'].append(loss_test)
            metric_logger['train']['accuracy'].append(accuracy_train)
            metric_logger['test']['accuracy'].append(accuracy_test)
            metric_logger['train']['precision'].append(precision)
            metric_logger['test']['precision'].append(precision2)
            metric_logger['train']['sensitivity'].append(sensitivity)
            metric_logger['test']['sensitivity'].append(sensitivity2)
            metric_logger['train']['specificity'].append(specificity)
            metric_logger['test']['specificity'].append(specificity2)
            metric_logger['train']['f1'].append(f1)
            metric_logger['test']['f1'].append(f12)
            if f12 > f1_best:
                auc_best,s0_best,s1_best,s2_best,s3_best = auc_test,s0,s1,s2,s3
                model_best, epoch_best = deepcopy(model), epoch
                accuracy_best,precision_best,sensitivity_best, specificity_best,f1_best= accuracy_test,precision2,sensitivity2, specificity2,f12
                train_char=char_string_dict


            if epoch==opt.niter_decay:
                pred_train2.append(pred_train)
                pred_test2.append(pred_test)
    return (model_best, optimizer,metric_logger,pred_train2,pred_test2,n, epoch_best,auc_best,accuracy_best,precision_best,
            sensitivity_best, specificity_best,f1_best,train_char,s0_best,s1_best,s2_best,s3_best,np.array(train_ids))

def test(opt, model, data, split3,split4, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    custom_data_loader_10x = Dataset_loader(data, split=split3)
    test_loader_10x = DataLoader(dataset = custom_data_loader_10x, batch_size =  1, shuffle = False)# len(custom_data_loader)
    custom_data_loader_20x = Dataset_loader(data, split=split4)
    test_loader_20x = DataLoader(dataset = custom_data_loader_20x, batch_size =  1, shuffle = False)# len(custom_data_loader)
    loss_test = 0
    all_labels = []
    all_scores = []
    all_ids=[]
    char_string_dict = {}
    for batch_idx, ((id, data_10x, labels), (_,data_20x,_)) in enumerate(zip(test_loader_10x, test_loader_20x)):
        data_10x = data_10x.to(device)
        data_20x = data_20x.to(device)
        labels = labels.to(device).long()
        with torch.no_grad():
            output = model(data_10x,data_20x)
            scores,outputs_prob =output,output
            # outputs_logits, outputs_prob, attMacScore, attedMic,attMicScore,attMicScore_pos = model(data_10x, data_20x)  # ,attMicScore
            # scores = outputs_prob
        #************************************************************************************************************
        # id_list = id.view(-1).tolist()
        # char_string = ''.join(map(chr, id_list))
        # char_string_dict[char_string] = attMacScore.detach().cpu().numpy()
        # # char_string_pos_dict[char_string] = np.array(attMicScore_pos)
        # ************************************************************************************************************
        loss = f1_loss(outputs_prob, labels)
        # loss = criterion(outputs_prob, labels)
        loss = loss / len(test_loader_10x.dataset)
        loss_test += loss.data.item()
        all_labels.extend(labels.cpu().numpy())
        all_scores.extend(scores.detach().cpu().numpy())
        all_ids.extend([''.join(chr(ascii_code) for ascii_code in id.flatten().numpy())])
    pred_test = np.column_stack((np.array(all_labels), np.array(all_scores)))
    loss_test /= len(test_loader_10x.dataset)
    auc_test, accuracy_test, sensitivity, specificity,precision,f1,s0,s1,s2,s3=p(pred_test,all_labels)
    return loss_test, pred_test,precision,sensitivity,f1,specificity,char_string_dict,accuracy_test,auc_test,all_ids,s0,s1,s2,s3


# #返回包特征
# def test(opt, model, data, split3,split4, device):
#     model.eval()
#     criterion = nn.CrossEntropyLoss()
#     custom_data_loader_10x = Dataset_loader(data, split=split3)
#     test_loader_10x = DataLoader(dataset = custom_data_loader_10x, batch_size =  1, shuffle = False)# len(custom_data_loader)
#     custom_data_loader_20x = Dataset_loader(data, split=split4)
#     test_loader_20x = DataLoader(dataset = custom_data_loader_20x, batch_size =  1, shuffle = False)# len(custom_data_loader)
#     loss_test = 0
#     all_labels = []
#     all_scores = []
#     all_ids=[]
#     char_string_dict = {}
#     features=[]
#     label=[]
#     id_results=[]
#     for batch_idx, ((id, data_10x, labels), (_,data_20x,_)) in enumerate(zip(test_loader_10x, test_loader_20x)):
#         data_10x = data_10x.to(device)
#         data_20x = data_20x.to(device)
#         labels = labels.to(device).long()
#         label.append(labels.cpu().numpy())
#         id_trans = ''.join([chr(value) for value in id[0].tolist()])
#         id_results.append(id_trans)
#         with torch.no_grad():
#             output = model(data_10x,data_20x)
#             features.append(output.detach().cpu().numpy().squeeze() )
#     return features,label,id_results


def p(pred_test,all_labels):
    auc_test,s0,s1,s2,s3,s4=calculate_macro_roc_auc2(pred_test)
    accuracy_test =metrics.accuracy_score(all_labels, np.argmax(pred_test[:, 1:], axis=1))
    precision = metrics.precision_score(all_labels, np.argmax(pred_test[:, 1:], axis=1),average='macro')
    sensitivity = metrics.recall_score(all_labels, np.argmax(pred_test[:, 1:], axis=1),average='macro')
    f1 = metrics.f1_score(all_labels, np.argmax(pred_test[:, 1:], axis=1), average='macro')
    # specificity = spe(all_labels, np.argmax(pred_test[:, 1:], axis=1),4)
    specificity =0
    return auc_test,accuracy_test,sensitivity,specificity,precision,f1,s0,s1,s2,s3

# def f1_loss(predict, target):
#     #四分类
#     target = torch.nn.functional.one_hot(target, num_classes=4).float()
#     predict = torch.clamp(predict * (1 - target), min=0.01) + predict * target
#     tp = predict * target
#     tp = tp.sum(dim=0)
#     precision = tp / (predict.sum(dim=0) + 1e-8)
#     recall = tp / (target.sum(dim=0) + 1e-8)
#     f1 = 2 * (precision * recall / (precision + recall + 1e-8))
#     # 类别权重，根据类别数量的倒数计算，并归一化
#     # class_counts = torch.tensor([445, 181, 138, 57], dtype=torch.float, device='cuda:0')
#     # class_weights = 1.0 / class_counts
#     # class_weights = class_weights / class_weights.sum()#tensor([0.0690, 0.1697, 0.2225, 0.5388])
#     class_weights=torch.tensor([0.0825, 0.1406, 0.2644, 0.5126], dtype=torch.float, device='cuda:0')
#     # class_weights=torch.tensor([0.07, 0.17, 0.22, 0.54], dtype=torch.float, device='cuda:0')
#     return torch.dot((1 - f1), class_weights)

def f1_loss(predict, target):
    #五分类
    target = torch.nn.functional.one_hot(target, num_classes=5).float()
    predict = torch.clamp(predict * (1 - target), min=0.01) + predict * target
    tp = predict * target
    tp = tp.sum(dim=0)
    precision = tp / (predict.sum(dim=0) + 1e-8)
    recall = tp / (target.sum(dim=0) + 1e-8)
    f1 = 2 * (precision * recall / (precision + recall + 1e-8))
    # 类别权重，根据类别数量的倒数计算，并归一化
    # class_counts = torch.tensor([39, 11, 24，31, 158], dtype=torch.float, device='cuda:0')
    # class_weights = 1.0 / class_counts([0.0256, 0.0909, 0.0417，0.0323, 0.0063] sum0.1968）
    # class_weights = class_weights / class_weights.sum()#tensor([0.0690, 0.1697, 0.2225, 0.5388])
    class_weights=torch.tensor([0.33, 0.67, 0.0001, 0.0001,0.0001], dtype=torch.float, device='cuda:0')
    # class_weights=torch.tensor([0.07, 0.17, 0.22, 0.54], dtype=torch.float, device='cuda:0')
    return torch.dot((1 - f1), class_weights)
