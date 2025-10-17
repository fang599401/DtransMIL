import torch
import torch.nn as nn
import torch.nn.functional as F
# from scipy import interp
from sklearn.metrics import confusion_matrix  # 混淆矩阵
import numpy as np
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize


def lr_lambda(current_step):
    warmup_steps = 1000
    if current_step < warmup_steps:
        return float(current_step / warmup_steps)
    else:
        return 1.0

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def calculate_accuracy(scores, labels):
    prediction = torch.max(scores, 1)[1]  # 1返回index  0返回原值
    pred_y = np.array(prediction.tolist())
    test_y = labels.reshape(1, -1)
    target_y = np.array(test_y.tolist())
    accuracy = float((pred_y == target_y).astype(int).sum()) / float(target_y.size)

    return accuracy

class SmoothCrossEntropy(nn.Module):
    def __init__(self, alpha=0.1):
        super(SmoothCrossEntropy, self).__init__()
        self.alpha = alpha

    def forward(self, logits, labels):
        num_classes = logits.shape[-1]
        alpha_div_k = self.alpha / num_classes
        target_probs = F.one_hot(labels, num_classes=num_classes).float() * \
            (1. - self.alpha) + alpha_div_k
        loss = -(target_probs * torch.log_softmax(logits, dim=-1)).sum(dim=-1)
        return loss.mean()


def calculate_roc_auc(data):
    labels = data[:, 0]
    # scores_class0 = data[:, 1]
    scores_class1 = data[:, 2]
    fpr, tpr, thresholds = roc_curve(labels, scores_class1)
    roc_auc = auc(fpr, tpr)
    return roc_auc


def normalized(a):
    min_score = torch.min(a)
    max_score = torch.max(a)
    a = (a - min_score) / (max_score - min_score)
    return a


T = 0.5
def dynamic_weight_average(loss_t_1, loss_t_2):
    if not len(loss_t_1) or not len(loss_t_2):
        return torch.ones_like(loss_t_2)
    assert loss_t_1.size() == loss_t_2.size()
    w = loss_t_1 / (loss_t_2)#+1e-4
    lamb = torch.exp(w / T)
    # lamb[lamb >5.0] = 1.0
    lamb_sum = torch.sum(lamb)
    # print(loss_t_1,loss_t_2,w,lamb,len(loss_t_1) * lamb / lamb_sum)
    return (len(loss_t_1) * lamb / lamb_sum)



def spe(Y_test, Y_pred, n):
    specificity = []
    con_mat = confusion_matrix(Y_test, Y_pred)
    for i in range(n):
        number = np.sum(con_mat[:, :])
        tp = con_mat[i][i]
        fn = np.sum(con_mat[i, :]) - tp
        fp = np.sum(con_mat[:, i]) - tp
        tn = number - tp - fn - fp
        spe_i = tn / (tn + fp)
        specificity.append(spe_i)

    macro_avg_spe = np.mean(specificity)

    return macro_avg_spe


def calculate_macro_roc_auc(pred_test):
    true_labels = pred_test[:, 0].astype(int)
    predicted_probs = pred_test[:, 1:]
    true_labels_bin = label_binarize(true_labels, classes=[0, 1, 2])
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(3):
        fpr[i], tpr[i], _ = roc_curve(true_labels_bin[:, i], predicted_probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    fpr["micro"], tpr["micro"], _ = roc_curve(true_labels_bin.ravel(), predicted_probs.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
    # 计算宏平均ROC曲线和AUC值方法1
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(3)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(3):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= 3
    fpr["macro"] = all_fpr
    tpr["macro"] = mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])
    return roc_auc["macro"]





def calculate_macro_roc_auc2(pred_test):
    true_labels = pred_test[:, 0].astype(int)
    predicted_probs = pred_test[:, 1:]
    #四分类
    # true_labels_bin = label_binarize(true_labels, classes=[0, 1, 2, 3])
    true_labels_bin = label_binarize(true_labels, classes=[0, 1, 2, 3])
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(4):#跟上述分类头同步
        fpr[i], tpr[i], _ = roc_curve(true_labels_bin[:, i], predicted_probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    fpr["micro"], tpr["micro"], _ = roc_curve(true_labels_bin.ravel(), predicted_probs.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
    # Calculate macro-average ROC curve and AUC
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(4)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(4):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= 4
    fpr["macro"] = all_fpr
    tpr["macro"] = mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])
    return roc_auc["micro"],roc_auc[0],roc_auc[1],roc_auc[2],roc_auc[3]

import torch
import torch.nn as nn

class F1Loss(nn.Module):
    def __init__(self):
        super(F1Loss, self).__init__()

    def forward(self, y_pred, y_true):
        epsilon = 1e-7  # 避免分母为零的情况
        # 确保输入的张量是浮点类型，以便进行torch.round操作
        y_pred = y_pred.float()
        y_true = y_true.float()
        # 计算真阳性、假阳性和假阴性
        tp = torch.sum(torch.round(y_pred) * torch.round(y_true))  # 计算真阳性
        fp = torch.sum(torch.round(y_pred) * (1 - torch.round(y_true)))  # 计算假阳性
        fn = torch.sum((1 - torch.round(y_pred)) * torch.round(y_true))  # 计算假阴性
        # 计算精确率和召回率
        precision = tp / (tp + fp + epsilon)  # 计算准确率
        recall = tp / (tp + fn + epsilon)  # 计算召回率
        # 计算F1分数
        f1_score = 2 * precision * recall / (precision + recall + epsilon)  # 计算F1分数
        # 返回F1损失
        loss = 1 - f1_score  # 定义F1分数损失函数
        return loss


def f1_loss(predict, target):
    predict = torch.sigmoid(predict)
    predict = torch.clamp(predict * (1 - target), min=0.01) + predict * target
    tp = predict * target
    tp = tp.sum(dim=0)
    precision = tp / (predict.sum(dim=0) + 1e-8)
    recall = tp / (target.sum(dim=0) + 1e-8)
    f1 = 2 * (precision * recall / (precision + recall + 1e-8))
    return 1 - f1.mean()