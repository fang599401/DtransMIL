### data_loaders.py
# -*- coding: utf-8 -*-
import torch
from torch.utils.data.dataset import Dataset
import numpy as np
#

############## Dataset Loader #################
class Dataset_loader(Dataset):
    def __init__(self, data, split):
        self.mydata= data[split]['data']
        self.bag_labels = data[split]['lable']
        self.id = data[split]['id']

    def __getitem__(self, index):
        mydata = torch.tensor(self.mydata[index]).type(torch.FloatTensor)
        bag_labels = torch.tensor(self.bag_labels[index]).type(torch.FloatTensor).clone().detach()
        id = torch.tensor([char for char in self.id[index]])  # 将字符转换为ASCII码
        return id,mydata, bag_labels

    def __len__(self):
        return len(self.bag_labels)

import torch
