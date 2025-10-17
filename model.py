import torch
import torch.nn as nn
import torch.nn.functional as F
from TransMIL import TransMIL

class selfAtt(nn.Module):
    def __init__(self, device, ebdDim, nLayers):
        super(selfAtt, self).__init__()
        self.ebdDim = ebdDim
        self.nLayers = nLayers
        self.device = device
        self.theta_linear_list = nn.Sequential()
        self.phi_linear_list = nn.Sequential()
        self.rho_linear_list = nn.Sequential()
        for i in range(nLayers):
            self.theta_linear_list.add_module(f'theta_linear_{i}', nn.Linear(self.ebdDim, self.ebdDim))
            self.phi_linear_list.add_module(f'phi_linear_{i}', nn.Linear(self.ebdDim, self.ebdDim))
            self.rho_linear_list.add_module(f'rho_linear_{i}', nn.Linear(self.ebdDim, self.ebdDim))
        self.interacted_linear = nn.Linear(self.ebdDim, self.ebdDim)
        self.feed_fc = nn.Sequential(
            nn.Linear(self.ebdDim, self.ebdDim),
            nn.Linear(self.ebdDim, self.ebdDim),
            nn.LeakyReLU())
        self.to(self.device)  # 将整个模型移动到指定的设备上

    def forward(self, input_tensor):
        input_tensor = input_tensor.to(self.device)
        interactedOut = torch.zeros_like(input_tensor)
        for i in range(self.nLayers):
            theta = self.theta_linear_list[i](input_tensor)  # Q
            phi = self.phi_linear_list[i](input_tensor)  # K
            rho = self.rho_linear_list[i](input_tensor)  # V
            affMat = F.softmax(
                (torch.bmm(theta, torch.transpose(phi, -1, -2)) * (float(self.ebdDim) ** -0.5)),
                dim=-1)
            interactedOut += torch.bmm(affMat, rho)
        resOut = F.normalize(
            torch.add(input_tensor, self.interacted_linear(interactedOut / self.nLayers)))
        output = F.normalize(
            torch.add(resOut, self.feed_fc(resOut)))
        return output, F.normalize(torch.sum(affMat, dim=-2),  # affMat: (bsz, len, len), sum along the 2nd dim
                                   dim=-1, p=1)  # summed affMat: (bsz, len), return the same shape



class crossSamp(nn.Module):
    def __init__(self, device, bsz, ebdDim):
        super(crossSamp, self).__init__()
        self.device = device
        self.attMac = selfAtt(self.device, ebdDim=ebdDim, nLayers=1)
        # self.attMic = selfAtt(self.device, ebdDim=ebdDim, nLayers=1)
        self.group_size = 4
        self.bsz = bsz
        self.ebdDim = ebdDim
        self.to(self.device)

    def forward(self, inputMac, inputMic, k, seq_length):  # (bsz, lenMac / lenMic, dim)
        attedMac, attMacScore = self.attMac(inputMac)  # (bsz, len, dim); (bsz, len)
        attSlc, posSlc = torch.topk(attMacScore, dim=-1,k=k,sorted=False)  # (bsz, k).mean(dim=1)
        posSlc = torch.sort(posSlc,dim=-1)  # torch.sort() --> return 1) sorted tensors                                                              # and 2) according indices
        featSlc = torch.zeros((self.bsz, k * 4, self.ebdDim))
        with torch.no_grad():
            for i, posSlcVec in enumerate(posSlc.values):
                group_indices = [list(range(self.group_size*pos, self.group_size*pos + self.group_size)) for pos in posSlcVec]  # 获取每个组的索引
                group_indices_flat = [index for sublist in group_indices for index in sublist]  # 将索引展平为一维
                featSlc[i] = inputMic[i][group_indices_flat]  # 使用展平后的索引从 inputMic 中提取特征
        # attedMic, attMicScore = self.attMic(featSlc)
        # return attMacScore, attedMac, attedMic,attMicScore,[group_indices_flat]#.mean(dim=1)
        return attedMac, featSlc


class HE_model2(nn.Module):
    def __init__(self, device, input_size=512, output_size=4):
        super(HE_model2, self).__init__()
        self.device = device
        self.trans=TransMIL(n_classes=4)
        self.crossSamp = crossSamp(self.device, 1, input_size)
        self.to(self.device)

    def forward(self, x10, x20):
        # fc
        batch_size, seq_length, input_dim = x10.shape
        # Transencoder
        k = round(seq_length * 0.1)
        # attMacScore, attedMac, attedMic,attMicScore,attMicScore_pos = self.crossSamp(x10, x20, k, seq_length)
        attedMac, featSlc = self.crossSamp(x10, x20 ,k, seq_length)
        featSlc=featSlc.to(self.device)
        # x = torch.cat((attedMac, featSlc), dim=1)
        # Tps
        # x_prob=self.trans(data=x)
        x_prob=(self.trans(data=attedMac)+self.trans(data=featSlc))/2
        return x_prob

