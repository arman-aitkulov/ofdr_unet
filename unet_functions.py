import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from os import listdir
from os.path import isfile, join
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset
from torch.autograd import Variable
import matplotlib.pyplot as plt
from sklearn.utils import shuffle
import scipy.io
from pathlib import Path
from natsort import natsorted
import matplotlib.ticker as tck

torch.manual_seed(0)

def processFile(name,split):
    file = open(name, 'rb')
    b = pickle.load(file)      
    b_pert = pickle.load(file)
    ratio = pickle.load(file)
    file.close()
    
    sz_original = np.shape(b)
    del_idxs = list(range(int(0.5*sz_original[0])))
    b = np.delete(b,del_idxs,axis=0)
    b_pert = np.delete(b_pert,del_idxs,axis=0)
    ratio = np.delete(ratio,del_idxs,axis=0)   
    sz = np.shape(b)
    v_idxs = list(range(int(split*sz[0]),sz[0]))
    ratio_v = ratio[v_idxs,:]
    ratio_t = np.delete(ratio,v_idxs,axis=0)
    b_v = b[v_idxs,:]
    b_t = np.delete(b,v_idxs,axis=0)
    b_pert_v = b_pert[v_idxs,:]
    b_pert_t = np.delete(b_pert,v_idxs,axis=0)
    
    x_t = np.dstack((np.real(b_t),np.imag(b_t),np.real(b_pert_t),np.imag(b_pert_t)))
    x_t = np.transpose(x_t, (0,2,1))
    y_t = np.angle(ratio_t)
    
    x_v = np.dstack((np.real(b_v),np.imag(b_v),np.real(b_pert_v),np.imag(b_pert_v)))
    x_v = np.transpose(x_v, (0,2,1))
    y_v = np.angle(ratio_v)
    return x_t, y_t, x_v, y_v

def processFile_std(name):
    file = open(name, 'rb')
    b = pickle.load(file)      
    b_pert = pickle.load(file)
    ratio = pickle.load(file)
    ratio_std = pickle.load(file)
    file.close()
    
    SNR_dB = np.random.randint(5,12)
    sz = np.shape(b)
    npts = sz[0]*sz[1]
    b = np.reshape(b, (npts))
    b_pert = np.reshape(b_pert, (npts))
    Ps = np.sum(abs(b)**2)/npts
    Ps_dB = 10*np.log10(Ps)
    Pn_dB = Ps_dB - SNR_dB
    Pn = 10**(Pn_dB/10)
    noise = np.sqrt(Pn/2)*(np.random.randn(npts)+1j*np.random.randn(npts))
    noise_pert = np.sqrt(Pn/2)*(np.random.randn(npts)+1j*np.random.randn(npts))
    b = b + noise
    b_pert = b_pert + noise_pert
    b = np.reshape(b, sz)
    b_pert = np.reshape(b_pert, sz)

    x = np.dstack((np.real(b),np.imag(b),np.real(b_pert),np.imag(b_pert)))
    x = np.transpose(x, (0,2,1))
    y = np.angle(ratio)
    return x, y, ratio_std

###############################################################################
# up/down + conv layer at the input and output, long skip connections (to train and test)
class network_Regression(nn.Module):
    def __init__(self):
        super(network_Regression, self).__init__()
        self.D0 = nn.Sequential(
            nn.Conv1d(4, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            )
        self.L1 = nn.Sequential(
            nn.Conv1d(32, 32, kernel_size=1),
            nn.ReLU(),
            )
        self.SD1 = nn.Sequential(
            nn.Conv1d(32, 32, kernel_size=3, stride=2),
            nn.ReLU(),
            )
        self.D1 = nn.Sequential(
            nn.Conv1d(32, 32, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            )
        self.L2 = nn.Sequential(
            nn.Conv1d(32, 32, kernel_size=1),
            nn.ReLU(),
            )
        self.SD2 = nn.Sequential(
            nn.Conv1d(32, 32, kernel_size=3, stride=2),
            nn.ReLU(),
            )
        self.D2 = nn.Sequential(
            nn.Conv1d(32, 32, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            )
        self.L3 = nn.Sequential(
            nn.Conv1d(32, 32, kernel_size=1),
            nn.ReLU(),
            )
        self.SD3 = nn.Sequential(
            nn.Conv1d(32, 32, kernel_size=3, stride=2),
            nn.ReLU(),
            )
        self.D3 = nn.Sequential(
            nn.Conv1d(32, 32, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            )
        self.SU1 = nn.Sequential(
            nn.ConvTranspose1d(32, 32, kernel_size=3, stride=2, output_padding=1),
            nn.ReLU(),
            )
        self.U1 = nn.Sequential(
            nn.ConvTranspose1d(32, 32, kernel_size=3, stride=2, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            )
        self.SU2 = nn.Sequential(
            nn.ConvTranspose1d(32, 32, kernel_size=3, stride=2),
            nn.ReLU(),
            )
        self.U2 = nn.Sequential(
            nn.ConvTranspose1d(32, 32, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.ConvTranspose1d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            )
        self.SU3 = nn.Sequential(
            nn.ConvTranspose1d(32, 32, kernel_size=3, stride=2, output_padding=1),
            nn.ReLU(),
            )
        self.U3 = nn.Sequential(
            nn.ConvTranspose1d(32, 32, kernel_size=3, stride=2, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            )
        self.U4 = nn.Sequential(
            #nn.Dropout(p=0.1),
            nn.Conv1d(32, 1, kernel_size=1),
            nn.ReLU(),
            )

    def forward(self,out):
        out = self.D0(out)
        
        lres1 = self.L1(out)
        res1 = self.SD1(out)
        out = res1 + self.D1(out)
        lres2 = self.L2(out)
        res2 = self.SD2(out)
        out = res2 + self.D2(out)
        lres3 = self.L3(out)
        res3 = self.SD3(out)
        out = res3 + self.D3(out)
        res4 = self.SU1(out)
        out = res4 + self.U1(out) + lres3
        res5 = self.SU2(out)
        out = res5 + self.U2(out) + lres2
        res6 = self.SU3(out)
        out = res6 + self.U3(out) + lres1
        
        out = self.U4(out)
        out = torch.flatten(out, start_dim=0, end_dim=1)
        
        return out
