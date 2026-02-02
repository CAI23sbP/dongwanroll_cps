import torch as th 
import os, glob
import pandas as pd 
import numpy as np
import tqdm
from torch.utils.data import DataLoader, TensorDataset

class DataBuffer():
    def __init__(self, phase: str, batch_size:int, seq_size:int):
        seq_size += 1  
        dataset_names = glob.glob(os.path.join(os.getcwd(), 'dataset',phase,'Tem*'))
        x_total = []
        y_total = []
        self.data_epi_sizes = []
        for name in dataset_names:
            constant_values = name.split('/')[-1].split('.')[0].split('_')
            temper = int(constant_values[1])
            vel = int(constant_values[3])
            pres = int(constant_values[5])
            x_values = []
            y_values = []
            dataset = pd.read_csv(name, encoding='cp949')[1:]
            dataframe = pd.DataFrame(dataset)
            add_dataset = dataset['설정 목표 온도(℃)'].values[0]
            del dataset['설정 목표 온도(℃)']
            
            for i in tqdm.trange(len(dataframe)-seq_size, desc ='load_dataset'):
                if len(dataframe)>=i + seq_size + 1:
                    x_value = dataframe[i : i+seq_size].values
                    x_value[:,[2,4,7,8,9]] /= 10
                    ## middle tmp, left_tmp, rigth_tmp
                    y_value = np.array([x_value[-1][2], x_value[-1][8], x_value[-1][9]]).astype(np.float32)
                    ## remove target vel

                    x_value = x_value[:-1,:]
                    x_value = x_value[:,1:]
                    ## append constant values
                    constants = np.repeat([[temper, vel, pres, add_dataset]], seq_size - 1,0)
                    x_value = np.concatenate([constants, x_value], -1).astype(np.float32)
                    ## merge data
                    x_values.append(x_value)
                    y_values.append(y_value)
            self.data_epi_sizes.append(len(x_values)) 
            x_total.append(x_values)
            y_total.append(y_values)
        x_total = sum(x_total, [])
        y_total = sum(y_total, [])
        x_total = np.array(x_total)
        self.y_total = np.array(y_total)
        self.x_total = th.from_numpy(x_total).to('cuda')
        if phase == 'train':
            y_total = th.from_numpy(self.y_total).to('cuda')
            self.dataset = TensorDataset(self.x_total, y_total)
            self.dataloader = DataLoader(self.dataset, batch_size=batch_size, shuffle=True)

    def get_test_set(self):
        for x, y in zip(self.x_total, self.y_total):    
            yield x[None], y, self.data_epi_sizes
            
class ImitatonDataBuffer():
    def __init__(self, phase: str, batch_size:int, seq_size:int):
        seq_size += 1  
        dataset_names = glob.glob(os.path.join(os.getcwd(), 'dataset',phase,'Tem*'))
        x_total = []
        y_total = []
        self.data_epi_sizes = []
        for name in dataset_names:
            constant_values = name.split('/')[-1].split('.')[0].split('_')
            temper = int(constant_values[1])
            vel = int(constant_values[3])
            pres = int(constant_values[5])
            x_values = []
            y_values = []
            dataset = pd.read_csv(name, encoding='cp949')[1:]
            dataframe = pd.DataFrame(dataset)

            add_dataset = dataset['설정 목표 온도(℃)'].values[0]
            del dataset['설정 목표 온도(℃)']
            for i in tqdm.trange(len(dataframe)-seq_size, desc ='load_dataset'):
                if len(dataframe)>=i + seq_size+1:
                    sequence = dataframe[i : i+seq_size-1]
                    x_value = np.concatenate([
                               sequence['상부롤 속도(mpm)'].values.reshape(seq_size-1, -1),
                               sequence['중앙온도(℃)'].values.reshape(seq_size-1, -1),
                               sequence['설정 목표 온도(℃)'].values.reshape(seq_size-1, -1),
                               sequence['LEFT 압력(kg/cm)'].values.reshape(seq_size-1, -1),
                               sequence['RIGHT 압력(kg/cm)'].values.reshape(seq_size-1, -1),
                               sequence['LEFT 온도(℃)'].values.reshape(seq_size-1, -1),
                               sequence['RIGHT 온도(℃)'].values.reshape(seq_size-1, -1),
                               sequence['HI CUT TEMP'].values.reshape(seq_size-1, -1),
                               sequence['유도롤 전류(A)'].values.reshape(seq_size-1, -1), # history_actions
                               sequence['유도롤 전압(V)'].values.reshape(seq_size-1, -1), # history_actions
                               ],axis= -1)
                    y_value = np.concatenate([sequence['유도롤 전류(A)'].values[-1].reshape(1, -1),
                                sequence['유도롤 전압(V)'].values[-1].reshape(1, -1),
                                ],axis=-1)
                    constants = np.repeat([[temper, vel, pres, add_dataset]], seq_size-1,0)
                    x_value = np.concatenate([constants, x_value], -1).astype(np.float32)
                    x_values.append(x_value)
                    y_values.append(y_value)
            self.data_epi_sizes.append(len(x_values)) 
            x_total.append(x_values)
            y_total.append(y_values)
        x_total = sum(x_total, [])
        y_total = sum(y_total, [])
        x_total = np.array(x_total)
        self.y_total = np.array(y_total)
        self.x_total = th.from_numpy(x_total).to('cuda')
        if phase == 'train':
            y_total = th.from_numpy(self.y_total).to('cuda')
            self.dataset = TensorDataset(self.x_total, y_total)
            self.dataloader = DataLoader(self.dataset, batch_size=batch_size, shuffle=False, drop_last=True)

    def get_test_set(self):
        for x, y in zip(self.x_total, self.y_total):    
            yield x[None], y, self.data_epi_sizes
            
