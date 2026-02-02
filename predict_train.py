from neural_net.buffer import DataBuffer
from neural_net.predict_net import PredictNetwork
from neural_net.utils import get_latest_run_id
import torch.optim as optim
import torch.nn as nn 
import tqdm
import torch as th 
from tensorboardX import SummaryWriter
import os 
import numpy as np
import logs

Seq_Size = 10
Batch_Size = 64
Epoch = 100
Learning_Rate = 1e-3
seed = 41 
th.manual_seed(seed)
if th.cuda.is_available():
    th.cuda.manual_seed_all(seed)
    th.cuda.manual_seed(seed)
Model_Name = f'predict_net_seq_{Seq_Size}_Bat_{Batch_Size}_Epo_{Epoch}'
Device = 'cuda:0'


def main():
    loss: th.Tensor

    net_kwargs = {
        'extractor': {
            'in_channel': 14,
            'hid_channels': [32],
            'activation': nn.ReLU,
            'dropout_prob': 0,
        },
        'gru': {
            'num_layers': 1
        },
        'final_layer': {
            'hid_channels': [32, 16],
            'last_output': 3,
            'activation': nn.ReLU,
            'dropout_prob': 0,
        },
    }
    buffer = DataBuffer(phase = 'train',
               batch_size= Batch_Size,
               seq_size= Seq_Size
               )
    model = PredictNetwork(net_kwargs)
    model.to(Device)
    model.train()
    optimizer = optim.AdamW(model.parameters(), lr = Learning_Rate)
    criterion = nn.MSELoss()

    writer = SummaryWriter(get_latest_run_id(os.path.join(os.getcwd(),'tensor_logs'), Model_Name))

    for epoch in tqdm.trange(Epoch, desc='epoch'): 
        losses = []
        for x_batch, y_batch in buffer.dataloader:
            x_batch, y_batch = x_batch.to(Device), y_batch.to(Device)

            predict = model(x_batch)
            loss = criterion(predict, y_batch)
            losses.append(loss.item())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        writer.add_scalar('loss', np.mean(losses), epoch)
    writer.close()
    save_path = get_latest_run_id(logs.__path__[0], Model_Name)
    
    if os.path.isdir(save_path):
        pass 
    else:
        os.makedirs(save_path)
    th.save(model.state_dict(), save_path+'/predict.pth')

if __name__ =='__main__':
    main() 