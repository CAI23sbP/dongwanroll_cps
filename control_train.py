from neural_net.buffer import ImitatonDataBuffer
from neural_net.predict_net import ImitationNetwork, NormalImitationNetwork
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
Learning_Rate = 2e-6
seed = 41 
th.manual_seed(seed)
if th.cuda.is_available():
    th.cuda.manual_seed_all(seed)
    th.cuda.manual_seed(seed)
Model_Name = f'control_network_{Seq_Size}_Bat_{Batch_Size}_Epo_{Epoch}'
Device = 'cuda:0'

def criterion(log_prob, entropy):
    neglogp = - log_prob.mean()
    ent_loss = entropy.mean() * 0.001
    loss = neglogp + ent_loss  
    return loss, neglogp, ent_loss

def main():
    loss: th.Tensor

    net_kwargs = {
        'extractor': {
            'in_channel': 140,
            'hid_channels': [128, 64, 32],
            'activation': nn.ReLU,
            'dropout_prob': 0,
            'flatten': True
        },
        'gru': {
            'num_layers': 1
        },
        'final_layer': 2,
    }
    buffer = ImitatonDataBuffer(phase = 'train',
               batch_size= Batch_Size,
               seq_size= Seq_Size
               )
    model = NormalImitationNetwork(net_kwargs)
    model.to(Device)
    model.train()
    optimizer = optim.AdamW(model.parameters(), lr = Learning_Rate)

    writer = SummaryWriter(get_latest_run_id(os.path.join(os.getcwd(),'tensor_logs'), Model_Name))
    for epoch in tqdm.trange(Epoch, desc='epoch'): 
        losses = []
        neglogp_losses = []
        ent_losses = []
        for x_batch, y_batch in buffer.dataloader:
            x_batch, y_batch = x_batch.to(Device), y_batch.to(Device)
            log_prob, entropy = model.evaluate_actions(obs = x_batch, actions= y_batch)
            loss, neglogp, ent_loss = criterion(log_prob, entropy)
            losses.append(loss.item())
            neglogp_losses.append(neglogp.item())
            ent_losses.append(ent_loss.item())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        writer.add_scalar('loss', np.mean(losses), epoch)
        writer.add_scalar('neglogp', float(neglogp.detach().mean().item()), epoch)
        writer.add_scalar('neglogp', float(ent_loss.detach().mean().item()), epoch)
    writer.close()
    save_path = get_latest_run_id(logs.__path__[0], Model_Name)
    
    if os.path.isdir(save_path):
        pass 
    else:
        os.makedirs(save_path)
    th.save(model.state_dict(), save_path+'/predict.pth')

if __name__ =='__main__':
    main() 