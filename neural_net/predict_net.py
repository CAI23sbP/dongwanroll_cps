import torch as th 
import torch.nn as nn 
import torch
from torch import distributions
from typing import Type, List, Union
import numpy as np 
import torch.nn.functional as F

class Linear(nn.Module):
    def __init__(
        self, 
        in_channel: int, 
        hid_channels: List[int], 
        last_output: Union[int, None] = None, 
        activation: Type[nn.Module] = nn.ReLU,
        dropout_prob: float = 0.0,
        flatten:bool = False
        ):
        super(Linear, self).__init__()
        prev_channels = in_channel
        self.layers = nn.Sequential()
        for hid in  hid_channels:
            self.layers.append(nn.Linear(prev_channels, hid))
            prev_channels = hid
            if activation:
                self.layers.append(activation()) 
            if dropout_prob > 0.0:
                self.layers.append(nn.Dropout(dropout_prob))

        self.last_output = prev_channels    
        if last_output is not None:
            self.layers.append(nn.Linear(prev_channels, last_output))
            self.last_output = last_output
        self.flatten = flatten
        
    def forward(self, x: th.Tensor):
        if not self.flatten:
            return self.layers(x)
        else:
            x = x.flatten(start_dim=1)
            return self.layers(x)
            
class PredictNetwork(nn.Module):
    def __init__(self, kwargs):
        super(PredictNetwork, self).__init__()
        self.extractor = Linear(**kwargs['extractor'])
        feature_dim = self.extractor.last_output
        self.gru = nn.GRU(feature_dim,
                          feature_dim,
                          batch_first=True,
                            **kwargs['gru'])
        self.final_layer = Linear(in_channel = feature_dim,  **kwargs['final_layer'])
        self.gru_hidden_size = self.gru.hidden_size
        self.num_layers = self.gru.num_layers

    def forward(self, x: th.Tensor):
        gru_state = th.zeros(self.num_layers, x.size(0), self.gru_hidden_size).to(x.device)
        feature = self.extractor(x)
        seq_features, _ = self.gru(feature, gru_state)  
        return self.final_layer(seq_features[:,-1,:])

class ImitationNetwork(nn.Module):
    def __init__(self, kwargs):
        super(ImitationNetwork, self).__init__()
        self.extractor = Linear(**kwargs['extractor'])
        feature_dim = self.extractor.last_output
        self.after_gru = nn.Linear(in_features = feature_dim, out_features = kwargs['final_layer'])
        self.log_std = nn.Parameter(torch.log(1.0 * torch.ones(kwargs['final_layer'])))
        
        self.distribution = None

    def forward(self):
        raise NotImplementedError
    
    def update_distribution(self, obs):
        std = self.after_gru(obs)
        base_scale = F.softplus(std) + 1e-6
        std = torch.exp(self.log_std).expand_as(base_scale)
        scale = base_scale * std
        self.distribution = distributions.HalfNormal(scale)

    def evaluate_actions(self, obs, actions) -> torch.Tensor:
        features = self.extractor(obs)
        self.update_distribution(features)
        log_prob = self.distribution.log_prob(actions)
        return log_prob, self.distribution.entropy()
    
    def act_inference(self, obs) -> torch.Tensor:
        with th.no_grad():
            features = self.extractor(obs)
        return self.after_gru(features)



class NormalImitationNetwork(nn.Module):
    def __init__(self, kwargs):
        super(NormalImitationNetwork, self).__init__()
        self.extractor = Linear(**kwargs['extractor'])
        feature_dim = self.extractor.last_output
        self.after_gru = nn.Linear(in_features = feature_dim, out_features = kwargs['final_layer'])
        self.log_std = nn.Parameter(torch.log(1.0 * torch.ones(kwargs['final_layer'])))
        
        self.distribution = None

    def forward(self):
        raise NotImplementedError
    
    def update_distribution(self, obs):
        mean = self.after_gru(obs)
        std = torch.exp(self.log_std).expand_as(mean)
        self.distribution = distributions.Normal(mean, std)

    def evaluate_actions(self, obs, actions) -> torch.Tensor:
        features = self.extractor(obs)
        self.update_distribution(features)
        log_prob = self.distribution.log_prob(actions)
        return log_prob, self.distribution.entropy()
    
    def act_inference(self, obs) -> torch.Tensor:
        with th.no_grad():
            features = self.extractor(obs)
        return self.after_gru(features)

