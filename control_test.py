import torch as th 
import os 
import torch.nn as nn 
import numpy as np
from neural_net.predict_net import ImitationNetwork, NormalImitationNetwork
from neural_net.buffer import ImitatonDataBuffer
import matplotlib.pyplot as plt
import tqdm


Seq_Size = 10
Batch_Size = 64
Epoch = 100
Model_Name = f'control_network_10_Bat_256_Epo_100_2'
Deivce = 'cuda:0'
def main():
    predict: th.Tensor    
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

    model = NormalImitationNetwork(net_kwargs)
    model.load_state_dict(
        th.load(
            os.path.join(os.getcwd(), 'logs', Model_Name, 'predict.pth')
            )
    )
    model.to(Deivce)
    model.eval()
    buffer = ImitatonDataBuffer(phase = 'test', batch_size=1, seq_size=Seq_Size)

    predict_values = []
    predict_value = []
    true_values = []
    true_value = []
    x_axises = []
    step_cnt = 1
    epi_cnt = 0
    for x, true_Y, data_epi in buffer.get_test_set():
        x = x.to(Deivce)
        with th.no_grad():
            predict = model.act_inference(x)
            predict = predict.cpu().numpy()[0] # excape batch
        predict_value.append(predict)
        true_value.append(true_Y)
        step_cnt += 1
        if len(data_epi) == epi_cnt: # To prevent bugs
            break 
        if step_cnt  % data_epi[epi_cnt] == 0:
            # save values list
            predict_values.append(np.array(predict_value))
            true_values.append(np.array(true_value))
            x_axises.append(np.linspace(0, data_epi[epi_cnt], len(predict_value)))
            # reset value list
            predict_value = []
            true_value = []

            epi_cnt += 1
            step_cnt = 1


    Mid = []
    Left = []
    con_M = []
    con_L = []

    ##Drawing here
    epi_num = len(x_axises)
    fig, axs = plt.subplots(epi_num, 2,  figsize=(10, 10)) 
    for index in tqdm.trange(epi_num, desc = 'Draw results'):
        # Draw middle
        predict_values_array = np.array(predict_values[index])  / 10 
        true_values_array = np.array(true_values[index]) / 10 
        MSE = np.linalg.norm((true_values_array - predict_values_array), axis = 0)/len(true_values_array)
        consistency = np.mean((1 - (np.abs((true_values_array+1e-8) - predict_values_array)/(true_values_array + 1e-8))) * 100 , axis = 0)
        
        Left.append(MSE[1])
        Mid.append(MSE[0])

        con_L.append(consistency[1])
        con_M.append(consistency[0])
        if epi_num == 1:
            
            axs[0].plot(x_axises[index], predict_values_array[: ,0], label='control_V', color='blue')
            axs[0].plot(x_axises[index], true_values_array[:,0, 0], label='true_V', color='red')
            axs[0].legend()

            # Draw left 
            axs[1].plot(x_axises[index], predict_values_array[:,1], label='control_C', color='blue')
            axs[1].plot(x_axises[index], true_values_array[:,0, 1], label='true_V', color='red')
            axs[1].legend()

            # Draw right 


        else:
            axs[index][0].plot(x_axises[index], predict_values_array[: ,0], label='control_V', color='blue')
            axs[index][0].plot(x_axises[index], true_values_array[:,0,0], label='true_V', color='red')
            axs[index][0].legend()

            axs[index][1].plot(x_axises[index], predict_values_array[:,0], label='control_C', color='blue')
            axs[index][1].plot(x_axises[index], true_values_array[:,0,1], label='true_V', color='red')
            axs[index][1].legend()

            # Draw right 
    plt.tight_layout()
    # plt.show()
    plt.savefig(os.path.join(os.getcwd(), f'results/{Model_Name}.png'))

    print('Voltage', np.mean(Mid) ,np.mean(con_M) )
    print('Current', np.mean(Left) , np.mean(con_L) )

if __name__ == '__main__':
    main()