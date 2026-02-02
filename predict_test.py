import torch as th 
import os 
import torch.nn as nn 
import numpy as np
from neural_net.predict_net import PredictNetwork
from neural_net.buffer import DataBuffer
import matplotlib.pyplot as plt
import tqdm
##set your model name predict_net_seq_10_Bat_64_Epo_100_1
Num = 3
Seq_Size = 10
Batch_Size = 64
Epoch = 100
Model_Name = f'predict_net_seq_{Seq_Size}_Bat_{Batch_Size}_Epo_{Epoch}_{Num}'
Deivce = 'cuda:0'
def main():
    predict: th.Tensor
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

    model = PredictNetwork(net_kwargs)
    model.load_state_dict(
        th.load(
            os.path.join(os.getcwd(), 'logs', Model_Name, 'predict.pth')
            )
    )
    model.to(Deivce)
    model.eval()
    buffer = DataBuffer(phase = 'test', batch_size=1, seq_size=Seq_Size)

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
            predict = model(x)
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


    Rigth = []
    Mid = []
    Left = []
    con_R = []
    con_M = []
    con_L = []

    ##Drawing here
    epi_num = len(x_axises)
    fig, axs = plt.subplots(epi_num, 3,  figsize=(10, 10)) 
    for index in tqdm.trange(epi_num, desc = 'Draw results'):
        # Draw middle
        predict_values_array = np.array(predict_values[index]) / 10 
        true_values_array = np.array(true_values[index]) / 10 
        MSE = np.linalg.norm((true_values_array - predict_values_array), axis = 0)/len(true_values_array)
        consistency = np.mean((1 - (np.abs(true_values_array - predict_values_array)/true_values_array)) * 100 , axis = 0)
        
        Left.append(MSE[1])
        Mid.append(MSE[0])
        Rigth.append(MSE[2])

        con_L.append(consistency[1])
        con_M.append(consistency[0])
        con_R.append(consistency[2])

        if epi_num == 1:
            
            axs[0].plot(x_axises[index], predict_values_array[: ,0], label='predict_Mid', color='blue')
            axs[0].plot(x_axises[index], true_values_array[:,0], label='true_Mid', color='red')
            axs[0].legend()

            # Draw left 

            axs[1].plot(x_axises[index], predict_values_array[:,1], label='predict_Left', color='blue')
            axs[1].plot(x_axises[index], true_values_array[:,1], label='true_Left', color='red')
            axs[1].legend()

            # Draw right 


            axs[2].plot(x_axises[index], predict_values_array[:,2], label='predict_Right', color='blue')
            axs[2].plot(x_axises[index], true_values_array[:,2], label='true_Right', color='red')
            axs[2].legend()

        else:

            axs[index][0].plot(x_axises[index], predict_values_array[: ,0], label='predict_Mid', color='blue')
            axs[index][0].plot(x_axises[index], true_values_array[:,0], label='true_Mid', color='red')
            axs[index][0].legend()

            # Draw left 
            axs[index][1].plot(x_axises[index], predict_values_array[:,1], label='predict_Left', color='blue')
            axs[index][1].plot(x_axises[index], true_values_array[:,1], label='true_Left', color='red')
            axs[index][1].legend()

            # Draw right 

            axs[index][2].plot(x_axises[index], predict_values_array[:,2], label='predict_Right', color='blue')
            axs[index][2].plot(x_axises[index], true_values_array[:,2], label='true_Right', color='red')
            axs[index][2].legend()

    plt.tight_layout()
    # plt.show()
    plt.savefig(os.path.join(os.getcwd(), f'results/{Model_Name}.png'))

    print('Rigth', np.mean(Rigth) , np.mean(con_R) )
    print('Mid', np.mean(Mid) ,np.mean(con_M) )
    print('Left', np.mean(Left) , np.mean(con_L) )

if __name__ == '__main__':
    main()