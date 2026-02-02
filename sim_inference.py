import time, os, socket, tempfile, struct
import torch as th 
import torch.nn as nn 
import numpy as np 
import matplotlib.pyplot as plt
from collections import deque
from predict_net import PredictNetwork
import pandas as pd 
from buffer import DataBuffer

class CPSModel():
    def __init__(self, memory_ids, memory_temp_ids, **kwargs):
        self._memory_ids = memory_ids
        self._memory_temp_ids = memory_temp_ids
        self._kwargs = kwargs
        self.list_predict = []
        self.list_true = []
        self.list_time = []
        self.init_data = []
        self._iter_once = False
        self.image_buffer = deque(maxlen=1)
        self.window = deque(maxlen=kwargs['seq_size'])
        self._current_temper_left = None
        self._current_temper_right = None 
        self._current_temper_middle = None 
        self.set_nn(**kwargs)
        self.sockect_conection(**kwargs) 
    
    def sockect_conection(self, **kwargs):
        self.__plc_sockect_connection(**kwargs)
        self.__cps_sockect_connection(**kwargs)
        
    def __plc_sockect_connection(self, **kwargs):
        self._buffer = DataBuffer(phase='test', batch_size=1, seq_size=kwargs['seq_size'])

    def __cps_sockect_connection(self, initalize = True , **kwargs):
        self._cps_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._cps_socket.bind((kwargs['cps_ip'], int(kwargs['cps_port'])))
        self._cps_socket.listen(1)
        if initalize:
            print("cps이 준비되었습니다. 연결을 기다리는 중...")
        self.cps_client_socket, addr = self._cps_socket.accept()
        if initalize:
            print(f"연결된 cps 클라이언트: {addr}")

    def set_nn(self, **kwargs):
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
        self._model = PredictNetwork(net_kwargs)
        self._model.to(kwargs['device'])
        self._model.load_state_dict(
            th.load(
                os.path.join(kwargs['path'], 'predict.pth'),
                map_location=th.device(kwargs['device']))
        )
        self._model.eval()
    
    def run(self):
        device = self._kwargs['device']
                
        step_cnt = 1
        epi_cnt = 0
        list_predict = []
        list_true = []
        list_time = []
        
        for idx,(input_x, true_Y, data_epi) in enumerate(self._buffer.get_test_set()):
            if idx == 0:
                start_time = time.time()
            hz_ = time.time()
            input_x = input_x.to(device)
            with th.no_grad():
                predict = self._model(input_x)
                predict = predict.cpu().numpy()[0]
                input_x = input_x.cpu().numpy()[0][-1]
            list_true.append(true_Y)
            list_predict.append(predict)
            timer = time.time() - start_time
            list_time.append(timer)
            one_cycle =  time.time() -hz_
            time_data = str(round(timer,3))
            one_cycle_data = str(round(one_cycle,5))
            center_temperature_data = str(round(predict[0]/ 10, 2))
            left_temperature_data = str(round(predict[1]/ 10,2))
            right_temperature_data = str(round(predict[2]/ 10,2))
            center_sim_temperature_data = str(round(input_x[-1]/ 10,2))
            roll_velocity_data = str(round(input_x[-7],2))
            roll_current_data = str(round(input_x[-6],2))
            roll_voltage_data = str(round(input_x[-5],2))
            setting_target_temperature_data = str(round(input_x[-4],2))
            result_r = 1.
            result_l = 1.
            result_m = 1.
            if len(list_predict)>1:
                result_m -= (true_Y[0] - list_predict[-2][0]) / true_Y[0]
                result_l -= (true_Y[1] - list_predict[-2][1]) / true_Y[1]
                result_r -= (true_Y[2]-  list_predict[-2][2]) / true_Y[2]
            result = str(np.mean((result_m) + (result_l) + (result_r)) * 100 / 3 )

            data = {
                "time": time_data,
                "center_temp": center_temperature_data,
                "left_temp": left_temperature_data,
                "right_temp": right_temperature_data,
                "center_sim_temp": center_sim_temperature_data,
                "velocity": roll_velocity_data,
                "current": roll_current_data,
                "voltage": roll_voltage_data,
                "target_temp": setting_target_temperature_data,
                "one_cycle" : one_cycle_data,
                "results": result
            }
            self.send_data(data)
            image = self.make_plot(list_time, list_predict, list_true, input_x[-4])
            if image is not None:
                self.send_image(image)
            print(f'[Hz]:{time.time()-hz_} [sec]')
            if step_cnt % data_epi[epi_cnt] == 0:
                epi_cnt += 1
                step_cnt = 1
                list_time.clear(), list_predict.clear(), list_true.clear()
                start_time = time.time()

            self.cps_client_socket.close()
            self._cps_socket.close()
            self.__cps_sockect_connection(initalize=False, **self._kwargs)

    def send_data(self, data):
        # try:
        data_string = ",".join([
            data["time"],
            data["center_temp"],
            data["left_temp"],
            data["right_temp"],
            data["center_sim_temp"],
            data["velocity"],
            data["current"],
            data["voltage"],
            data["target_temp"],
            data["one_cycle"],
            data["results"],
            
        ])
        data_bytes = data_string.encode('utf-8')
        self.cps_client_socket.sendall(data_bytes) 

    def send_image(self, image:np.ndarray):
        image_size = len(image)
        if image_size <= 0 or image_size > 5 * 1024 * 1024:
            print(f"[Python] Invalid image size: {image_size}")
            return
        self.cps_client_socket.sendall(struct.pack(">I", image_size))  
        self.cps_client_socket.sendall(image)  


    def make_plot(self, times, predicts, trues, target_tem):
        times = np.array(times, dtype=np.float32)
        predicts = np.array(predicts, dtype=np.float32).swapaxes(0,1) 
        trues = np.array(trues, dtype=np.float32).swapaxes(0,1) 
        target_tem = target_tem 
        fig, ax = plt.subplots(1, 3, figsize=(5, 2))  
        for idx, (predict, true) in enumerate(zip(predicts, trues)):
            if idx == 0:
                ax[idx].plot(times, predict, label=f"Predicted Temperature", color="green")
                ax[idx].plot(times, true, label=f"Actual Temperature", color="blue")
                ax[idx].axhline(y=target_tem, color="red", linestyle="--", label="Target Temperature")
                ax[idx].set_ylabel(f"Temperature (°C)")
                ax[idx].set_xlabel("Time (s)")
            else:
                ax[idx].plot(times, predict,color="green")
                ax[idx].plot(times, true, color="blue")
                ax[idx].axhline(y=target_tem, color="red", linestyle="--")
                
            if idx == 1:
                ax[idx].set_title("Real-time Temperature Prediction")
            ax[idx].grid(True)

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmpfile:
            fig.savefig(tmpfile.name, format="jpg")
            tmpfile.seek(0)
            image_data = tmpfile.read()
        plt.close(fig)
        return image_data
    
if __name__ == '__main__':
    import argparse    # 1. argparse를 import한다.
    
    memory_names = pd.read_csv(os.path.join(os.getcwd(),'memory_names.txt'))
    memory_temp_ids = [key_value[1][0] for key_value in memory_names.items() if key_value[0] in ['중앙온도(℃)', ]] ## TODO 
    memory_ids = memory_names.values[0]
    
    parser = argparse.ArgumentParser(description='CPS 최종 테스트')   
    parser.add_argument('--device', type = str , help='디바이스 설정', default='cpu')   
    parser.add_argument('--path', type = str , help='모델 파라미터 경로', default=os.path.join(r'C:\Users\kjun9\OneDrive\바탕 화면\cps_ws\model_weight\predict_net_seq_9_Bat_256_Epo_100_1'))   
    parser.add_argument('--cps_ip', type = str ,help = 'cps ip', default='127.0.0.1')   
    parser.add_argument('--cps_port', type = str ,help = 'cps port', default='5000')   
    parser.add_argument('--seq_size',type= int, help='window size', default=10)
    args = parser.parse_args()    # 4. 인수를 분석
    cps_model = CPSModel(memory_ids, memory_temp_ids , **vars(args))
    cps_model.run()
