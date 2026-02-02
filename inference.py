import time, os, socket, tempfile, struct
import torch as th 
import torch.nn as nn 
import numpy as np 
import matplotlib.pyplot as plt
from collections import deque
from neural_net.predict_net import PredictNetwork
import pandas as pd 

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
        self._plc_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._plc_socket.bind((kwargs['plc_ip'], int(kwargs['plc_port'])))
        self._plc_socket.listen(1)
        print("plc가 준비되었습니다. 연결을 기다리는 중...")
        self.plc_client_socket, addr = self._plc_socket.accept()
        print(f"연결된 plc 클라이언트: {addr}")


    def __cps_sockect_connection(self, initalize = True ,**kwargs ):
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
    
    def _get_data(self, **kwargs):
        def _extract_last_4bytes_to_int(data_str):
            hex_str = data_str[-4:]
            clean_hex_str = ''.join([c for c in hex_str if '0' <= c <= '9' or 'a' <= c <= 'f' or 'A' <= c <= 'F'])
            reversed_hex_str = clean_hex_str[2:] + clean_hex_str[:2]  # swap pairs of characters
            return int(reversed_hex_str, 16)

        def _transform_data(output, init_data):
            target_temp = init_data[5]
            init_vel = init_data[1]
            
            if self.window.maxlen > len(self.window):
               
                for _ in range(self.window.maxlen):
                    self.window.append(np.concatenate([[target_temp, init_vel], output ]))
            else:
                self.window.append(np.concatenate([[target_temp, init_vel], output ]))
            x_value = np.array(self.window)
            y_value = np.array([self.window[-1][2],self.window[-1][6] ,self.window[-1][7]]).astype(np.float32)
        
            return x_value, y_value

        output = []
        for ns in self._memory_ids:
            a = bytes(ns, 'utf-8')
            message = (b'LSIS-XGT\n\n\n\n\xA0\x33\x00\x00\x12\x00\x02\x00\x54\x00\x02\x00\00\00\x01\x00\x08\x00%DW'+a)
            self._plc_socket.send(message) # 메세지를 보낸다.
            data = self._plc_socket.recv(kwargs['buffer_size']) # 메세지를 받는다
            data = _extract_last_4bytes_to_int(data.hex())
            data = data/10.0 if data<6000.0 else 0. 
            output.append(data)
            if ns in memory_temp_ids:
                if ns == '':
                    self._current_temper_left = data
                elif  ns == '':
                    self._current_temper_right = data
                else:
                    self._current_temper_middle = data
                        
        if not self._iter_once:
            self._iter_once = True
            self.init_data.append(output)
        output, y_output = _transform_data(output, self.init_data[0])
 
        return output, y_output

    def run(self):
        device = self._kwargs['device']
        def _transform_str(infer_data: float, divide_ten: bool = False):
            return str(np.round(infer_data, 3)) if not divide_ten else str(np.round(infer_data/10, 3))
        while True:
            start_time = time.time()
            input_x, y_output = self._get_data(**self._kwargs)
            if len(input_x.shape)<3 :
                input_x = th.from_numpy(input_x).to(device).unsqueeze(0)
            else:
                input_x = th.from_numpy(input_x).to(device)
            with th.no_grad():
                predict = self._model(input_x)
                predict = predict.cpu().numpy()[0]
                input_x = input_x.cpu().numpy()[0][-1]

            self.list_true.append(y_output)
            self.list_predict.append(predict)
            result_r = 1.
            result_l = 1.
            result_m = 1.
            if len(self.list_predict)>1:
                result_m -= (self._current_temper_middle - self.list_predict[-2][0]) / self._current_temper_middle
                result_l -= (self._current_temper_left - self.list_predict[-2][1]) / self._current_temper_left
                result_r -= (self._current_temper_right -  self.list_predict[-2][2]) / self._current_temper_right
            result = str(np.mean((result_m) + (result_l) + (result_r)) * 100 / 3 )

            timer = time.time() - start_time
            self.list_time.append(timer)
            hz_ = time.time()
            timer = time.time() - start_time
            time_data = _transform_str(timer)
            center_temperature_data = _transform_str(predict[0])
            left_temperature_data = _transform_str(predict[1])
            right_temperature_data = _transform_str(predict[2])
            center_sim_temperature_data = _transform_str(input_x[-1])
            roll_velocity_data = _transform_str(input_x[-7])
            roll_current_data = _transform_str(input_x[-6])
            roll_voltage_data = _transform_str(input_x[-5])
            setting_target_temperature_data = _transform_str(input_x[-4])
            one_cycle =  format(time.time() -hz_, ".5f") 
            one_cycle_data = _transform_str(one_cycle) 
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
                "one_cycle": one_cycle_data ,
                "result": result
            }
            self.send_data(data)
            image = self.make_plot(input_x[-4])
            if image is not None:
                self.send_image(image)
                self.image_buffer.append(image)
            else:
                self.send_image(self.image_buffer[0])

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
            data["result"],
            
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


    def make_plot(self, target_tem):
        times = np.array(self.list_time, dtype=np.float32)
        predicts = np.array(self.list_predict, dtype=np.float32).swapaxes(0,1) 
        trues = np.array(self.list_true, dtype=np.float32).swapaxes(0,1) 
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
    parser.add_argument('--path', type = str , help='모델 파라미터 경로', default=os.path.join(os.getcwd(),'logs','predict_net_seq_10_Bat_256_Epo_100_3'))   
    parser.add_argument('--cps_ip', type = str ,help = 'cps ip', default='127.0.0.1')   
    parser.add_argument('--cps_port', type = str ,help = 'cps port', default='5000')   
    parser.add_argument('--plc_ip', type = str ,help = 'plc ip', default='192.168.1.101')   
    parser.add_argument('--plc_port', type = str ,help = 'plc port', default='2005')   
    parser.add_argument('--seq_size',type= int, help='window size', default=10)
    args = parser.parse_args()    # 4. 인수를 분석
    cps_model = CPSModel(memory_ids, memory_temp_ids , **vars(args))
    cps_model.run()