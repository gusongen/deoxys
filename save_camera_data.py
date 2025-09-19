import threading
import time
import numpy as np
import pyrealsense2 as rs
from collections import Counter


class Realsense:
    def __init__(self, sample_freq=20):
        # 初始化 RealSense 管道
        self.connect_device = {}

        counter=Counter()
        # 连接设备并获取可用设备列表
        for d in rs.context().devices:
            if d.get_info(rs.camera_info.name).lower() == 'platform camera':
                continue
            serial_number=d.get_info(rs.camera_info.serial_number)
            camera_name=d.get_info(rs.camera_info.name)
            camera_name=get_unique_camera_short_name(camera_name,counter)  # TODO might by different every run
            self.connect_device[serial_number]={
                "camera_name": camera_name,
            }
        print('@'*50,len(self.connect_device))
        # 确保至少有两个相机连接
        assert len(self.connect_device) >= 2, "至少需要两个 RealSense 相机"
        
        # 配置每个相机
        for idx,camera_info in self.connect_device.items():
            camera_name = camera_info['camera_name']
            
            # setup pipeline
            pipeline = rs.pipeline()
            config = rs.config()
            config.enable_device(idx)
            if '515' in camera_name:
                config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
                # config.enable_stream(rs.stream.color, 1920, 1080, rs.format.bgr8, 30)
            else:
                config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
            
            camera_info['pipeline'] = pipeline
            camera_info['config'] = config
            # 启动管道
            pipeline.start(config)
            profile = pipeline.get_active_profile()
            depth_sensor = profile.get_device().first_depth_sensor()
            camera_info['depth_scale'] = depth_sensor.get_depth_scale()
            rgb_stream = profile.get_stream(rs.stream.color)
            intr = rgb_stream.as_video_stream_profile().get_intrinsics()

            intr_dict = {
                "width": int(intr.width),
                "height": int(intr.height),
                "ppx": float(intr.ppx),
                "ppy": float(intr.ppy),
                "fx": float(intr.fx),
                "fy": float(intr.fy),
                "model": str(intr.model),
                "coeffs": [float(c) for c in getattr(intr, 'coeffs', [0, 0, 0, 0, 0])],
            }
            camera_info['intrinsics']=intr_dict
            info_json = {
                "depth_scale": camera_info['depth_scale'],
                "intrinsics": intr_dict,
            }
            for i in range(10):
                pipeline.wait_for_frames()

        # 对齐对象
        self.align_to = rs.stream.color
        self.align = rs.align(self.align_to)
        self.dt=1/sample_freq
        self.running = True


    def step(self):

        # 获取对齐时间戳
        color_timestamp = str(int(round(time.time(),3)*1000))  # 颜色帧时间戳
        res={}
        for i, (_,camera_info) in enumerate(self.connect_device.items()):
            tic=time.time()
            # 从每个相机获取颜色和深度帧
            pipeline=camera_info['pipeline']
            frames = pipeline.wait_for_frames()

            # 对齐深度帧到颜色帧
            aligned_frames = self.align.process(frames)

            # 获取对齐的帧
            aligned_depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
        
            # 验证帧的有效性
            if not aligned_depth_frame or not color_frame:
                continue
            # # 转换数据为 NumPy 数组
            depth_image = np.asanyarray(aligned_depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())
            color_image=color_image[...,::-1]
            res[camera_info['camera_name']]={
                'rgb':color_image,
                'depth':depth_image
            }

            save_path = "111.pkl"
            threaded_save(res, save_path)

        return res
    
def save_obs(res, save_path):
    file = open(save_path, 'wb')
    pickle.dump(res, file)
    file.close()
    
def threaded_save(data, file_path):
    """创建线程以非阻塞方式保存 NumPy 数组"""
    thread = threading.Thread(target=save_obs, args=(data, file_path))
    thread.start()
    return thread

if __name__ == "__main__":
    realsense = Realsense(sample_freq=15)
    realsense.run()