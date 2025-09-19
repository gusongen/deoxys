# 代码连接两个相机L515和D435，并保存数据
# 两个相机均按照30Hz采集数据，但是按照20Hz保存数据

import pyrealsense2 as rs
import numpy as np
import os
import pickle
import time
import argparse
import threading
import sys
import select
import cv2
from datetime import datetime
from collections import Counter
# import open3d as o3d
import json
import queue

def get_unique_camera_short_name(name,counter):
    name=name.split(' ')[-1]
    counter[name]=counter.get(name,0)+1
    name=f"{name}_{counter[name]}"
    return name
    
# def parse_realsense_intrinsic(intrinsic):
#     K=np.eye(3)
#     K[0,0]=intrinsic.fx
#     K[0,2]=intrinsic.ppx
#     K[1,1]=intrinsic.fy
#     K[1,2]=intrinsic.ppy
#     return K

def save_camera_data(camera_info,depth_image, color_image, color_timestamp):
    dst_folder=camera_info['data_folder']
    os.makedirs(dst_folder, exist_ok=True)

    # Prepare data dictionary
    data = {
        # "depth_image": depth_image,
        # "color_image": color_image,
        "depth_scale": camera_info['depth_scale'],
        "intrinsics": camera_info['intrinsics'],
    }
    
    # 使用 color_timestamp 作为文件名
    depth_file = f"{color_timestamp}.npy"
    rgb_file = f"{color_timestamp}.png"
    depth_file_path = os.path.join(dst_folder, depth_file)
    rgb_file_path = os.path.join(dst_folder, rgb_file)
    np.save(depth_file_path, depth_image)
    cv2.imwrite(rgb_file_path, color_image)

    # save pcd
    # Convert depth to meters for back-projection
    pcd = get_pcd_from_depth_image(depth_image, color_image, camera_info['intrinsics'])
    o3d.io.write_point_cloud(os.path.join(dst_folder, f"{color_timestamp}.ply"), pcd)

def get_pcd_from_depth_image(depth_image, rgb_image, K):
    """
    Build point cloud from a depth image aligned to the RGB frame using camera intrinsics.

    depth_image: (H, W) depth in meters (float or uint16 scaled to meters already)
    rgb_image:   (H, W, 3) BGR image from OpenCV
    intrinsics:  rs.intrinsics or dict with keys: fx, fy, ppx, ppy, width, height
    """
    # Handle intrinsics whether it's an rs.intrinsics or a dict

    fx= K['fx']
    fy= K['fy']
    cx = K['ppx']
    cy = K['ppy']
    height = K['height']
    width = K['width']
    # Ensure expected shapes
    depth_image = np.asarray(depth_image)
    rgb_image = np.asarray(rgb_image)
    assert rgb_image.shape[:2] == depth_image.shape[:2] == (height, width), "RGB shape does not match intrinsics"

    # Convert depth to float meters
    if depth_image.dtype != np.float32 and depth_image.dtype != np.float64:
        depth_meters = depth_image.astype(np.float32)
    else:
        depth_meters = depth_image.astype(np.float32)

    # Pixel grid
    v_coords, u_coords = np.meshgrid(np.arange(height, dtype=np.float32),
                                     np.arange(width, dtype=np.float32),
                                     indexing='ij')

    Z = depth_meters
    valid = Z > 0
    # Back-project
    X = (u_coords - cx) * Z / fx
    Y = (v_coords - cy) * Z / fy

    points = np.stack((X[valid], Y[valid], Z[valid]), axis=-1)

    # Colors: convert BGR (OpenCV) to RGB and normalize to [0,1]
    rgb = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
    colors = (rgb.reshape(-1, 3) / 255.0).astype(np.float32)
    colors = colors[valid.reshape(-1)]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd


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
            # creat save dir
            # data_folder = os.path.join(root_dir, exp_number, camera_name)
            # os.makedirs(data_folder, exist_ok=True)
            # camera_info['data_folder'] = data_folder
            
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
            # with open(os.path.join(data_folder, "info.json"), "w") as f:
            #     json.dump(info_json, f)

            # wait for auto-explosure
            for i in range(10):
                pipeline.wait_for_frames()

        # 对齐对象
        self.align_to = rs.stream.color
        self.align = rs.align(self.align_to)
        self.dt=1/sample_freq
        self.running = True
        # # async save queue and worker
        # self.save_queue = queue.Queue(maxsize=0)
        # self._worker_thread = threading.Thread(target=self._save_worker, daemon=True)
        # self._worker_thread.start()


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
            # aligned_depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
        
            # 验证帧的有效性
            # if not aligned_depth_frame or not color_frame:
            #     continue
            # # 转换数据为 NumPy 数组
            # depth_image = np.asanyarray(aligned_depth_frame.get_data())*camera_info['depth_scale']
            color_image = np.asanyarray(color_frame.get_data())
            color_image=color_image[...,::-1]
            res[camera_info['camera_name']]={
                'rgb':color_image,
                # 'depth':xxxxx
            }

            # # enqueue save task without blocking capture loop
            # try:
            #     self.save_queue.put_nowait((camera_info, depth_image.copy(), color_image.copy(), color_timestamp))
            # except queue.Full:
            #     # if ever bounded in future, drop frame to keep realtime
            #     pass
            # # print('@'*50,time.time()-tic)
        # time.sleep(self.dt)
        return res
        # continue until stopped
        # break #DEBUG
    
        # finally:
        #     self.running = False  # 确保停止运行
        #     for _,camera_info in self.connect_device.items():
        #         pipeline=camera_info['pipeline']
        #         pipeline.stop()  # 停止每个相机的流
        #     print("All pipelines stopped.")
            # drain queue and stop worker
    #         self.save_queue.put(None)
    #         self._worker_thread.join()

    # def _save_worker(self):
    #     while True:
    #         item = self.save_queue.get()
    #         if item is None:
    #             self.save_queue.task_done()
    #             break
    #         camera_info, depth_image, color_image, color_timestamp = item
    #         # try:
    #         save_camera_data(camera_info, depth_image, color_image, color_timestamp)
    #         # except Exception as e:
    #         #     # simple logging, keep worker alive
    #         #     print(f"[save_worker] error: {e}")
    #         # finally:
    #         self.save_queue.task_done()

def main():
    # 使用 argparse 获取命令行参数
    parser = argparse.ArgumentParser(description="Run RealSense data collection.")
    parser.add_argument(
        "--root_dir", 
        type=str, 
        default="/home/tars/3D-VLA/calib_camera", 
        help="Path to the base folder where data will be saved."
    )
    parser.add_argument(
        "--exp_number",
        type=str,
        # required=True,
        default=None,
        help="Experiment number (e.g., '0001', '0002')."
    )
    args = parser.parse_args()
    if args.exp_number is None:
        args.exp_number = datetime.now().strftime("%Y%m%d_%H%M%S")
    else:
        try:
            args.exp_number = args.exp_number.zfill(4)
        except:
            pass

    # 使用传入的文件夹路径和实验编号运行
    realsense = Realsense(root_dir=args.root_dir, exp_number=args.exp_number)
    realsense.run()

if __name__ == "__main__":
    main()

# python scripts/I02VisData.py --base_folder data_save/vis_data --base_folder515 data_save/vis_data515 --exp_number 1


######################################
# 515:
# depth_image: (720, 1280)
# color_image: (720, 1280, 3)

# 435:
# depth_image: (480, 640)
# color_image: (480, 640, 3)


###############    515    ################
# RGB
# K: [901.8602294921875, 0.0, 651.3951416015625, 0.0, 902.137451171875, 361.86859130859375, 0.0, 0.0, 1.0]

# fx, fy = 901.8602294921875, 902.137451171875  # Focal lengths in x and y
# cx, cy = 651.3951416015625, 361.86859130859375  # Principal point (image center)

# Depth
# K: [457.41796875, 0.0, 324.17578125, 0.0, 457.3828125, 254.12890625, 0.0, 0.0, 1.0]

# fx, fy = 457.41796875, 457.3828125  # Focal lengths in x and y
# cx, cy = 324.17578125, 254.12890625

###############    435    ################
# RGB
# K: [605.3081665039062, 0.0, 323.8162536621094, 0.0, 604.8521728515625, 242.88427734375, 0.0, 0.0, 1.0]

# fx, fy = 605.3081665039062, 604.8521728515625  # Focal lengths in x and y
# cx, cy = 323.8162536621094, 242.88427734375  # Principal point (image center)

# Depth
# K: [387.8260192871094, 0.0, 315.9963684082031, 0.0, 387.8260192871094, 244.13214111328125, 0.0, 0.0, 1.0]


# fx, fy = 387.8260192871094, 387.8260192871094  # Focal lengths in x and y
# cx, cy = 315.9963684082031, 244.13214111328125