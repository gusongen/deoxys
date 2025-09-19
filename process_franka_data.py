import numpy as np
import os
import pickle
import cv2
import argparse
import h5py
import matplotlib.pyplot as plt

def visualize_depth(save_path, depth):
    depth_clipped = np.clip(depth, 0, 1500)
    
    mask = (depth_clipped > 0)
    norm = np.zeros_like(depth_clipped, dtype=np.float32)
    if np.any(mask):
        norm[mask] = (depth_clipped[mask] / 1500.0)
    
    cmap = plt.get_cmap('jet')
    color_img = np.zeros((depth.shape[0], depth.shape[1], 3), dtype=np.uint8)
    if np.any(mask):
        colored = cmap(norm)
        color_img[mask] = (colored[mask, :3] * 255).astype(np.uint8)

    cv2.imwrite(save_path, cv2.cvtColor(color_img, cv2.COLOR_RGB2BGR))

def plot_joint_angles(save_path, joint_angles):
    joint_angles = np.asarray(joint_angles)
    n = joint_angles.shape[0]
    x = np.arange(n)
    fig, axes = plt.subplots(7, 1, figsize=(8, 14), sharex=True)
    
    for i in range(7):
        axes[i].plot(x, joint_angles[:, i], label=f'Joint {i+1}')
        axes[i].set_ylabel(f'J{i+1} Angle')
        axes[i].legend(loc='upper right')
        axes[i].grid(True)
    
    axes[-1].set_xlabel('Frame Index')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)

def align_timestamps(standard_ts, other_ts):
    standard_ts = np.asarray(standard_ts)
    other_ts = np.asarray(other_ts)
    indices = np.abs(standard_ts[:, None] - other_ts[None, :]).argmin(axis=1)
    aligned_other_ts = other_ts[indices]
    return aligned_other_ts, indices

def find_nearest_frame(target_time, ts_array):
    ts_array = np.asarray(ts_array)
    idx = np.abs(ts_array - target_time).argmin()
    nearest_time = ts_array[idx]
    return idx, nearest_time

def sort_by_timestamp(data_array, timestamps):
    data_array = np.array(data_array)
    timestamps = np.array(timestamps)
    
    assert len(data_array) == len(timestamps), "数据数组和时间戳长度不匹配"
    
    sorted_indices = np.argsort(timestamps)
    
    sorted_array = data_array[sorted_indices]
    sorted_timestamps = timestamps[sorted_indices]
    
    return sorted_array, sorted_timestamps

def save_hdf5(save_dir, task_name, episode_num, image_arrays_dict, depth_arrays_dict, robot_state_arrays, abs_action_arrays):
    data_dict = {
        '/action': [], 
        '/observations/qpos': [],
    }
    camera_name_list = ['right', 'front', 'left']
    for cam_name in camera_name_list:
        data_dict[f'/observations/images/{cam_name}'] = []
        data_dict[f'/observations/depths/{cam_name}'] = []
    data_dict['/action'] = abs_action_arrays
    for cam_name in camera_name_list:
        data_dict[f'/observations/images/{cam_name}'] = image_arrays_dict[cam_name] # 480， 640， 3
        data_dict[f'/observations/depths/{cam_name}'] = depth_arrays_dict[cam_name]
    data_dict['/observations/qpos'] = robot_state_arrays

    dataset_path = os.path.join(save_dir,'hdf5',task_name, f'episode_{episode_num}') # save path
    os.makedirs(os.path.dirname(dataset_path), exist_ok=True)

    max_timesteps = robot_state_arrays.shape[0]
    with h5py.File(dataset_path + '.hdf5', 'w', rdcc_nbytes=1024 ** 2 * 2) as root: 
        action = root.create_dataset('action', (max_timesteps, 8))
        obs = root.create_group('observations')
        image = obs.create_group('images')
        depth = obs.create_group('depths')
        for cam_name in camera_name_list:
            image_shape = image_arrays_dict[cam_name].shape[1:]
            depth_shape = depth_arrays_dict[cam_name].shape[1:]
            image.create_dataset(cam_name, (max_timesteps, image_shape[0], image_shape[1], image_shape[2]), dtype='uint8',chunks=(1, image_shape[0], image_shape[1], image_shape[2]), )
            depth.create_dataset(cam_name, (max_timesteps, depth_shape[0], depth_shape[1]), dtype='float32',chunks=(1, depth_shape[0], depth_shape[1]))
        qpos = obs.create_dataset('qpos', (max_timesteps, 8))

        for name, array in data_dict.items():
            root[name][...] = array
        # print(f"demo {ex_idx} save successfully")

def downsample_images(images, target_size=(320, 240)):
    n = images.shape[0]
    downsampled = np.zeros((n, target_size[1], target_size[0], 3), dtype=images.dtype)
    
    for i in range(n):
        downsampled[i] = cv2.resize(images[i], target_size, interpolation=cv2.INTER_AREA)
    
    return downsampled

def process_data(episode_path, save_data, task, episode_num, visualize, save_path):
    try:
        depth_path = os.path.join(episode_path, 'depth.pkl')
        image_path = os.path.join(episode_path, 'image.pkl')
        state_path = os.path.join(episode_path, 'state.pkl')

        depth_data = pickle.load(open(depth_path, 'rb'))
        image_data = pickle.load(open(image_path, 'rb'))
        state_data = pickle.load(open(state_path, 'rb'))

        camera1_image = np.array(image_data['camera1']['image'])
        camera2_image = np.array(image_data['camera2']['image'])
        camera3_image = np.array(image_data['camera3']['image'])
        camera1_depth = np.array(depth_data['camera1']['depth'])
        camera2_depth = np.array(depth_data['camera2']['depth'])
        camera3_depth = np.array(depth_data['camera3']['depth'])

        camera1_image_timestamps = np.array(image_data['camera1']['timestamps'])
        camera2_image_timestamps = np.array(image_data['camera2']['timestamps'])
        camera3_image_timestamps = np.array(image_data['camera3']['timestamps'])
        camera1_depth_timestamps = np.array(depth_data['camera1']['timestamps'])
        camera2_depth_timestamps = np.array(depth_data['camera2']['timestamps'])
        camera3_depth_timestamps = np.array(depth_data['camera3']['timestamps'])

        camera1_image, camera1_image_timestamps = sort_by_timestamp(camera1_image, camera1_image_timestamps)
        camera2_image, camera2_image_timestamps = sort_by_timestamp(camera2_image, camera2_image_timestamps)
        camera3_image, camera3_image_timestamps = sort_by_timestamp(camera3_image, camera3_image_timestamps)
        camera1_depth, camera1_depth_timestamps = sort_by_timestamp(camera1_depth, camera1_depth_timestamps)
        camera2_depth, camera2_depth_timestamps = sort_by_timestamp(camera2_depth, camera2_depth_timestamps)
        camera3_depth, camera3_depth_timestamps = sort_by_timestamp(camera3_depth, camera3_depth_timestamps)

        camera1_timestamps = camera1_image_timestamps[:min(len(camera1_image_timestamps), len(camera1_depth_timestamps))]
        camera2_timestamps = camera2_image_timestamps[:min(len(camera2_image_timestamps), len(camera2_depth_timestamps))]
        camera3_timestamps = camera3_image_timestamps[:min(len(camera3_image_timestamps), len(camera3_depth_timestamps))]

        image_start_time = max([camera1_timestamps[0], camera2_timestamps[0], camera3_timestamps[0]])
        camer1_start_index, camer1_start_time = find_nearest_frame(image_start_time, camera1_timestamps)
        camer2_start_index, camer2_start_time = find_nearest_frame(image_start_time, camera2_timestamps)
        camer3_start_index, camer3_start_time = find_nearest_frame(image_start_time, camera3_timestamps)
        
        camera1_timestamps = camera1_timestamps[camer1_start_index:]
        camera2_timestamps = camera2_timestamps[camer2_start_index:]
        camera3_timestamps = camera3_timestamps[camer3_start_index:]
        camera1_image = camera1_image[camer1_start_index:]
        camera2_image = camera2_image[camer2_start_index:]
        camera3_image = camera3_image[camer3_start_index:]
        camera1_depth = camera1_depth[camer1_start_index:]
        camera2_depth = camera2_depth[camer2_start_index:]
        camera3_depth = camera3_depth[camer3_start_index:]

        end_index = min(len(camera1_timestamps), len(camera2_timestamps), len(camera3_timestamps))
        camera1_timestamps = camera1_timestamps[:end_index]
        camera2_timestamps = camera2_timestamps[:end_index]
        camera3_timestamps = camera3_timestamps[:end_index]
        camera1_image = camera1_image[:end_index]
        camera2_image = camera2_image[:end_index]
        camera3_image = camera3_image[:end_index]
        camera1_depth = camera1_depth[:end_index]
        camera2_depth = camera2_depth[:end_index]
        camera3_depth = camera3_depth[:end_index]
        
        states_array = np.array(state_data['state'])
        states_timestamps = state_data['timestamps']

        i = 0
        while (camera1_timestamps[0] + camera2_timestamps[0] + camera3_timestamps[0]) / 3 < states_timestamps[0]:
            i = i + 1
            camera1_timestamps = camera1_timestamps[i:]
            camera2_timestamps = camera2_timestamps[i:]
            camera3_timestamps = camera3_timestamps[i:]
            camera1_image = camera1_image[i:]
            camera2_image = camera2_image[i:]
            camera3_image = camera3_image[i:]
            camera1_depth = camera1_depth[i:]
            camera2_depth = camera2_depth[i:]
            camera3_depth = camera3_depth[i:]

        states_timestamps, state_indices = align_timestamps(camera1_timestamps, states_timestamps)
        states_array = states_array[state_indices]
        new_action_array = states_array[1:, ...].copy()
        action_array = np.concatenate([new_action_array, new_action_array[-1][np.newaxis, :]], axis=0)

        # camera1_image = downsample_images(camera1_image)
        # camera2_image = downsample_images(camera2_image)
        # camera3_image = downsample_images(camera3_image)

        image_arrays_dict = {'right': camera1_image[:, :, :, ::-1],
                             'front': camera2_image[:, :, :, ::-1],
                             'left': camera3_image[:, :, :, ::-1]}
        depth_arrays_dict = {'right': camera1_depth,
                             'front': camera2_depth,
                             'left': camera3_depth}

        if visualize:
            save_image_path1 = os.path.join(save_path, 'image', 'camera1')
            save_image_path2 = os.path.join(save_path, 'image', 'camera2')
            save_image_path3 = os.path.join(save_path, 'image', 'camera3')

            save_depth_path1 = os.path.join(save_path, 'depth', 'camera1')
            save_depth_path2 = os.path.join(save_path, 'depth', 'camera2')
            save_depth_path3 = os.path.join(save_path, 'depth', 'camera3')

            save_state_path = os.path.join(save_path, 'state')
            
            os.makedirs(save_image_path1, exist_ok=True)
            os.makedirs(save_image_path2, exist_ok=True)
            os.makedirs(save_image_path3, exist_ok=True)

            os.makedirs(save_depth_path1, exist_ok=True)
            os.makedirs(save_depth_path2, exist_ok=True)
            os.makedirs(save_depth_path3, exist_ok=True)

            os.makedirs(save_state_path, exist_ok=True)

            for i in range(len(camera1_image_arrays)):
                cv2.imwrite(os.path.join(save_image_path1, f'{camera1_timestamps[i]}.png'), camera1_image_arrays[i])
                cv2.imwrite(os.path.join(save_image_path2, f'{camera2_timestamps[i]}.png'), camera2_image_arrays[i])
                cv2.imwrite(os.path.join(save_image_path3, f'{camera3_timestamps[i]}.png'), camera3_image_arrays[i])

                visualize_depth(os.path.join(save_depth_path1, f'{camera1_timestamps[i]}.png'), camera1_depth_arrays[i])
                visualize_depth(os.path.join(save_depth_path2, f'{camera2_timestamps[i]}.png'), camera2_depth_arrays[i])
                visualize_depth(os.path.join(save_depth_path3, f'{camera3_timestamps[i]}.png'), camera3_depth_arrays[i])
            plot_joint_angles(os.path.join(save_state_path, 'state.png'), states_array[:, :-1])
    
        save_hdf5(save_data, task, episode_num, image_arrays_dict, depth_arrays_dict, states_array, action_array)

    except Exception as e:
        print(f"Error loading data: {episode_num}")
        return None

if __name__ == "__main__":
    parse = argparse.ArgumentParser(description='Process Config') 
    parse.add_argument('--task', type=str, help='task name')
    parse.add_argument('--vis', action='store_true', help='visualize data')
    args = parse.parse_args()

    task = args.task # 'box_on_shelf_2'
    visualize = args.vis
    data_path = f'/home/tars/franka_data_collection/{task}'
    save_data = f'/home/tars/franka_data_process/{task}'
    save_path = f'/home/tars/franka_data_vis/{task}'
    os.makedirs(data_path, exist_ok=True)
    os.makedirs(save_data, exist_ok=True)
    os.makedirs(save_path, exist_ok=True)
    data_list = sorted(os.listdir(data_path))
    episode_num = 0
    for episode in data_list:
        episode_path = os.path.join(data_path, episode)
        print('Processing Episode:', episode)
        process_data(episode_path, save_data, task, episode_num, visualize, os.path.join(save_path, episode))
        episode_num += 1
        