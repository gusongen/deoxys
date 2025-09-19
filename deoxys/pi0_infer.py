import argparse
import time

from deoxys.franka_interface import FrankaInterface
from deoxys.utils.config_utils import get_default_controller_config
from deoxys.utils.input_utils import input2action
from deoxys.utils.log_utils import get_deoxys_example_logger
import numpy as np
import subprocess

import dataclasses
import logging

from openpi_client import action_chunk_broker
from openpi_client import websocket_client_policy as _websocket_client_policy
from openpi_client.runtime import runtime as _runtime
from openpi_client.runtime.agents import policy_agent as _policy_agent
from openpi_client import image_tools
import tyro
from realsense import  Realsense
import cv2
from deoxys.utils import YamlConfig
from tqdm import tqdm
import os

logger = get_deoxys_example_logger()

def task_name_to_prompt(task_name: str) -> str:
    return task_name.replace("_", " ")

@dataclasses.dataclass
class Args:
    host: str = "127.0.0.1"
    port: int = 8010



    num_episodes: int = 1
    max_episode_steps: int = 1000

    # robo config 
    interface_cfg:str = "config/charmander.yml"
    controller_type: str = "JOINT_POSITION"


    # episode settings
    max_timesteps:int = 300
    # action_horizon: int = 25 #Pi0
    action_horizon: int = 20 #ACT
    env_max_reward:int =1
    max_episodes:int = 25

    # novel view generation settings
    use_custom_camera:bool =False
    custom_camera_delta:int =0
    use_novel_view_gen:bool =True

    # task_name="box_on_shelf"
    task_name="put box on the shelf"

    # cam_key='D435I_1'   #新视角
    cam_key='D435I_2'   #训练视角
    # cam_key='D435I_3'   #新视角
    
    # api
    api_server:str = "http://localhost:8000"

    # replay
    log_root='logs/recorded_actions'

def main(args: Args):

    # reset arm
    subprocess.run(["python", "examples/reset_robot_joints.py"]) 

    realsense=Realsense()
    
    robot_interface = FrankaInterface(args.interface_cfg, use_visualizer=False)

    controller_type = args.controller_type
    # controller_cfg = get_default_controller_config(controller_type=controller_type)
    # controller_cfg = YamlConfig("config/osc-pose-controller.yml").as_easydict()
    controller_cfg = YamlConfig("config/joint-position-controller.yml").as_easydict()


    robot_interface._state_buffer = []


    # while True:
    #     try:
    client = _websocket_client_policy.WebsocketClientPolicy(
            host=args.host,
            port=args.port,
        )
        # except:
            # import time
            # time.sleep(5)
    logging.info(f"Server metadata: {client.get_server_metadata()}")

    timestamp=time.strftime(r"%Y%m%d_%H%M%S")
    os.makedirs(args.log_root,exist_ok=True)
    f_recorded_actions=open(f'{args.log_root}/{timestamp}.txt','w')
    for step in tqdm(range(args.max_timesteps)):
    # while True:
        start_time = time.time_ns()
        if step%args.action_horizon==0:
            # get observation from realsense

            obs=realsense.step()
            img=obs[args.cam_key]['rgb']
            img=cv2.resize(img,None,fx=0.5,fy=0.5)
            # print(img.shape)

            last_state = robot_interface._state_buffer[-1]
            last_gripper_q = robot_interface.last_gripper_q
            observation = {
                "observation.images.front": image_tools.convert_to_uint8(
                    img
                ),
                "observation.state": np.array(np.append(last_state.q, last_gripper_q)),
                "prompt": task_name_to_prompt(args.task_name),
            }
                    # call policy
            # call policy
            tic=time.time()
            # while 1:
            #     try:
            action_chunk = client.infer(observation)["actions"]
                # except Exception:
                #     time.sleep(1)
            print('@'*50,'API call:',time.time()-tic)
            assert action_chunk.shape[1] == 8
            assert action_chunk.shape[0] >= args.action_horizon

        action = action_chunk[step%args.action_horizon]
        # action = action_chunk[0]
        action = action.copy()
        action[7]=(action[7]/0.08) #to 0-1
        action[7]=np.clip(action[7],0,1)
        action[7]=int(action[7]>0.9)  #  二值化
        action[7]=-action[7]
        if action is None:
            continue
        
        # save action for replay
        f_recorded_actions.write(' '.join(action.astype(str))+'\n')
        # continue #debug
        for i in range(10):
            robot_interface.control(
                controller_type=controller_type,
                action=action,
                controller_cfg=controller_cfg,
            )
            time.sleep(0.001)
        end_time = time.time_ns()
        logger.debug(f"Time duration: {((end_time - start_time) / (10**9))}")
        # time.sleep()
    f_recorded_actions.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    tyro.cli(main)
