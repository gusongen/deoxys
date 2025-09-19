import argparse
import time

from deoxys.franka_interface import FrankaInterface
from deoxys.utils.config_utils import get_default_controller_config
from deoxys.utils.input_utils import input2action
from deoxys.utils.io_devices import SpaceMouse
from deoxys.utils.log_utils import get_deoxys_example_logger
import numpy as np
import subprocess


logger = get_deoxys_example_logger()


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--interface-cfg", type=str, default="config/charmander.yml")
    parser.add_argument("--controller-type", type=str, default="OSC_YAW")

    parser.add_argument("--vendor-id", type=int, default=9583)
    parser.add_argument("--product-id", type=int, default=50746)

    args = parser.parse_args()

    device = SpaceMouse(vendor_id=args.vendor_id, product_id=args.product_id)
    device.start_control()

    # reset arm
    subprocess.run(["python", "examples/reset_robot_joints.py"]) 
    
    robot_interface = FrankaInterface(args.interface_cfg, use_visualizer=False)

    controller_type = args.controller_type
    controller_cfg = get_default_controller_config(controller_type=controller_type)
    # controller_cfg = YamlConfig("config/osc-pose-controller.yml").as_easydict()

    robot_interface._state_buffer = []
    start = False  #避免静止帧
    
    while True:
        start_time = time.time_ns()

        action, grasp = input2action(
            device=device,
            controller_type=controller_type,
        )

        if action is None:
            continue
            
        print(action.shape)

        robot_interface.control(
            controller_type=controller_type,
            action=action,
            controller_cfg=controller_cfg,
        )

        if len(robot_interface._state_buffer) == 0:
            continue
        last_state = robot_interface._state_buffer[-1]
        last_gripper_q = robot_interface.last_gripper_q
        if np.linalg.norm(action[:-1]) < 1e-3 and not start:
            continue
        start=True
        state_dict = {
            # "ee_states": np.array(last_state.O_T_EE),  # (16,) transform matrix
            "joint_states": np.array(last_state.q), #(7,) 关节
            "gripper_states": last_gripper_q, # 0.07902458310127258

        }
        end_time = time.time_ns()
        logger.debug(f"Time duration: {((end_time - start_time) / (10**9))}")



if __name__ == "__main__":
    main()
