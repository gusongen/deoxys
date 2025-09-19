import argparse
import time

from deoxys.franka_interface import FrankaInterface
from deoxys.utils.config_utils import get_default_controller_config
from deoxys.utils.input_utils import input2action
from deoxys.utils.io_devices import SpaceMouse
from deoxys.utils.log_utils import get_deoxys_example_logger
import numpy as np
import rospy
import subprocess
from geometry_msgs.msg import PoseStamped, PointStamped


logger = get_deoxys_example_logger()

class Franka_Control:
    def __init__(self, freq):
        self.freq = freq
        rospy.init_node('franka_control', anonymous=True)
        self.state_pub = rospy.Publisher('/robot_state', PoseStamped, queue_size=20)
        self.gripper_pub = rospy.Publisher('/gripper_width', PointStamped, queue_size=20)
        time.sleep(0.5)
        

    def main(self, args):

        device = SpaceMouse(vendor_id=args.vendor_id, product_id=args.product_id)
        device.start_control()
        # reset arm
        # subprocess.run(["python", "examples/reset_robot_joints.py"]) 
        rate = rospy.Rate(self.freq)
        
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
            start = True

            # print(f'start to pub trajectory with Feq={self.freq}')
            
            joint_pos = np.array(last_state.q)
            current_time = rospy.Time.now()
            pose_msg = PoseStamped()
            pose_msg.header.stamp = current_time
            pose_msg.header.frame_id = "base_link"
            pose_msg.pose.position.x = joint_pos[0]
            pose_msg.pose.position.y = joint_pos[1]
            pose_msg.pose.position.z = joint_pos[2]
            pose_msg.pose.orientation.x = joint_pos[3]
            pose_msg.pose.orientation.y = joint_pos[4]
            pose_msg.pose.orientation.z = joint_pos[5]
            pose_msg.pose.orientation.w = joint_pos[6]
            self.state_pub.publish(pose_msg)


            gripper_msg = PointStamped()
            gripper_msg.header.stamp = current_time
            gripper_msg.header.frame_id = "gripper_link"
            gripper_msg.point.x = last_gripper_q
            gripper_msg.point.y = 0.0
            gripper_msg.point.z = 0.0
            self.gripper_pub.publish(gripper_msg)

            rate.sleep()

            # state_dict = {
            #     "ee_states": np.array(last_state.O_T_EE),  # (16,) transform matrix
            #     "joint_states": np.array(last_state.q), #(7,) 关节
            #     "gripper_states": last_gripper_q, # 0.07902458310127258

            # }
            # end_time = time.time_ns()
            # logger.debug(f"Time duration: {((end_time - start_time) / (10**9))}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--interface-cfg", type=str, default="config/charmander.yml")
    parser.add_argument("--controller-type", type=str, default="OSC_YAW")
    parser.add_argument("--vendor-id", type=int, default=9583)
    parser.add_argument("--product-id", type=int, default=50746)

    args = parser.parse_args()

    robot_controller = Franka_Control(freq=120)
    robot_controller.main(args)
