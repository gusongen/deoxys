import rospy
import argparse
import pickle
import os
import time
import numpy as np
from cv_bridge import CvBridge
import signal
from sensor_msgs.msg import Image
from geometry_msgs.msg import PoseStamped, PointStamped
import sensor_msgs.point_cloud2 as pc2
import message_filters

class Subscribers:
    def __init__(self, sync_mode=True, save_path=None):
        rospy.init_node('all_topics_subscriber', anonymous=True)
        self.sync_mode = sync_mode
        self.save_path = save_path
        self.bridge = CvBridge()

        self.cam_data_dict = {'camera1': {'image': [], 'timestamps': []},
                              'camera2': {'image': [], 'timestamps': []},
                              'camera3': {'image': [], 'timestamps': []}}
        self.dpt_data_dict = {'camera1': {'depth': [], 'timestamps': []},
                              'camera2': {'depth': [], 'timestamps': []},
                              'camera3': {'depth': [], 'timestamps': []}}
        self.state_data_dict = {'state':[], 'timestamps':[]}

        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)

    def synced_callback(self, cam1_img, cam1_depth, cam2_img, cam2_depth, cam3_img, cam3_depth, state, gripper):
        self.cam_data_dict['camera1']['image'].append(self.bridge.imgmsg_to_cv2(cam1_img, desired_encoding='bgr8'))
        self.cam_data_dict['camera1']['timestamps'].append(int(1000 * (cam1_img.header.stamp.secs + cam1_img.header.stamp.nsecs * 1e-9)))
        self.cam_data_dict['camera2']['image'].append(self.bridge.imgmsg_to_cv2(cam2_img, desired_encoding='bgr8'))
        self.cam_data_dict['camera2']['timestamps'].append(int(1000 * (cam2_img.header.stamp.secs + cam2_img.header.stamp.nsecs * 1e-9)))
        self.cam_data_dict['camera3']['image'].append(self.bridge.imgmsg_to_cv2(cam3_img, desired_encoding='bgr8'))
        self.cam_data_dict['camera3']['timestamps'].append(int(1000 * (cam3_img.header.stamp.secs + cam3_img.header.stamp.nsecs * 1e-9)))
        
        self.dpt_data_dict['camera1']['depth'].append(self.bridge.imgmsg_to_cv2(cam1_depth, desired_encoding='32FC1'))
        self.dpt_data_dict['camera1']['timestamps'].append(int(1000 * (cam3_img.header.stamp.secs + cam3_img.header.stamp.nsecs * 1e-9)))
        self.dpt_data_dict['camera2']['depth'].append(self.bridge.imgmsg_to_cv2(cam2_depth, desired_encoding='32FC1'))
        self.dpt_data_dict['camera2']['timestamps'].append(int(1000 * (cam3_img.header.stamp.secs + cam3_img.header.stamp.nsecs * 1e-9)))
        self.dpt_data_dict['camera3']['depth'].append(self.bridge.imgmsg_to_cv2(cam3_depth, desired_encoding='32FC1'))
        self.dpt_data_dict['camera3']['timestamps'].append(int(1000 * (cam3_img.header.stamp.secs + cam3_img.header.stamp.nsecs * 1e-9)))

        tx = state.pose.position.x,
        ty = state.pose.position.y,
        tz = state.pose.position.z,
        qx = state.pose.orientation.x,
        qy = state.pose.orientation.y,
        qz = state.pose.orientation.z,
        qw = state.pose.orientation.w,
        gw = gripper.point.x

        joint_pos = np.array([tx[0], ty[0], tz[0], qx[0], qy[0], qz[0], qw[0], gw])
        self.state_data_dict['state'].append(joint_pos)
        self.state_data_dict['timestamps'].append(int(1000 * (state.header.stamp.secs + state.header.stamp.nsecs * 1e-9)))


    def camera_1_image_callback(self, msg):
        self.cam_data_dict['camera1']['image'].append(self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8'))
        self.cam_data_dict['camera1']['timestamps'].append(int(1000 * (msg.header.stamp.secs + msg.header.stamp.nsecs * 1e-9)))

    def camera_1_depth_callback(self, msg):
        self.dpt_data_dict['camera1']['depth'].append(self.bridge.imgmsg_to_cv2(msg, desired_encoding='32FC1'))
        self.dpt_data_dict['camera1']['timestamps'].append(int(1000 * (msg.header.stamp.secs + msg.header.stamp.nsecs * 1e-9)))

    def camera_2_image_callback(self, msg):
        self.cam_data_dict['camera2']['image'].append(self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8'))
        self.cam_data_dict['camera2']['timestamps'].append(int(1000 * (msg.header.stamp.secs + msg.header.stamp.nsecs * 1e-9)))

    def camera_2_depth_callback(self, msg):
        self.dpt_data_dict['camera2']['depth'].append(self.bridge.imgmsg_to_cv2(msg, desired_encoding='32FC1'))
        self.dpt_data_dict['camera2']['timestamps'].append(int(1000 * (msg.header.stamp.secs + msg.header.stamp.nsecs * 1e-9)))

    def camera_3_image_callback(self, msg):
        self.cam_data_dict['camera2']['image'].append(self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8'))
        self.cam_data_dict['camera2']['timestamps'].append(int(1000 * (msg.header.stamp.secs + msg.header.stamp.nsecs * 1e-9)))

    def camera_3_depth_callback(self, msg):
        self.dpt_data_dict['camera2']['depth'].append(self.bridge.imgmsg_to_cv2(msg, desired_encoding='32FC1'))
        self.dpt_data_dict['camera2']['timestamps'].append(int(1000 * (msg.header.stamp.secs + msg.header.stamp.nsecs * 1e-9)))

    def run(self):
        if self.sync_mode:
            self.sub_camera_1_image = message_filters.Subscriber('/camera_1_image', Image)
            self.sub_camera_1_depth = message_filters.Subscriber('/camera_1_depth', Image)
            self.sub_camera_2_image = message_filters.Subscriber('/camera_2_image', Image)
            self.sub_camera_2_depth = message_filters.Subscriber('/camera_2_depth', Image) 
            self.sub_camera_3_image = message_filters.Subscriber('/camera_3_image', Image)
            self.sub_camera_3_depth = message_filters.Subscriber('/camera_3_depth', Image)
            self.sub_robot_state = message_filters.Subscriber('/robot_state', PoseStamped) 
            self.sub_gripper_width = message_filters.Subscriber('/gripper_width', PointStamped)  

            self.sync = message_filters.ApproximateTimeSynchronizer(
                [self.sub_camera_1_image,
                 self.sub_camera_1_depth,
                 self.sub_camera_2_image,
                 self.sub_camera_2_depth,
                 self.sub_camera_3_image,
                 self.sub_camera_3_depth,
                 self.sub_robot_state,
                 self.sub_gripper_width
                 ],
                queue_size=30,
                slop=0.1
            )
            self.sync.registerCallback(self.synced_callback)
            rospy.loginfo("Data Collection Started")
        else:
            self.sub_camera_1_image = rospy.Subscriber('/camera_1_image', Image, self.camera_1_image_callback, queue_size=10)
            self.sub_camera_1_depth = rospy.Subscriber('/camera_1_depth', Image, self.camera_1_depth_callback, queue_size=10)
            self.sub_camera_2_image = rospy.Subscriber('/camera_2_image', Image, self.camera_2_image_callback, queue_size=10)
            self.sub_camera_2_depth = rospy.Subscriber('/camera_2_depth', Image, self.camera_2_depth_callback, queue_size=10)
            self.sub_camera_3_image = rospy.Subscriber('/camera_3_image', Image, self.camera_3_image_callback, queue_size=10)
            self.sub_camera_3_depth = rospy.Subscriber('/camera_3_depth', Image, self.camera_3_depth_callback, queue_size=10)
            rospy.loginfo("Data Collection Started")

    def signal_handler(self, signum, frame):
        rospy.loginfo("收到kill信号(%s), 正在保存数据..." % signum)
        self.save_data()
        rospy.signal_shutdown('Killed by user')

    def save_data(self):        
        save_image_path = os.path.join(self.save_path, 'image.pkl')
        save_depth_path = os.path.join(self.save_path, 'depth.pkl')
        save_state_path = os.path.join(self.save_path, 'state.pkl')

        with open(save_image_path, 'wb') as f:
            pickle.dump(self.cam_data_dict, f)
        with open(save_depth_path, 'wb') as f:
            pickle.dump(self.dpt_data_dict, f)
        with open(save_state_path, 'wb') as f:
            pickle.dump(self.state_data_dict, f)
        
        time.sleep(3)
        rospy.loginfo("数据已保存到 %s", self.save_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--sync_mode", type=bool, default=True) # 'data_collection' or 'inference'
    parser.add_argument("--root_dir", type=str, default='/home/robotics/data_save')
    parser.add_argument("--traj_number", type=int, default=255)
    args = parser.parse_args()

    save_path = os.path.join(args.root_dir, str(args.traj_number).zfill(4))
    os.makedirs(save_path, exist_ok=True)
    try:
        subscribers = Subscribers(sync_mode=args.sync_mode , save_path=save_path)
        subscribers.run()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
