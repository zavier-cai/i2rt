import argparse
import logging
import os
import time

from i2rt.robots.get_robot import get_yam_robot
from i2rt.robots.utils import GripperType

log_level = os.environ.get("LOGLEVEL", "INFO")
logging.basicConfig(level=log_level)


args = argparse.ArgumentParser()
args.add_argument("--channel", type=str, default="can0")
args = args.parse_args()


# 初使用工厂函数初始化机器人实例
robot = get_yam_robot(
    channel=args.channel,
    gripper_type=GripperType.YAM_TEACHING_HANDLE,
) # yam handle示教器
motor_chain = robot.motor_chain

# 数据采集
while True:
    obs = robot.get_observations()
    encoder_obs = motor_chain.get_same_bus_device_states()
    qpos = obs["joint_pos"]
    print(qpos)
    print(encoder_obs)
    time.sleep(0.01)
