from i2rt.robots.get_robot import get_yam_robot
import numpy as np
from i2rt.robots.motor_chain_robot import MotorChainRobot
import time

# 实例化
robot = get_yam_robot(channel="can0", zero_gravity_mode=True)

joint_pos = robot.get_joint_pos()
target_pos = np.array([0, 0, 0, 0, 0, 0, 0.5])

robot.move_joints(target_pos)
time.sleep(2)

current_observations = robot.get_observations()
print(f"Current observations: {current_observations}")

robot.close()

