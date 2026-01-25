#!/usr/bin/env python3
from evdev import InputDevice, categorize, ecodes, list_devices
import math
import pygame # 手柄映射
import os
import numpy as np
import threading

class Gamepad:
    """手柄控制类，使用 Pygame 处理手柄输入"""
    def __init__(self):
        # 设置 SDL 视频驱动为 dummy，因为我们不需要图形界面
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        # Initialize pygame and joystick
        # 初始化 pygame 和手柄模块
        pygame.init()
        pygame.joystick.init()
        # 检查是否连接了手柄
        if pygame.joystick.get_count() == 0:
            print("No joystick/gamepad connected!")
            exit()
        else:
            print(f"Detected {pygame.joystick.get_count()} joystick(s).")

        # Initialize the joystick
        # 初始化第一个手柄
        self.joy = pygame.joystick.Joystick(0)
        self.joy.init()

        print(f"Joystick Name: {self.joy.get_name()}")
        print(f"Number of Axes: {self.joy.get_numaxes()}")
        print(f"Number of Buttons: {self.joy.get_numbuttons()}")

    def get_button_reading(self):
        """获取手柄按键状态"""
        pygame.event.pump()
        # 获取特定按键的状态 (例如模式切换键、左侧功能键等)
        key_mode = self.joy.get_button(12)
        key_left_2 = self.joy.get_button(8)
        key_left_1 = self.joy.get_button(6)
        return dict(
            key_mode=key_mode,
            key_left_2=key_left_2,
            key_left_1=key_left_1,
        )

    def get_user_cmd(self):
        """获取用户输入的摇杆命令 (x, y, theta)"""
        pygame.event.pump()
        # Read inputs
        # 读取摇杆轴数据
        x = self.joy.get_axis(1)  # Left stick Y-axis (左摇杆 Y 轴)
        y = self.joy.get_axis(0)  # Left stick X-axis (左摇杆 X 轴)
        th = self.joy.get_axis(2)  # Right stick X-axis (右摇杆 X 轴)

        user_cmd = np.array([-x, y, th])
        # if < 0.05 force to zero
        # 设置死区：如果绝对值小于 0.05，则强制归零，防止漂移
        user_cmd[np.abs(user_cmd) < 0.05] = 0
        return user_cmd

    def close(self):
        """关闭 Pygame"""
        pygame.quit()



if __name__ == "__main__":
    pad = Gamepad()
    try:
        while True:
            cmd = pad.get_user_cmd()
            print(f"user_cmd = {cmd}")
    except KeyboardInterrupt:
        pad.close()
