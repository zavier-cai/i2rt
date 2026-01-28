import time
from pynput import keyboard
from queue import Queue
import os
import sys

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT_DIR)
os.chdir(ROOT_DIR)

from i2rt.robots.get_robot import get_yam_robot
from i2rt.robots.utils import GripperType
import click


def start_keyboard_teleop(robot):
    # 初始化遥控参数
    ori_speed = 0.2  # 姿态旋转速度 (rad/s)
    pos_speed = 0.05  # 位置移动速度 (m/s)
    gripper_speed = 0.4  # 夹爪开闭速度 (归一化单位/s)
    
    # 获取初始位姿
    eef_state = robot.get_eef_state()
    target_pose_6d = eef_state["pose_6d"].copy()
    
    cmd_dt = 0.01  # 控制循环时间步长 (s)
    preview_time = 0.1  # 每个轨迹指令比当前时间超前 0.1s，用于平滑轨迹
    window_size = 5  # 平滑窗口大小
    keyboard_queue = Queue(window_size)
    
    # 获取机器人配置信息
    robot_info = robot.get_robot_info()
    gripper_limits = robot_info.get("gripper_limits", None)
    gripper_index = robot_info.get("gripper_index", None)
    
    if gripper_index is not None:
        print(f"Gripper index: {gripper_index}")
        if gripper_limits is not None:
            print(f"Gripper limits: {gripper_limits} (format: [min, max] in radians)")
        else:
            print("Warning: gripper_limits is None!")
    
    # 获取当前关节位置作为初始目标位置
    target_joint_pos = robot.get_joint_pos().copy()
    
    # 初始化夹爪位置（归一化值，0-1之间）
    if gripper_index is not None:
        # get_joint_pos() 返回的是归一化值（0-1），直接使用
        target_gripper_pos = float(target_joint_pos[gripper_index])
        # 确保在有效范围内
        target_gripper_pos = np.clip(target_gripper_pos, 0.0, 1.0)
        target_joint_pos[gripper_index] = target_gripper_pos
        print(f"Initial gripper position (normalized): {target_gripper_pos:.3f}")
    else:
        target_gripper_pos = 0.0
    
    print("Teleop tracking started. Use keyboard to control the robot.")
    print("Key instructions:")
    print("  Arrow keys: Move end-effector position ")
    print("  q/a: Roll +/-")
    print("  w/s: Pitch +/-")
    print("  e/d: Yaw +/-")
    print("  r/f: Open/Close gripper")
    print("  Space: Reset to home")
    print("  Ctrl+C: Exit")

    # 按键映射配置：定义按键与功能的对应关系
    key_pressed = {
        keyboard.Key.up: False,  # +x: Move forward
        keyboard.Key.down: False,  # -x: Move backward
        keyboard.Key.left: False,  # +y: Move left
        keyboard.Key.right: False,  # -y: Move right
        keyboard.Key.page_up: False,  # +z: Move up
        keyboard.Key.page_down: False,  # -z: Move down
        keyboard.KeyCode.from_char("q"): False,  # +roll: Roll rotation positive
        keyboard.KeyCode.from_char("a"): False,  # -roll: Roll rotation negative
        keyboard.KeyCode.from_char("w"): False,  # +pitch: Pitch rotation positive
        keyboard.KeyCode.from_char("s"): False,  # -pitch: Pitch rotation negative
        keyboard.KeyCode.from_char("e"): False,  # +yaw: Yaw rotation positive
        keyboard.KeyCode.from_char("d"): False,  # -yaw: Yaw rotation negative
        keyboard.KeyCode.from_char("r"): False,  # Open gripper 
        keyboard.KeyCode.from_char("f"): False,  # Close gripper 
        keyboard.Key.space: False,  # Reset to home 
    }

    def on_press(key):
        """Callback when a key is pressed. 按键按下时的回调函数"""
        if key in key_pressed:
            key_pressed[key] = True

    def on_release(key):
        """Callback when a key is released. 按键释放时的回调函数"""
        if key in key_pressed:
            key_pressed[key] = False

    # 以非阻塞方式启动键盘监听器
    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()

    def get_filtered_keyboard_output(key_pressed: dict):
        """
        将键盘状态转换为 6-DOF 速度指令
        同时应用滑动平均滤波器以平滑输出
        """
        state = np.zeros(6, dtype=np.float64)
        if key_pressed[keyboard.Key.up]:
            state[0] = 1
        if key_pressed[keyboard.Key.down]:
            state[0] = -1
        if key_pressed[keyboard.Key.left]:
            state[1] = 1
        if key_pressed[keyboard.Key.right]:
            state[1] = -1
        if key_pressed[keyboard.Key.page_up]:
            state[2] = 1
        if key_pressed[keyboard.Key.page_down]:
            state[2] = -1
        if key_pressed[keyboard.KeyCode.from_char("q")]:
            state[3] = 1
        if key_pressed[keyboard.KeyCode.from_char("a")]:
            state[3] = -1
        if key_pressed[keyboard.KeyCode.from_char("w")]:
            state[4] = 1
        if key_pressed[keyboard.KeyCode.from_char("s")]:
            state[4] = -1
        if key_pressed[keyboard.KeyCode.from_char("e")]:
            state[5] = 1
        if key_pressed[keyboard.KeyCode.from_char("d")]:
            state[5] = -1

        # 维护最近状态的队列以便进行平滑处理
        if (
            keyboard_queue.maxsize > 0
            and keyboard_queue._qsize() == keyboard_queue.maxsize
        ):
            keyboard_queue._get()

        keyboard_queue.put(state)

        # 返回队列的平均值
        return np.mean(np.array(list(keyboard_queue.queue)), axis=0)

    directions = np.zeros(6, dtype=np.float64)
    start_time = time.monotonic()
    loop_cnt = 0
    while True:
        eef_state = robot.get_eef_state()
        pose = eef_state['pose_6d']
        # 集成夹爪状态到显示中，使用固定宽度格式化并清除到行尾
        if gripper_index is not None and gripper_limits is not None:
            # 计算物理位置用于显示
            reversed_normalized = 1.0 - target_gripper_pos
            gripper_pos_physical = reversed_normalized * (gripper_limits[1] - gripper_limits[0]) + gripper_limits[0]
            # 使用固定宽度格式化，确保每次打印长度一致
            status_line = (
                f"Time: {time.monotonic() - start_time:6.2f}s | "
                f"x: {pose[0]:6.3f}, y: {pose[1]:6.3f}, z: {pose[2]:6.3f} | "
                f"roll: {pose[3]:6.3f}, pitch: {pose[4]:6.3f}, yaw: {pose[5]:6.3f} | "
                f"gripper: {target_gripper_pos:.3f} ({gripper_pos_physical:6.3f} rad)"
            )
            # 使用 ANSI 转义码清除到行尾，然后打印
            print(f"\r{status_line}\033[K", end="", flush=True)
        else:
            status_line = (
                f"Time: {time.monotonic() - start_time:6.2f}s | "
                f"x: {pose[0]:6.3f}, y: {pose[1]:6.3f}, z: {pose[2]:6.3f} | "
                f"roll: {pose[3]:6.3f}, pitch: {pose[4]:6.3f}, yaw: {pose[5]:6.3f}"
            )
            print(f"\r{status_line}\033[K", end="", flush=True)
       
        # keyboard state is in the format of (x y z roll pitch yaw)
        # Calculates the target position based on velocity * dt
        prev_directions = directions
        directions = np.zeros(7, dtype=np.float64)
        state = get_filtered_keyboard_output(key_pressed)
        key_close = key_pressed[keyboard.KeyCode.from_char("r")]  # r键：关闭夹爪
        key_open = key_pressed[keyboard.KeyCode.from_char("f")]  # f键：打开夹爪
        key_space = key_pressed[keyboard.Key.space]

        if key_space:
            robot.reset_to_home()  # 复位到初始位置
            eef_state = robot.get_eef_state()
            target_pose_6d = eef_state["pose_6d"].copy()
            # 复位关节位置和夹爪位置
            target_joint_pos = robot.get_joint_pos().copy()
            if gripper_index is not None:
                target_gripper_pos = float(target_joint_pos[gripper_index])
                target_gripper_pos = np.clip(target_gripper_pos, 0.0, 1.0)
                target_joint_pos[gripper_index] = target_gripper_pos
            loop_cnt = 0
            start_time = time.monotonic()
            continue

        # Update target pose
        target_pose_6d[:3] += state[:3] * pos_speed * cmd_dt
        target_pose_6d[3:] += state[3:] * ori_speed * cmd_dt
        
        if gripper_index is not None:
            if key_close and not key_open:
                gripper_cmd = 1
            elif key_open and not key_close:
                gripper_cmd = -1
            else:
                gripper_cmd = 0  # 停止
            
            # 更新夹爪目标位置（归一化值，0-1之间）
            target_gripper_pos += gripper_cmd * gripper_speed * cmd_dt
            # 限制在有效范围内
            if target_gripper_pos >= 1.0:
                target_gripper_pos = 1.0
            elif target_gripper_pos <= 0.0:
                target_gripper_pos = 0.0
        
        loop_cnt += 1
        while time.monotonic() < start_time + loop_cnt * cmd_dt:
            pass

        # 发送末端执行器位姿指令和夹爪位置指令，将夹爪command位置转换为关节位置并传递给 set_eef_cmd
        # 注意：normalized=0 是闭合，normalized=1 是打开
        # 反转映射：normalized=1 对应打开位置，normalized=0 对应闭合位置
        if gripper_index is not None and gripper_limits is not None:
            reversed_normalized = 1.0 - target_gripper_pos
            gripper_pos_physical = reversed_normalized * (gripper_limits[1] - gripper_limits[0]) + gripper_limits[0]
            robot.set_eef_cmd(pose_6d=target_pose_6d, gripper_pos=gripper_pos_physical)
        else:
            robot.set_eef_cmd(pose_6d=target_pose_6d)


@click.command()
@click.argument("channel", default="can0")
@click.option("--gripper_type", type=str, default="linear_4310", help="Gripper type: linear_4310, no_gripper, etc.")
def main(channel: str, gripper_type: str):
    gripper_type_enum = GripperType.from_string_name(gripper_type)
    
    robot = get_yam_robot(channel=channel, gripper_type=gripper_type_enum, zero_gravity_mode=True)
    
    # 复位到初始位置
    robot.reset_to_home()
    time.sleep(2.5)
    
    np.set_printoptions(precision=4, suppress=True)
    try:
        start_keyboard_teleop(robot)
    except KeyboardInterrupt:
        print(f"\nTeleop recording is terminated. Resetting to home.")  # 遥控记录终止。复位到初始位置
        robot.reset_to_home()
        time.sleep(2.5)
        robot.set_to_damping()
        robot.close()


if __name__ == "__main__":
    main()