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


# 简单的 EEFState 类，用于兼容 arx5 的接口
class EEFState:
    """简单的末端执行器状态类，用于兼容 arx5 接口"""
    def __init__(self, pose_6d: np.ndarray = None, gripper_pos: float = 0.0):
        if pose_6d is None:
            self._pose_6d = np.zeros(6, dtype=np.float64)
        else:
            self._pose_6d = np.array(pose_6d, dtype=np.float64)
        self.gripper_pos = gripper_pos
        self.timestamp = 0.0
    
    def pose_6d(self) -> np.ndarray:
        """返回 pose_6d 数组的引用，允许修改"""
        return self._pose_6d


def start_keyboard_teleop(robot):
    """
    启动键盘遥操作
    
    Args:
        robot: MotorChainRobot 实例
    """
    # 初始化遥控参数
    ori_speed = 1.0  # 姿态旋转速度 (rad/s)
    pos_speed = 0.4  # 位置移动速度 (m/s)
    gripper_speed = 0.04  # 夹爪开闭速度 (m/s)
    
    # 获取初始位姿
    eef_state = robot.get_eef_state()
    target_pose_6d = eef_state["pose_6d"].copy()
    target_gripper_pos = eef_state["gripper_pos"]
    
    cmd_dt = 0.01  # 控制循环时间步长 (s)
    preview_time = 0.1  # 每个轨迹指令比当前时间超前 0.1s，用于平滑轨迹
    window_size = 5  # 平滑窗口大小
    keyboard_queue = Queue(window_size)
    
    # 获取机器人配置信息
    robot_info = robot.get_robot_info()
    gripper_width = robot_info.get("gripper_limits", [0.0, 0.04])[1] if robot_info.get("gripper_limits") is not None else 0.04
    
    print("Teleop tracking started. Use keyboard to control the robot.")
    print("按键说明:")
    print("  方向键: 移动末端执行器位置 (↑↓←→ + PageUp/PageDown)")
    print("  q/a: 横滚角 (Roll) +/-")
    print("  w/s: 俯仰角 (Pitch) +/-")
    print("  e/d: 偏航角 (Yaw) +/-")
    print("  r/f: 打开/关闭夹爪")
    print("  Space: 复位到初始位置")
    print("  Ctrl+C: 退出")

    # Key mapping configuration
    # 按键映射配置：定义按键与功能的对应关系
    key_pressed = {
        keyboard.Key.up: False,  # +x: Move forward / 向前移动
        keyboard.Key.down: False,  # -x: Move backward / 向后移动
        keyboard.Key.left: False,  # +y: Move left / 向左移动
        keyboard.Key.right: False,  # -y: Move right / 向右移动
        keyboard.Key.page_up: False,  # +z: Move up / 向上移动
        keyboard.Key.page_down: False,  # -z: Move down / 向下移动
        keyboard.KeyCode.from_char("q"): False,  # +roll: Roll rotation positive / 横滚角正向
        keyboard.KeyCode.from_char("a"): False,  # -roll: Roll rotation negative / 横滚角负向
        keyboard.KeyCode.from_char("w"): False,  # +pitch: Pitch rotation positive / 俯仰角正向
        keyboard.KeyCode.from_char("s"): False,  # -pitch: Pitch rotation negative / 俯仰角负向
        keyboard.KeyCode.from_char("e"): False,  # +yaw: Yaw rotation positive / 偏航角正向
        keyboard.KeyCode.from_char("d"): False,  # -yaw: Yaw rotation negative / 偏航角负向
        keyboard.KeyCode.from_char("r"): False,  # open gripper (打开夹爪)
        keyboard.KeyCode.from_char("f"): False,  # close gripper (关闭夹爪)
        keyboard.Key.space: False,  # reset to home (复位到初始位置)
    }

    def on_press(key):
        """Callback when a key is pressed. 按键按下时的回调函数"""
        if key in key_pressed:
            key_pressed[key] = True

    def on_release(key):
        """Callback when a key is released. 按键释放时的回调函数"""
        if key in key_pressed:
            key_pressed[key] = False

    # Start the keyboard listener in a non-blocking way
    # 以非阻塞方式启动键盘监听器
    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()

    def get_filtered_keyboard_output(key_pressed: dict):
        """
        Convert keyboard state to 6-DOF velocity command.
        将键盘状态转换为 6-DOF 速度指令
        Also applies a moving average filter to smooth the output.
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

        # Maintain a queue of recent states for smoothing
        # 维护最近状态的队列以便进行平滑处理
        if (
            keyboard_queue.maxsize > 0
            and keyboard_queue._qsize() == keyboard_queue.maxsize
        ):
            keyboard_queue._get()

        keyboard_queue.put(state)

        # Return the average of the queue
        # 返回队列的平均值
        return np.mean(np.array(list(keyboard_queue.queue)), axis=0)

    directions = np.zeros(6, dtype=np.float64)
    start_time = time.monotonic()
    loop_cnt = 0
    while True:
        eef_state = robot.get_eef_state()
        print(
            f"Time elapsed: {time.monotonic() - start_time:.03f}s, "
            f"x: {eef_state['pose_6d'][0]:.03f}, "
            f"y: {eef_state['pose_6d'][1]:.03f}, "
            f"z: {eef_state['pose_6d'][2]:.03f}",
            end="\r",
        )
        # keyboard state is in the format of (x y z roll pitch yaw)
        # 键盘状态格式为 (x y z roll pitch yaw)
        # Calculates the target position based on velocity * dt
        # 基于速度 * dt 计算目标位置
        prev_directions = directions
        directions = np.zeros(7, dtype=np.float64)
        state = get_filtered_keyboard_output(key_pressed)
        key_open = key_pressed[keyboard.KeyCode.from_char("r")]
        key_close = key_pressed[keyboard.KeyCode.from_char("f")]
        key_space = key_pressed[keyboard.Key.space]

        if key_space:
            robot.reset_to_home()  # 复位到初始位置
            eef_state = robot.get_eef_state()
            target_pose_6d = eef_state["pose_6d"].copy()
            target_gripper_pos = eef_state["gripper_pos"]
            loop_cnt = 0
            start_time = time.monotonic()
            continue
        elif key_open and not key_close:
            gripper_cmd = 1
        elif key_close and not key_open:
            gripper_cmd = -1
        else:
            gripper_cmd = 0

        # Update target pose and gripper position
        # 更新目标位姿和夹爪位置
        target_pose_6d[:3] += state[:3] * pos_speed * cmd_dt  # 更新目标位置
        target_pose_6d[3:] += state[3:] * ori_speed * cmd_dt  # 更新目标姿态
        target_gripper_pos += gripper_cmd * gripper_speed * cmd_dt  # 更新夹爪位置

        # Clamp gripper position within valid range
        # 将夹爪位置限制在有效范围内
        if target_gripper_pos >= gripper_width:
            target_gripper_pos = gripper_width
        elif target_gripper_pos <= 0:
            target_gripper_pos = 0
        
        loop_cnt += 1
        while time.monotonic() < start_time + loop_cnt * cmd_dt:
            pass

        # 发送末端执行器指令
        robot.set_eef_cmd(
            pose_6d=target_pose_6d,
            gripper_pos=target_gripper_pos,
        )


@click.command()
@click.argument("channel", default="can0")  # CAN 总线名称（can0, can1 等）
@click.option("--gripper_type", type=str, default="linear_4310", help="Gripper type: linear_4310, no_gripper, etc.")
def main(channel: str, gripper_type: str):
    """
    键盘遥操作主函数
    
    Args:
        channel: CAN 总线通道名称
        gripper_type: 夹爪类型
    """
    # 从字符串获取夹爪类型枚举
    gripper_type_enum = GripperType.from_string_name(gripper_type)
    
    # 初始化机器人
    robot = get_yam_robot(channel=channel, gripper_type=gripper_type_enum, zero_gravity_mode=False)
    
    # 复位到初始位置
    robot.reset_to_home()
    time.sleep(2.5)  # 等待复位完成
    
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
