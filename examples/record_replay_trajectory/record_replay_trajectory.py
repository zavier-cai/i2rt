import argparse
import time
import numpy as np
import curses  # 用于终端UI显示和键盘输入
import os
from i2rt.robots.get_robot import get_yam_robot
from i2rt.robots.motor_chain_robot import GripperType


"""
机器人轨迹record与replay示例

功能：
1. record机器人运动轨迹（手动拖动机器人，程序自动记录关节位置）
2. replay录制的轨迹（机器人自动重复录制的动作）
3. save/load轨迹到文件

python record_replay_trajectory.py --channel can0 --gripper linear_4310

--channel can0          # CAN bus channel
--gripper linear_4310   # Yam gripper type so the gravity compensation can load the correct model
--output file.npy       # Output filename
--load file.npy         # Load trajectory at startup
"""

def safe_addstr(stdscr, y, x, text):
    """
    安全写入函数，检查终端边界，避免 curses 错误
    
    Args:
        stdscr: curses 标准屏幕对象
        y: 行号
        x: 列号
        text: 要写入的文本
    """
    try:
        height, width = stdscr.getmaxyx()
        if 0 <= y < height and 0 <= x < width:
            # 截断文本以适应终端宽度
            text = str(text)
            if len(text) > width - x:
                text = text[:width - x - 1]
            stdscr.addstr(y, x, text)
    except (curses.error, ValueError):
        # 忽略边界错误
        pass

def main(stdscr):
    """
    主函数，使用 curses 创建交互式终端界面
    
    Args:
        stdscr: curses 标准屏幕对象
    """
    # 解析命令行参数
    parser = argparse.ArgumentParser()
    parser.add_argument("--channel", type=str, default="can0")  # CAN总线通道
    parser.add_argument("--gripper", type=str, default="linear_4310")  # 夹爪类型
    parser.add_argument("--output", type=str, default="./replay_trajectory.npy")  # 默认保存路径
    parser.add_argument("--load", type=str, help="Load trajectory from file")  # 启动时加载的轨迹文件
    args, _ = parser.parse_known_args()

    # 初始化机器人
    gripper_type = GripperType.from_string_name(args.gripper)
    robot = get_yam_robot(channel=args.channel, gripper_type=gripper_type)


    # Curses 终端UI设置
    curses.curs_set(0)  # 隐藏光标
    stdscr.nodelay(True)  # 非阻塞模式，getch()不会等待用户输入
    stdscr.timeout(0)  # 设置超时为0，立即返回

    # 轨迹数据存储
    trajectory = []  # 存储关节位置序列
    timestamps = []  # 存储时间戳序列
    
    # 状态标志
    recording = False  # 是否正在录制
    replaying = False  # 是否正在回放
    replay_idx = 0  # 回放索引
    
    # 采样频率设置
    target_freq = 60.0  # 目标频率 60 Hz
    dt = 1.0 / target_freq  # 采样时间间隔

    # 如果指定了启动时加载的文件，则加载轨迹
    if args.load and os.path.exists(args.load):
        try:
            data = np.load(args.load, allow_pickle=True).item()
            trajectory = data['trajectory'].tolist()
            timestamps = data['timestamps'].tolist()
            if 'frequency' in data:
                target_freq = data['frequency']
                dt = 1.0 / target_freq
        except Exception as e:
            print(f"Error loading trajectory: {e}")
            trajectory = []
            timestamps = []

    # 终端UI显示的操作说明
    instructions = [
        "Controls:",
        "  r : Start/stop recording",  # 开始/停止录制
        "  p : Start replay",  # 开始回放
        "  s : Save trajectory",  # 保存轨迹
        "  l : Load trajectory from file",  # 从文件加载轨迹
        "  q : Quit",  # 退出
        "",
        "Status:"
    ]

    # 记录上次录制和回放的时间（用于控制采样频率）
    last_record_time = time.monotonic()
    last_replay_time = time.monotonic()

    # 主循环
    while True:
        current_time = time.monotonic()
        key = stdscr.getch()  # 非阻塞获取键盘输入

        # 处理键盘输入
        if key != -1:  # 如果有按键
            if key == ord('q'):  # 按 'q' 退出
                # 退出前回到零位
                safe_addstr(stdscr, len(instructions)+2, 0, "Returning to zero position...    ")
                stdscr.refresh()
                robot.move_joints(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02]))
                robot.close()   
                break
            elif key == ord('r'):  # 按 'r' 开始/停止录制
                recording = not recording  # 切换录制状态
                replaying = False  # 停止回放
                if recording:
                    # 开始新的录制，清空之前的轨迹
                    trajectory = []
                    timestamps = []
                    last_record_time = current_time
                safe_addstr(stdscr, len(instructions)+2, 0, f"Recording: {recording}         ")
            elif key == ord('p'):  # 按 'p' 开始回放
                if len(trajectory) > 0:  # 只有有轨迹数据时才能回放
                    replaying = True
                    recording = False  # 停止录制
                    replay_idx = 0  # 从头开始回放
                    last_replay_time = current_time
                else:
                    safe_addstr(stdscr, len(instructions)+2, 0, "No trajectory to replay.      ")
            elif key == ord('s'):  # 按 's' 保存轨迹
                if len(trajectory) > 0:
                    # 保存轨迹数据和时间戳到文件
                    data = {
                        'trajectory': np.array(trajectory),  # 关节位置序列
                        'timestamps': np.array(timestamps),  # 时间戳序列
                        'frequency': target_freq  # 采样频率
                    }
                    np.save(args.output, data)
                    safe_addstr(stdscr, len(instructions)+2, 0, f"Saved to {args.output}        ")
                else:
                    safe_addstr(stdscr, len(instructions)+2, 0, "No trajectory to save.        ")
            elif key == ord('l'):  # 按 'l' 加载轨迹文件
                # 从文件加载轨迹
                safe_addstr(stdscr, len(instructions)+2, 0, "Enter filename to load: ")
                stdscr.refresh()

                # 简单的文件名输入实现
                filename = ""
                while True:
                    key = stdscr.getch()
                    if key == ord('\n'):  # 按回车键确认
                        break
                    elif key == ord('\x1b'):  # 按ESC键取消
                        filename = ""
                        break
                    elif key == ord('\x7f'):  # 按退格键删除字符
                        if filename:
                            filename = filename[:-1]
                    elif 32 <= key <= 126:  # 可打印字符（ASCII 32-126）
                        filename += chr(key)

                    safe_addstr(stdscr, len(instructions)+2, 0, f"Enter filename to load: {filename}")
                    stdscr.refresh()

                # 尝试加载文件
                if filename and os.path.exists(filename):
                    try:
                        data = np.load(filename, allow_pickle=True).item()
                        trajectory = data['trajectory'].tolist()
                        timestamps = data['timestamps'].tolist()
                        if 'frequency' in data:
                            target_freq = data['frequency']
                            dt = 1.0 / target_freq
                        safe_addstr(stdscr, len(instructions)+2, 0, f"Loaded {filename} successfully    ")
                    except Exception as e:
                        safe_addstr(stdscr, len(instructions)+2, 0, f"Error loading {filename}      ")
                elif filename:
                    safe_addstr(stdscr, len(instructions)+2, 0, f"File {filename} not found      ")

        # 更新UI显示
        stdscr.erase()  # 清空屏幕
        # 显示操作说明
        for i, line in enumerate(instructions):
            safe_addstr(stdscr, i, 0, line)
        # 显示当前状态
        safe_addstr(stdscr, len(instructions), 0, f"Recording: {recording}  Replaying: {replaying}")
        safe_addstr(stdscr, len(instructions)+1, 0, f"Trajectory length: {len(trajectory)} samples")
        safe_addstr(stdscr, len(instructions)+3, 0, "Press 'q' to quit.")

        # 录制轨迹（以目标频率采样）
        if recording and (current_time - last_record_time) >= dt:
            qpos = robot.get_joint_pos()  # 获取当前关节位置
            trajectory.append(np.copy(qpos))  # 添加到轨迹列表
            timestamps.append(current_time)  # 记录时间戳
            last_record_time = current_time

        # 回放轨迹（以目标频率回放）
        if replaying and len(trajectory) > 0:
            if replay_idx == 0:
                # 回放开始前，先平滑移动到第一个路径点（避免突然跳跃）
                robot.move_joints(np.array(trajectory[replay_idx]), time_interval_s=1.5)
            if replay_idx < len(trajectory) and (current_time - last_replay_time) >= dt:
                # 发送关节位置指令
                robot.command_joint_pos(trajectory[replay_idx])
                replay_idx += 1
                last_replay_time = current_time
                safe_addstr(stdscr, len(instructions)+4, 0, f"Replaying: {replay_idx}/{len(trajectory)}")
            elif replay_idx >= len(trajectory):
                # 回放完成
                replaying = False
                safe_addstr(stdscr, len(instructions)+4, 0, "Replay finished.              ")

        stdscr.refresh()  # 刷新屏幕显示
        time.sleep(0.02)  # 主循环休眠20ms，保证UI刷新流畅

if __name__ == "__main__":
    curses.wrapper(main)  # 使用curses包装器运行主函数（自动初始化和清理终端）
