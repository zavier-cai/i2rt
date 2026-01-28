import sys
import time
from typing import Any, cast
import numpy as np
import zmq
import click
import traceback

from i2rt.robots.get_robot import get_yam_robot
from i2rt.robots.utils import GripperType


def echo_exception():
    """获取格式化的异常堆栈信息字符串"""
    exc_type, exc_value, exc_traceback = sys.exc_info()
    tb_lines = traceback.format_exception(exc_type, exc_value, exc_traceback)
    return "".join(tb_lines)


class YamServer:
    """
    YAM 机械臂 ZMQ 服务器
    功能：通过 ZMQ 接收远程指令（如位姿控制、状态获取），并控制底层的 MotorChainRobot。
    """
    def __init__(
        self,
        zmq_ip: str,
        zmq_port: int,
        channel: str = "can0",
        gripper_type: str = "linear_4310",
        no_cmd_timeout: float = 60.0,
    ):
        self.channel = channel
        self.gripper_type_str = gripper_type
        
        # 从字符串获取夹爪类型枚举
        gripper_type_enum = GripperType.from_string_name(gripper_type)
        
        # 初始化 YAM 机器人
        self.robot = get_yam_robot(channel=channel, gripper_type=gripper_type_enum, zero_gravity_mode=False)
        print(f"YamServer is initialized with gripper_type={gripper_type} on {channel}")
        
        # 初始化 ZMQ 上下文和 REP (Reply) 套接字
        # REP 模式用于服务端，响应 REQ 客户端的请求
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REP)
        self.socket.bind(f"tcp://{zmq_ip}:{zmq_port}")
        
        # 设置 Poller，用于非阻塞轮询，实现超时检测
        self.poller = zmq.Poller()
        self.poller.register(self.socket, zmq.POLLIN)

        self.zmq_ip = zmq_ip
        self.zmq_port = zmq_port
        
        # 看门狗/超时相关变量
        self.last_cmd_time = time.monotonic()
        self.no_cmd_timeout = no_cmd_timeout  # 无指令超时时间 (秒)
        
        # 状态标记
        self.is_reset_to_home = False  # 标记是否刚执行过回零
        self.last_eef_cmd: np.ndarray | None = None  # 记录上一次的末端指令，用于平滑性检查

    def run(self):
        """启动服务器主循环"""
        print(f"YamZmqServer is running on {self.zmq_ip}:{self.zmq_port}")
        while True:
            try:
                # 1. 轮询网络消息
                # poll 的超时单位是毫秒
                socks = dict(self.poller.poll(int(self.no_cmd_timeout * 1000)))
                
                # 如果收到消息
                if self.socket in socks and socks[self.socket] == zmq.POLLIN:
                    msg: dict[str, Any] = self.socket.recv_pyobj()
                    
                    # 如果控制器之前因为超时被销毁了，这里收到新消息时尝试重新初始化
                    if self.robot is None:
                        print(f"Reestablishing robot controller")
                        gripper_type_enum = GripperType.from_string_name(self.gripper_type_str)
                        self.robot = get_yam_robot(channel=self.channel, gripper_type=gripper_type_enum, zero_gravity_mode=False)
                else:
                    # 2. 处理超时逻辑 (看门狗)
                    # 如果超过 no_cmd_timeout 秒没有收到任何消息，触发安全保护
                    if self.robot is not None:
                        print(
                            f"Timeout: No command received for {self.no_cmd_timeout} sec. YAM arm is reset to home position."
                        )
                        # 安全复位并进入阻尼模式（软化）
                        self.robot.reset_to_home()
                        self.robot.set_to_damping()
                        
                        # 清理控制器状态
                        self.last_eef_cmd = None
                        self.robot.close()
                        self.robot = None
                    continue

            except KeyboardInterrupt:
                break
            except Exception as e:
                # 捕获主循环中的未知错误，打印堆栈但不退出
                exception_str = echo_exception()
                print(f"Error: {exception_str}")
                continue

            # 3. 处理具体的指令消息
            try:
                if not isinstance(msg, dict):
                    print(f"Error: Received invalid Message {msg}, ignored")
                    self.socket.send_pyobj(
                        {
                            "cmd": "UNKNOWN",
                            "data": f"ERROR: Received invalid Message {msg}",
                        }
                    )
                    continue
                
                # --- 指令: 获取状态 ---
                if msg["cmd"] == "GET_STATE":
                    # 获取末端执行器状态
                    eef_state = self.robot.get_eef_state()
                    # 获取关节状态（已经分离了关节和夹爪数据）
                    joint_state = self.robot.get_joint_state()

                    # 打印调试信息 (可选)
                    print(f"{eef_state['pose_6d']}")

                    # 提取夹爪数据（确保是标量）
                    if "gripper_pos" in joint_state:
                        gripper_pos = joint_state["gripper_pos"][0] if isinstance(joint_state["gripper_pos"], np.ndarray) else joint_state["gripper_pos"]
                        gripper_vel = joint_state["gripper_vel"][0] if isinstance(joint_state["gripper_vel"], np.ndarray) else joint_state["gripper_vel"]
                        gripper_torque = joint_state["gripper_eff"][0] if isinstance(joint_state["gripper_eff"], np.ndarray) else joint_state["gripper_eff"]
                    else:
                        gripper_pos = 0.0
                        gripper_vel = 0.0
                        gripper_torque = 0.0

                    # 打包返回数据
                    reply_msg = {
                        "cmd": "GET_STATE",
                        "data": {
                            "timestamp": eef_state["timestamp"],
                            "ee_pose": eef_state["pose_6d"].copy(),           # 末端位姿 [x, y, z, roll, pitch, yaw]
                            "joint_pos": joint_state["joint_pos"].copy(),     # 关节位置（弧度）
                            "joint_vel": joint_state["joint_vel"].copy(),     # 关节速度（弧度/秒）
                            "joint_torque": joint_state["joint_eff"].copy(),  # 关节力矩（Nm）
                            "gripper_pos": gripper_pos,                       # 夹爪位置（归一化 0-1）
                            "gripper_vel": gripper_vel,
                            "gripper_torque": gripper_torque,
                        },
                    }
                    self.socket.send_pyobj(reply_msg)

                # --- 指令: 设置末端位姿 (核心控制) ---
                elif msg["cmd"] == "SET_EE_POSE":
                    # 前置检查：必须先回零才能开始控制
                    if self.last_eef_cmd is None:
                        error_str = "Error: Cannot set EE pose before RESET_TO_HOME. Please check the input."
                        print(error_str)
                        self.socket.send_pyobj(
                            {
                                "cmd": "SET_EE_POSE",
                                "data": error_str,
                            }
                        )
                        continue
                    
                    # print(f"Received SET_EE_POSE message, data: {msg['data']}")
                    target_ee_pose = cast(np.ndarray, msg["data"]["ee_pose"])

                    # [安全检查 1] 步长限制
                    # 防止目标点距离上一次指令点太远（防止飞车或瞬移）
                    if np.linalg.norm(target_ee_pose - self.last_eef_cmd) > 0.1:
                        error_str = f"Error: Cannot set EE pose {target_ee_pose} far away from last command: {self.last_eef_cmd}. Please check the input."
                        print(error_str)
                        self.socket.send_pyobj(
                            {
                                "cmd": "SET_EE_POSE",
                                "data": error_str,
                            }
                        )
                        continue
                    self.last_eef_cmd = target_ee_pose.copy()
                    
                    # 处理夹爪指令
                    if msg["data"]["gripper_pos"] is not None:
                        target_gripper_pos = cast(float, msg["data"]["gripper_pos"])
                    else:
                        # 如果没发夹爪指令，保持当前位置
                        target_gripper_pos = self.robot.get_eef_state()["gripper_pos"]
                    
                    # [安全检查 2] 回零后的首次移动限制
                    # 如果刚 Reset 过，第一次指令不能离 Home 点太远
                    if self.is_reset_to_home:
                        if (
                            np.linalg.norm(
                                target_ee_pose
                                - self.robot.get_home_pose()
                            )
                            > 0.1
                        ):
                            error_str = f"Error: Cannot set EE pose far away from home: {target_ee_pose} after RESET_TO_HOME. Please check the input."
                            print(error_str)
                            self.socket.send_pyobj(
                                {
                                    "cmd": "SET_EE_POSE",
                                    "data": error_str,
                                }
                            )
                            continue

                    # 执行控制
                    self.robot.set_eef_cmd(target_ee_pose, gripper_pos=target_gripper_pos)
                    
                    # 立即返回执行后的最新状态
                    eef_state = self.robot.get_eef_state()
                    joint_state = self.robot.get_joint_state()
                    
                    # 提取夹爪数据（确保是标量）
                    if "gripper_pos" in joint_state:
                        gripper_pos = joint_state["gripper_pos"][0] if isinstance(joint_state["gripper_pos"], np.ndarray) else joint_state["gripper_pos"]
                        gripper_vel = joint_state["gripper_vel"][0] if isinstance(joint_state["gripper_vel"], np.ndarray) else joint_state["gripper_vel"]
                        gripper_torque = joint_state["gripper_eff"][0] if isinstance(joint_state["gripper_eff"], np.ndarray) else joint_state["gripper_eff"]
                    else:
                        gripper_pos = 0.0
                        gripper_vel = 0.0
                        gripper_torque = 0.0
                    
                    reply_msg = {
                        "cmd": "SET_EE_POSE",
                        "data": {
                            "timestamp": eef_state["timestamp"],
                            "ee_pose": eef_state["pose_6d"].copy(),
                            "joint_pos": joint_state["joint_pos"].copy(),
                            "joint_vel": joint_state["joint_vel"].copy(),
                            "joint_torque": joint_state["joint_eff"].copy(),
                            "gripper_pos": gripper_pos,
                            "gripper_vel": gripper_vel,
                            "gripper_torque": gripper_torque,
                        },
                    }
                    self.socket.send_pyobj(reply_msg)
                    self.is_reset_to_home = False

                # --- 指令: 复位回零 ---
                elif msg["cmd"] == "RESET_TO_HOME":
                    print(f"Received RESET_TO_HOME message")
                    self.robot.reset_to_home()
                    reply_msg = {
                        "cmd": "RESET_TO_HOME",
                        "data": "OK",
                    }
                    # 更新 last_eef_cmd 为当前的 Home 位姿，为接下来的控制做准备
                    self.last_eef_cmd = self.robot.get_home_pose().copy()
                    self.socket.send_pyobj(reply_msg)
                    self.is_reset_to_home = True

                # --- 指令: 阻尼模式 (被动柔顺) ---
                elif msg["cmd"] == "SET_TO_DAMPING":
                    print(f"Received SET_TO_DAMPING message")
                    self.robot.set_to_damping()
                    reply_msg = {
                        "cmd": "SET_TO_DAMPING",
                        "data": "OK",
                    }
                    self.socket.send_pyobj(reply_msg)
                    self.is_reset_to_home = False

                # --- 指令: 获取 PID 增益 ---
                elif msg["cmd"] == "GET_GAIN":
                    print(f"Received GET_GAIN message")
                    gain = self.robot.get_gain()
                    
                    # get_gain() 已经返回分离的格式，直接使用
                    reply_msg = {
                        "cmd": "GET_GAIN",
                        "data": {
                            "kp": gain["kp"],
                            "kd": gain["kd"],
                            "gripper_kp": gain["gripper_kp"],
                            "gripper_kd": gain["gripper_kd"],
                        },
                    }
                    self.socket.send_pyobj(reply_msg)

                # --- 指令: 设置 PID 增益 ---
                elif msg["cmd"] == "SET_GAIN":
                    print(f"Received SET_GAIN message, data: {msg['data']}")
                    assert isinstance(msg["data"], dict)

                    kp = cast(np.ndarray, msg["data"]["kp"])
                    kd = cast(np.ndarray, msg["data"]["kd"])
                    gripper_kp = cast(float, msg["data"]["gripper_kp"])
                    gripper_kd = cast(float, msg["data"]["gripper_kd"])
                    
                    # set_gain() 现在接受分离的格式，会自动合并
                    self.robot.set_gain(kp, kd, gripper_kp=gripper_kp, gripper_kd=gripper_kd)
                    reply_msg = {
                        "cmd": "SET_GAIN",
                        "data": "OK",
                    }
                    self.socket.send_pyobj(reply_msg)
                else:
                    raise ValueError(f"Unknown message type: {msg['cmd']}")
            except KeyboardInterrupt:
                break
            except Exception as e:
                exception_str = echo_exception()
                # 发送错误信息给客户端，避免客户端死等
                self.socket.send_pyobj(
                    {"cmd": msg.get("cmd", "UNKNOWN"), "data": f"ERROR: {exception_str}"}
                )
                print(f"Error: {exception_str}")
                continue

    def __del__(self):
        """析构函数：清理资源"""
        if hasattr(self, 'socket'):
            self.socket.close()
        if hasattr(self, 'context'):
            self.context.term()
        if hasattr(self, 'robot') and self.robot is not None:
            self.robot.close()
        print("YamZmqServer is terminated")


@click.command()
@click.argument("channel", default="can0")  # 参数: CAN 接口名 (如 can0)
@click.option("--gripper_type", type=str, default="linear_4310", help="Gripper type: linear_4310, no_gripper, etc.")
def main(channel: str, gripper_type: str):
    server = YamServer(
        channel=channel,
        gripper_type=gripper_type,
        zmq_ip="0.0.0.0",
        zmq_port=8765,
    )
    server.run()


if __name__ == "__main__":
    main()
