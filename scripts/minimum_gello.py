import time
from dataclasses import dataclass
from typing import Dict, Literal

import numpy as np
import portal
import tyro

from i2rt.robots.get_robot import get_yam_robot
from i2rt.robots.motor_chain_robot import MotorChainRobot
from i2rt.robots.robot import Robot

# 默认机器人通信端口
DEFAULT_ROBOT_PORT = 11333


# 主臂的简单服务器实现
class ServerRobot:
    """A simple server for a leader robot."""

    def __init__(self, robot: Robot, port: str):
        self._robot = robot
        self._server = portal.Server(port)
        print(f"Robot Sever Binding to {port}, Robot: {robot}")

        # 将机器人的方法绑定到服务器接口
        self._server.bind("num_dofs", self._robot.num_dofs)
        self._server.bind("get_joint_pos", self._robot.get_joint_pos)
        self._server.bind("command_joint_pos", self._robot.command_joint_pos)
        self._server.bind("command_joint_state", self._robot.command_joint_state)
        self._server.bind("get_observations", self._robot.get_observations)

    def serve(self) -> None:
        """Serve the leader robot. (启动主臂服务器)"""
        self._server.start()


# 主臂的简单客户端实现
class ClientRobot(Robot):
    """A simple client for a leader robot."""

    def __init__(self, port: int = DEFAULT_ROBOT_PORT, host: str = "127.0.0.1"):
        self._client = portal.Client(f"{host}:{port}")

    def num_dofs(self) -> int:
        """Get the number of joints in the robot. (获取机器人关节数量)

        Returns:
            int: The number of joints in the robot.
        """
        return self._client.num_dofs().result()

    def get_joint_pos(self) -> np.ndarray:
        """Get the current state of the leader robot. (获取主臂的当前关节位置)

        Returns:
            T: The current state of the leader robot.
        """
        return self._client.get_joint_pos().result()

    def command_joint_pos(self, joint_pos: np.ndarray) -> None:
        """Command the leader robot to the given state. (指挥主臂到指定位置)

        Args:
            joint_pos (T): The state to command the leader robot to.
        """
        self._client.command_joint_pos(joint_pos)

    def command_joint_state(self, joint_state: Dict[str, np.ndarray]) -> None:
        """Command the leader robot to the given state. (指挥主臂到指定状态)

        Args:
            joint_state (Dict[str, np.ndarray]): The state to command the leader robot to.
        """
        self._client.command_joint_state(joint_state)

    def get_observations(self) -> Dict[str, np.ndarray]:
        """Get the current observations of the leader robot. (获取主臂的当前观测值)

        Returns:
            Dict[str, np.ndarray]: The current observations of the leader robot.
        """
        return self._client.get_observations().result()


# YAM主臂包装类
class YAMLeaderRobot:
    """YAM leader robot wrapper."""
    def __init__(self, robot: MotorChainRobot):
        self._robot = robot
        self._motor_chain = robot.motor_chain

    def get_info(self) -> np.ndarray:
        """Get robot joint positions and button state. (获取机器人关节位置和按钮状态)"""
        qpos = self._robot.get_observations()["joint_pos"]
        # 从电机链中获取同一总线上的设备状态
        encoder_obs = self._motor_chain.get_same_bus_device_states()
        time.sleep(0.01)
        # 将编码器位置转换为夹爪指令
        gripper_cmd = 1 - encoder_obs[0].position
        qpos_with_gripper = np.concatenate([qpos, [gripper_cmd]])
        return qpos_with_gripper, encoder_obs[0].io_inputs

    def command_joint_pos(self, joint_pos: np.ndarray) -> None:
        """Command robot joints. (指挥机器人关节)"""
        assert joint_pos.shape[0] == 6
        self._robot.command_joint_pos(joint_pos)

    def update_kp_kd(self, kp: np.ndarray, kd: np.ndarray) -> None:
        """Update PD gains. (更新 kp、kd)"""
        self._robot.update_kp_kd(kp, kd)


# 运行时覆盖参数
@dataclass
class Args:
    """命令行参数"""
    # 夹爪类型
    gripper: Literal["crank_4310", "linear_3507", "linear_4310", "yam_teaching_handle", "no_gripper"] = "yam_teaching_handle"
    # 运行模式：跟随者、主臂(leader)、本地可视化、远程可视化
    mode: Literal["follower", "leader", "visualizer_local", "visualizer_remote"] = "follower"
    # 服务器地址
    server_host: str = "localhost"
    # 服务器端口
    server_port: int = DEFAULT_ROBOT_PORT
    # CAN 通道
    can_channel: str = "can0"
    # 双向 Kp 增益 (双边控制)
    bilateral_kp: float = 0.0 # 0.1~0.2需要调节，运行时覆盖参数


def main(args: Args) -> None:
    from i2rt.robots.utils import GripperType

    gripper_type = GripperType.from_string_name(args.gripper)

    # 只有在非远程模式下才初始化本地机器人对象
    if "remote" not in args.mode:
        robot = get_yam_robot(channel=args.can_channel, gripper_type=gripper_type)

    if args.mode == "follower":
        # 跟随者模式：启动服务器，接收指令并控制机器人
        server_robot = ServerRobot(robot, args.server_port)
        server_robot.serve()
    elif args.mode == "leader":
        # 主臂模式：读取手柄状态，发送给跟随者
        robot = YAMLeaderRobot(robot)
        robot_current_kp = robot._robot._kp
        client_robot = ClientRobot(args.server_port, host=args.server_host)

        # sync the robot state (同步机器人状态)
        current_joint_pos, current_button = robot.get_info()
        current_follower_joint_pos = client_robot.get_joint_pos()
        print(f"Current leader joint pos: {current_joint_pos}")
        print(f"Current follower joint pos: {current_follower_joint_pos}")

        def slow_move(joint_pos: np.ndarray, duration: float = 1.0) -> None:
            """Smoothly move the follower to the leader's current position. (平滑地将从臂移动到主臂当前位置)"""
            for i in range(100):
                current_joint_pos = joint_pos
                # 插值计算中间位置
                follower_command_joint_pos = current_joint_pos * i / 100 + current_follower_joint_pos * (1 - i / 100)
                client_robot.command_joint_pos(follower_command_joint_pos)
                time.sleep(0.03)

        synchronized = False
        while True:
            current_joint_pos, current_button = robot.get_info()
            # 检查按钮是否按下 (用于切换同步状态)
            if current_button[0] > 0.5:
                if not synchronized:
                    # 进入同步模式：启用双向力反馈
                    robot.update_kp_kd(kp=robot_current_kp * args.bilateral_kp, kd=np.ones(6) * 0.0)
                    robot.command_joint_pos(current_joint_pos[:6])
                    slow_move(current_joint_pos)
                else:
                    # 退出同步模式：清除双向控制量
                    print("clear bilateral pd")
                    robot.update_kp_kd(kp=np.ones(6) * 0.0, kd=np.ones(6) * 0.0)
                    robot.command_joint_pos(current_follower_joint_pos[:6])
                synchronized = not synchronized
                # 等待按钮释放，防止多次触发
                while current_button[0] > 0.5:
                    time.sleep(0.03)
                    current_joint_pos, current_button = robot.get_info()

            current_follower_joint_pos = client_robot.get_joint_pos()

            if synchronized:
                # 处于同步状态时，发送指令给跟随者
                client_robot.command_joint_pos(current_joint_pos)
                # 同时设置主臂手柄的双向力，使其与跟随者位置成比例 (比例系数为 bilateral kp)
                # this will set the bilateral force in joint space proportional to the bilateral kp
                robot.command_joint_pos(current_follower_joint_pos[:6])

            time.sleep(0.01)
    elif "visualizer" in args.mode:
        # 可视化模式：使用 MuJoCo 显示机器人运动
        import mujoco
        import mujoco.viewer
        if args.mode == "visualizer_remote":
            # 远程可视化：从服务器获取位姿
            robot = ClientRobot(args.server_port, host=args.server_host)
        
        # 加载 MuJoCo 模型
        xml_path = gripper_type.get_xml_path()
        model = mujoco.MjModel.from_xml_path(xml_path)
        data = mujoco.MjData(model)

        dt: float = 0.01
        with mujoco.viewer.launch_passive(
            model=model,
            data=data,
            show_left_ui=False,
            show_right_ui=False,
        ) as viewer:
            mujoco.mjv_defaultFreeCamera(model, viewer.cam)
            viewer.opt.frame = mujoco.mjtFrame.mjFRAME_SITE

            while viewer.is_running():
                step_start = time.time()
                # 更新模型中的关节位置
                joint_pos = robot.get_joint_pos()
                data.qpos[:] = joint_pos[: model.nq]

                # sync the model state (同步模型状态)
                mujoco.mj_kinematics(model, data)
                viewer.sync()
                
                # 控制循环频率
                time_until_next_step = dt - (time.time() - step_start)
                if time_until_next_step > 0:
                    time.sleep(time_until_next_step)
    else:
        raise ValueError(f"Invalid mode: {args.mode}")


if __name__ == "__main__":
    # 解析命令行参数并运行主函数
    main(tyro.cli(Args))
