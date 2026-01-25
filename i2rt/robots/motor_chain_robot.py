import copy
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

import numpy as np
from scipy.spatial.transform import Rotation

from i2rt.motor_drivers.dm_driver import (
    MotorChain,
    MotorInfo,
)
from i2rt.robots.robot import Robot
from i2rt.robots.kinematics import Kinematics
from i2rt.robots.utils import GripperForceLimiter, GripperType, JointMapper
from i2rt.utils.mujoco_utils import MuJoCoKDL

# 定义关节状态的数据类
@dataclass
class JointStates:
    names: List[str]          # 关节名称列表
    pos: np.ndarray           # 关节位置 (position)
    vel: np.ndarray           # 关节速度 (velocity)
    eff: np.ndarray           # 关节力矩/扭矩 (effort/torque)
    temp_mos: np.ndarray      # MOS管温度 (float): 电机驱动板MOS管的温度
    temp_rotor: np.ndarray    # 转子线圈温度 (float): 电机线圈的温度

    def asdict(self) -> Dict[str, Any]:
        """将状态转换为字典格式"""
        return {
            "names": self.names,
            "pos": self.pos.flatten().tolist(),
            "vel": self.vel.flatten().tolist(),
            "eff": self.eff.flatten().tolist(),
        }

# 定义关节指令的数据类
@dataclass
class JointCommands:
    torques: np.ndarray       # 前馈力矩指令

    pos: np.ndarray           # 目标位置
    vel: np.ndarray           # 目标速度
    kp: np.ndarray            # kp
    kd: np.ndarray            # kd

    indices: Optional[List[int]] = None # 指定控制的关节索引，默认为 None (控制所有)

    @classmethod
    def init_all_zero(cls, n_joints: int) -> "JointCommands":
        """初始化一个全零的指令对象"""
        return cls(
            torques=np.zeros(n_joints),
            pos=np.zeros(n_joints),
            vel=np.zeros(n_joints),
            kp=np.zeros(n_joints),
            kd=np.zeros(n_joints),
        )


class MotorChainRobot(Robot):
    """
    通用的机器人协议实现类
    该类通过 MotorChain (电机链) 驱动机器人，并负责重力补偿、夹爪逻辑和状态更新
    """

    def __init__(
        self,
        motor_chain: MotorChain,                     # 电机链驱动接口
        xml_path: Optional[str] = None,              # MuJoCo XML 模型路径，用于动力学计算
        use_gravity_comp: bool = True,               # 是否启用重力补偿
        gravity: Optional[np.ndarray] = None,        # 重力向量，默认为 [0, 0, -9.81]
        gravity_comp_factor: float = 1.0,            # 重力补偿系数，在get_robot.py中为 1.3
        gripper_index: Optional[int] = None,         # 夹爪电机的索引 (从0开始)，该值为6
        kp: Union[float, List[float]] = 10.0,        # 默认位置环 Kp
        kd: Union[float, List[float]] = 1.0,         # 默认速度环 Kd，在get_robot.py中为 1.5    
        joint_limits: Optional[np.ndarray] = None,   # 关节限位 [min, max]，如果提供则覆盖 XML 中的定义
        gripper_limits: Optional[np.ndarray] = None, # 夹爪限位 [closed, open]
        limit_gripper_force: float = -1,             # 是否限制夹爪堵转时的力矩。-1 表示不限制
        clip_motor_torque: float = np.inf,           # 截断（限幅）电机输出的额外力矩 (Offset Torque)
        gripper_type: GripperType = GripperType.LINEAR_4310, # 夹爪类型枚举
        temp_record_flag: bool = False,                      # 是否记录电机温度
        enable_gripper_calibration: bool = False,            # 是否启用夹爪限位自动校准
        zero_gravity_mode:bool = True,                       # 初始化时是否进入零重力模式
        # 以下是校准参数
        test_torque: float = 0.15,           # 夹爪检测用的测试力矩 (Nm)，不能超过0.2
        test_duration: float = 2.0,          # 每个方向的最大测试时间 (s)
        position_threshold: float = 0.01,   # 判断电机是否停止运动的位置阈值 (rad)
        check_interval: float = 0.05,        # 检查间隔时间 (s)
    ) -> None:
        self.temp_record_flag = temp_record_flag
        
        # --- 夹爪初始化逻辑 ---
        if gripper_index is not None:
            # 确保夹爪索引是最后一个电机
            assert gripper_index == len(motor_chain) - 1, (
                "Gripper index should be the last one, but got {gripper_index}"
            )

            # 如果启用了自动校准且未提供限位，则运行自动检测
            print(
                f"initializing motorchain robot, gripper_limits: {gripper_limits}, enable_gripper_calibration: {enable_gripper_calibration}"
            )
            if gripper_limits is None and enable_gripper_calibration:
                from i2rt.robots.utils import detect_gripper_limits

                logger = logging.getLogger(__name__)
                logger.info("Auto-detecting gripper limits...")
                # 调用工具函数检测夹爪物理限位
                detected_limits = detect_gripper_limits(
                    motor_chain=motor_chain,
                    gripper_index=gripper_index,
                    test_torque=test_torque,
                    max_duration=test_duration,
                    position_threshold=position_threshold,
                    check_interval=check_interval,
                )
                gripper_limits = np.array(detected_limits)
                logger.info(f"Gripper limits auto-detected: {gripper_limits}")
            elif gripper_limits is None:
                raise ValueError(
                    f"{self}: Gripper limits are required if gripper index is provided and auto-calibration is disabled."
                )
            else:
                # 使用提供的夹爪限位
                logger = logging.getLogger(__name__)
                logger.info(f"Using provided gripper limits: {gripper_limits}")

        self._last_gripper_command_qpos = 1 # 初始化为完全张开
        assert clip_motor_torque >= 0.0
        self._clip_motor_torque = clip_motor_torque
        self.motor_chain = motor_chain
        self.use_gravity_comp = use_gravity_comp
        self.gravity_comp_factor = gravity_comp_factor

        # --- 夹爪力控相关变量 ---
        self._gripper_index = gripper_index
        self.remapper = JointMapper({}, len(motor_chain))  # 默认映射器 (无重映射)
        self._gripper_limits = gripper_limits

        if self._gripper_index is not None:
            # 初始化夹爪力限制器 (用于软抓取/防堵转)
            self._gripper_force_limiter = GripperForceLimiter(
                max_force=limit_gripper_force, gripper_type=gripper_type, kp=kp[gripper_index]
            )  # force 单位为牛顿
            self._limit_gripper_force = limit_gripper_force

            # 创建关节映射器，用于处理夹爪的行程映射
            self.remapper = JointMapper(
                index_range_map={gripper_index: gripper_limits},
                total_dofs=len(motor_chain),
            )

        # 确保 kp, kd 是数组格式
        self._kp = (
            np.array([kp,] * len(motor_chain))
            if isinstance(kp, float)
            else np.array(kp)
        )
        self._kd = (
            np.array([kd,] * len(motor_chain))
            if isinstance(kd, float)
            else np.array(kd)
        )

        # --- 动力学模型 (MuJoCo) 初始化 ---
        self._joint_limits:Optional[np.ndarray] = None
        self._kinematics: Optional[Kinematics] = None
        if xml_path is not None:
            self.xml_path = os.path.expanduser(xml_path)
            # 初始化 MuJoCoKDL 用于计算逆动力学
            self.kdl = MuJoCoKDL(self.xml_path)
            if gravity is not None:
                self.kdl.set_gravity(gravity)
            # 从 XML 文件加载关节限位
            self._joint_limits = self.kdl.joint_limits
            # 初始化运动学求解器（用于正向和逆运动学）
            self._kinematics = Kinematics(self.xml_path, "grasp_site")
        else:
            assert use_gravity_comp is False, "Gravity compensation requires a valid XML path."
        
        # 时间戳相关：记录启动时间
        self._start_time = time.monotonic()

        # 如果提供了自定义关节限位，覆盖 XML 中的值，XML不准确
        if joint_limits is not None:
            joint_limits = np.array(joint_limits)
            assert np.all(joint_limits[:, 0] < joint_limits[:, 1]), (
                "Lower joint limits must be smaller than upper limits"
            )
            self._joint_limits = joint_limits
        
        # --- 线程同步锁 ---
        self._command_lock = threading.Lock() # 保护指令数据
        self._state_lock = threading.Lock()   # 保护状态数据
        self._joint_state: Optional[JointStates] = None
        
        # 阻塞直到接收到第一帧关节数据
        while self._joint_state is None:
            time.sleep(0.05)
            self._joint_state = self._motor_state_to_joint_state(self.motor_chain.read_states())
        
        self._commands = JointCommands.init_all_zero(len(motor_chain))
        
        # 检查当前位置是否在关节限位内 (防止上电时位置异常)
        self._check_current_qpos_in_joint_limits()

        # --- 启动后台控制线程 ---
        self._stop_event = threading.Event()  # 用于停止线程的事件信号
        self._server_thread = threading.Thread(target=self.start_server, name="robot_server")
        self._server_thread.start()

        # 如果不是零重力模式，则将当前位置设为目标位置 (位置保持)
        if not zero_gravity_mode:
            self.command_joint_pos(self._joint_state.pos)

    def __repr__(self) -> str:
        return f"MotorChainRobot(motor_chain={self.motor_chain})"

    def _check_current_qpos_in_joint_limits(self, buffer_rad: float = 0.1) -> None:
        """
        检查当前 self._joint_state 是否在关节限位内，如果超出限位（加上缓冲 buffer_rad），则抛出异常
        """
        if self._joint_state is None or self._joint_limits is None:
            raise RuntimeError(f"{self}: Joint limits:{self._joint_limits} or joint state:{self._joint_state} are not set.")

        current_pos = self._joint_state.pos

        # 区分机械臂关节和夹爪
        if self._gripper_index is not None:
            # 只检查机械臂关节，不检查夹爪
            arm_pos = current_pos[:self._gripper_index]
            arm_limits = self._joint_limits
        else:
            # 检查所有关节
            arm_pos = current_pos
            arm_limits = self._joint_limits

        # 检查是否有关节超出上下限位
        lower_limits = arm_limits[:, 0] - buffer_rad
        upper_limits = arm_limits[:, 1] + buffer_rad

        lower_violations = arm_pos < lower_limits
        upper_violations = arm_pos > upper_limits

        if np.any(lower_violations) or np.any(upper_violations):
            violation_details = []

            for i, (pos, lower, upper) in enumerate(zip(arm_pos, lower_limits, upper_limits)):
                if pos < lower:
                    violation_details.append(f"Joint {i}: {pos:.4f} < {lower:.4f} (lower limit)")
                elif pos > upper:
                    violation_details.append(f"Joint {i}: {pos:.4f} > {upper:.4f} (upper limit)")

            violation_msg = "; ".join(violation_details)
            # 停止电机链的运行以保护硬件
            self.motor_chain.running = False
            raise RuntimeError(f"{self}: Joint limit violation detected: {violation_msg}, the root reason should be zero position offset. possible solution: 1. move the arm to zero position and power cycle the robot. 2. Recalibrate the motor zero position.")

    def get_robot_info(self) -> Dict[str, Any]:
        """获取机器人信息，如 kp, kd, 关节限位, 夹爪限位等"""
        return {
            "kp": self._kp,
            "kd": self._kd,
            "joint_limits": self._joint_limits,
            "gripper_limits": self._gripper_limits,
            "gravity_comp_factor": self.gravity_comp_factor,
            "limit_gripper_effort": self._limit_gripper_force,
            "gripper_index": self._gripper_index,
        }

    def start_server(self) -> None:
        """
        启动后台服务线程，该线程循环调用 self.update() 来执行控制逻辑
        
        """
        last_time = time.time()
        iteration_count = 0
        self.update()

        logging.info("initializing, ....")

        while not self._stop_event.is_set():  # 检查是否收到停止信号
            current_time = time.time()
            elapsed_time = current_time - last_time

            self.update() # 执行一次控制更新
            
            if not self.motor_chain.running:
                raise RuntimeError(f"{self}: motor_chain_robot's motor chain is not running, exiting the robot server")
            time.sleep(0.004) # 控制循环频率约为 200-250Hz

            # 统计控制频率并打印日志
            iteration_count += 1
            if elapsed_time >= 10.0:
                control_frequency = iteration_count / elapsed_time
                logging.info(f"{self}: Grav Comp Control Frequency: {control_frequency:.2f} Hz")
                if control_frequency < 100:
                    logging.warning(
                        f"{self}: Gravity compensation control loop is slow, current frequency: {control_frequency:.2f} Hz"
                    )
                last_time = current_time
                iteration_count = 0

    def update(self) -> None:
        """
        更新机器人状态和控制指令
        核心逻辑：
        1. 获取最新的关节指令
        2. 计算重力补偿力矩
        3. 计算夹爪的力控/位置限制
        4. 将最终的力矩、位置、速度、Kp、Kd参数发送给电机链
        """
        # 获取指令副本，避免长时间占用锁
        with self._command_lock:
            joint_commands = copy.deepcopy(self._commands)
        
        with self._state_lock:
            # 计算重力补偿力矩 G(q)
            g = self._compute_gravity_compensation(self._joint_state)
            # 最终力矩 = 前馈力矩 + 重力补偿
            motor_torques = joint_commands.torques + g * self.gravity_comp_factor
            # 对力矩进行限幅，防止输出过大
            motor_torques = np.clip(motor_torques, -self._clip_motor_torque, self._clip_motor_torque)

            # --- 夹爪控制逻辑 ---
            if self._gripper_index is not None:
                if self._limit_gripper_force > 0 and self._joint_state is not None:
                    # 获取当前夹爪状态（转换到原始机器人关节空间）
                    gripper_state = {
                        "target_qpos": joint_commands.pos[self._gripper_index],
                        "current_qpos": self.remapper.to_robot_joint_pos_space(self._joint_state.pos)[
                            self._gripper_index
                        ],
                        "current_qvel": self._joint_state.vel[self._gripper_index],
                        "current_eff": self._joint_state.eff[self._gripper_index],
                        "current_normalized_qpos": self._joint_state.pos[self._gripper_index],
                        "target_normalized_qpos": self.remapper.to_command_joint_pos_space(joint_commands.pos)[
                            self._gripper_index
                        ],
                        "last_command_qpos": self._last_gripper_command_qpos,
                    }

                    # 更新夹爪力限制器，获取修正后的目标位置（模拟力控）
                    joint_commands.pos[self._gripper_index] = self._gripper_force_limiter.update(gripper_state)

                # 最后的限幅，确保夹爪指令不超出物理限位
                joint_commands.pos[self._gripper_index] = np.clip(
                    joint_commands.pos[self._gripper_index],
                    min(self._gripper_limits),
                    max(self._gripper_limits),
                )
                self._last_gripper_command_qpos = joint_commands.pos[self._gripper_index]
            
            # 如果电机链线程未启动，先发送一次指令并启动
            if not self.motor_chain.start_thread_flag:
                self.motor_chain.set_commands(
                    motor_torques,
                    pos=joint_commands.pos,
                    vel=joint_commands.vel,
                    kp=joint_commands.kp,
                    kd=joint_commands.kd,
                )
                self.motor_chain.start_thread()
                self.motor_chain.start_thread_flag = True
            
            # 发送指令给电机链，并获取最新的电机状态
            motor_state = self.motor_chain.set_commands(
                motor_torques,
                pos=joint_commands.pos,
                vel=joint_commands.vel,
                kp=joint_commands.kp,
                kd=joint_commands.kd,
            )
            
            # 更新内部关节状态
            self._joint_state = self._motor_state_to_joint_state(motor_state)
            
            # 持续监控关节限位 (针对 SWE-454 问题)
            self._check_current_qpos_in_joint_limits()

    def _motor_state_to_joint_state(self, motor_state: List[MotorInfo]) -> JointStates:
        """
        将电机状态 (MotorInfo) 转换为关节状态 (JointStates)，包括使用 remapper 进行单位或方向的转换
        """
        names = [str(i) for i in range(len(motor_state))]
        pos = np.array([motor.pos for motor in motor_state])
        pos = self.remapper.to_command_joint_pos_space(pos)
        vel = np.array([motor.vel for motor in motor_state])
        vel = self.remapper.to_command_joint_vel_space(vel)
        eff = np.array([motor.eff for motor in motor_state])
        temp_mos = np.array([motor.temp_mos for motor in motor_state])
        temp_rotor = np.array([motor.temp_rotor for motor in motor_state])
        return JointStates(
            names=names,
            pos=pos,
            vel=vel,
            eff=eff,
            temp_mos=temp_mos,
            temp_rotor=temp_rotor,
        )

    def _compute_gravity_compensation(self, joint_state: Optional[Dict[str, np.ndarray]]) -> np.ndarray:
        """
        计算重力补偿力矩，使用 MuJoCo 的逆动力学求解器：tau = G(q)
        """
        if joint_state is None or not self.use_gravity_comp:
            return np.zeros(len(self.motor_chain))
        elif self.use_gravity_comp:
            # 提取关节位置 (去除夹爪，因为 MuJoCoKDL 可能只包含机械臂模型)
            q = joint_state.pos[: self._gripper_index] if self._gripper_index is not None else joint_state.pos
            # 计算逆动力学，加速度和速度设为0，仅计算重力项
            t = self.kdl.compute_inverse_dynamics(q, np.zeros(q.shape), np.zeros(q.shape))
            
            # 简单的安全检查，如果重力力矩过大则打印并报错
            if np.max(np.abs(t)) > 20.0:
                print([f"{s:.2f}" for s in t])
                raise RuntimeError(f"{self}: too large torques")
            
            if self._gripper_index is None:
                return t
            else:
                # 如果有夹爪，给夹爪电机的重力补偿设为 0，并将前面的结果拼接
                return np.append(t, 0.0)

    # ----------------- Server Functions (外部调用接口) ----------------- #

    def num_dofs(self) -> int:
        """获取机器人的自由度数量 (包含夹爪)"""
        return len(self.motor_chain)

    def get_joint_pos(self) -> np.ndarray:
        """获取当前机器人的关节位置 (包含夹爪)，单位弧度"""
        with self._state_lock:
            return self._joint_state.pos

    def _clip_robot_joint_pos_command(self, pos: np.ndarray) -> np.ndarray:
        """
        将机器人关节位置指令截断在限位内，注意：不截断夹爪位置，夹爪由单独逻辑处理
        """
        if self._joint_limits is not None:
            if self._gripper_index is not None:
                # 仅限制机械臂关节
                pos[: self._gripper_index] = np.clip(
                    pos[: self._gripper_index],
                    self._joint_limits[:, 0],
                    self._joint_limits[:, 1],
                )
            else:
                pos = np.clip(pos, self._joint_limits[:, 0], self._joint_limits[:, 1])
        return pos

    def command_joint_pos(self, joint_pos: np.ndarray) -> None:
        """
        发送关节位置指令 (PD控制模式)
        Args:
            joint_pos: 目标关节位置数组
        """
        pos = self._clip_robot_joint_pos_command(joint_pos)
        with self._command_lock:
            self._commands = JointCommands.init_all_zero(len(self.motor_chain))
            self._commands.pos = self.remapper.to_robot_joint_pos_space(pos)
            self._commands.kp = self._kp
            self._commands.kd = self._kd

    def command_joint_state(self, joint_state: Dict[str, np.ndarray]) -> None:
        """
        发送完整的关节状态指令 (位置 + 速度 + 可选的Kp、Kd)
        Args:
            joint_state: 包含 'pos', 'vel', 以及可选 'kp', 'kd' 的字典
        """
        pos = self._clip_robot_joint_pos_command(joint_state["pos"])
        vel = joint_state["vel"]
        self._commands = JointCommands.init_all_zero(len(self.motor_chain))
        kp = joint_state.get("kp", self._kp)
        kd = joint_state.get("kd", self._kd)
        with self._command_lock:
            self._commands.pos = self.remapper.to_robot_joint_pos_space(pos)
            self._commands.vel = self.remapper.to_robot_joint_vel_space(vel)
            self._commands.kp = kp
            self._commands.kd = kd

    def zero_torque_mode(self) -> None:
        """进入零力矩模式 (相当于电机释放，仅重力补偿起作用)"""
        logging.info(f"Entering zero_torque_mode for {self}")
        with self._command_lock:
            self._commands = JointCommands.init_all_zero(len(self.motor_chain))
            self._kp = np.zeros(len(self.motor_chain))
            self._kd = np.zeros(len(self.motor_chain))

    def get_observations(self) -> Dict[str, np.ndarray]:
        """
        获取机器人的当前观测数据，包含关节位置、速度、力矩，以及可选的温度信息
        """
        with self._state_lock:
            if self._gripper_index is None:
                result = {
                    "joint_pos": self._joint_state.pos,
                    "joint_vel": self._joint_state.vel,
                    "joint_eff": self._joint_state.eff,
                }
            else:
                # 如果有夹爪，将夹爪位置单独列出 (通常用于强化学习观测空间分离)
                result = {
                    "joint_pos": self._joint_state.pos[: self._gripper_index],
                    "joint_vel": self._joint_state.vel,
                    "joint_eff": self._joint_state.eff,
                    "gripper_pos": np.array([self._joint_state.pos[self._gripper_index]]),
                    "gripper_vel": np.array([self._joint_state.vel[self._gripper_index]]),
                    "gripper_eff": np.array([self._joint_state.eff[self._gripper_index]]),
                }
            if self.temp_record_flag:
                result["temp_mos"] = self._joint_state.temp_mos
                result["temp_rotor"] = self._joint_state.temp_rotor
            return result

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        """退出上下文管理器时调用，安全关闭机器人"""
        self.close()

    def move_joints(self, target_joint_positions: np.ndarray, time_interval_s: float = 2.0) -> None:
        """
        平滑移动关节到目标位置 (使用七次多项式插值，速度、加速度、加加速度连续)
        
        注意：在命令空间进行插值，确保夹爪（归一化0-1）和其他关节（弧度）的速度单位正确。
        速度会通过 remapper 自动转换到机器人空间。
        
        Args:
            target_joint_positions: 目标关节位置（命令空间：夹爪0-1，其他关节弧度）
            time_interval_s: 移动总耗时
        """
        with self._state_lock:
            current_pos = self._joint_state.pos  # 命令空间位置
        assert len(current_pos) == len(target_joint_positions)
        
        # 确保输入是命令空间的位置
        start_pos = np.asarray(current_pos)  # 命令空间
        end_pos = np.asarray(target_joint_positions)  # 命令空间
        duration = time_interval_s
        
        steps = 50  # 将时间间隔分为 50 步
        dt = duration / steps  # 每步的时间间隔
        
        for i in range(steps + 1):
            current_time = i * dt
            
            # 归一化时间
            if duration <= 0:
                t = 1.0
            else:
                t = current_time / duration
                if t <= 0:
                    t = 0.0
                elif t >= 1.0:
                    t = 1.0
            
            # 边界条件处理
            if t <= 0:
                pos = start_pos.copy()
                vel = np.zeros_like(start_pos)
            elif t >= 1.0:
                pos = end_pos.copy()
                vel = np.zeros_like(start_pos)
            else:
                # 计算七次多项式的各项
                t2 = t * t
                t3 = t2 * t
                t4 = t3 * t
                t5 = t4 * t
                t6 = t5 * t
                t7 = t6 * t
                
                # 七次多项式系数 (位置)
                a0 = 1 - 35*t4 + 84*t5 - 70*t6 + 20*t7
                a1 = 35*t4 - 84*t5 + 70*t6 - 20*t7
                
                # 一阶导数系数 (速度)
                da0 = -140*t3 + 420*t4 - 420*t5 + 140*t6
                da1 = 140*t3 - 420*t4 + 420*t5 - 140*t6
                
                # 在命令空间计算位置和速度
                # 对于夹爪：速度单位是"归一化单位/秒"，会通过remapper转换为弧度/秒
                # 对于其他关节：速度单位是"弧度/秒"，保持不变
                pos = a0 * start_pos + a1 * end_pos
                vel = (da0 * start_pos + da1 * end_pos) / duration
            
            # 同时发送位置和速度命令（都在命令空间）
            # command_joint_state 会通过 remapper 自动转换到机器人空间
            self.command_joint_state({"pos": pos, "vel": vel})
            time.sleep(dt)

    def close(self) -> None:
        """安全关闭机器人，停止线程并关闭电机链。"""
        # self.move_to_zero()
        self._stop_event.set()  # 发送停止信号
        self._server_thread.join()  # 等待线程结束
        # 关闭电机链（会失能所有电机）
        self.motor_chain.close()
        print("Robot closed with all motors disabled.")

    def update_kp_kd(self, kp: np.ndarray, kd: np.ndarray) -> None:
        """实时更新全局 Kp、Kd参数"""
        assert kp.shape == self._kp.shape == kd.shape
        self._kp = kp
        self._kd = kd

    def get_timestamp(self) -> float:
        """获取从启动开始的时间戳（秒）"""
        return time.monotonic() - self._start_time

    def get_home_pose(self) -> np.ndarray:
        """
        获取零关节位置对应的末端执行器位姿 (pose_6d: x, y, z, roll, pitch, yaw)
        """
        if self._kinematics is None:
            raise RuntimeError("Kinematics not initialized. XML path is required.")
        
        # 零关节位置（不包括夹爪）
        n_arm_joints = len(self.motor_chain) if self._gripper_index is None else self._gripper_index
        zero_joint_pos = np.zeros(n_arm_joints)
        
        # 计算正向运动学，得到 4x4 变换矩阵
        transform_matrix = self._kinematics.fk(zero_joint_pos)
        
        # 提取位置 (x, y, z)
        position = transform_matrix[:3, 3]
        
        # 提取旋转矩阵并转换为 roll, pitch, yaw (XYZ 顺序)
        rotation_matrix = transform_matrix[:3, :3]
        rot = Rotation.from_matrix(rotation_matrix)
        euler_angles = rot.as_euler('xyz')  # roll, pitch, yaw
        
        # 组合成 pose_6d: [x, y, z, roll, pitch, yaw]
        pose_6d = np.concatenate([position, euler_angles])
        return pose_6d

    def get_eef_state(self) -> Dict[str, Any]:
        """
        获取当前末端执行器状态
        返回包含 pose_6d, gripper_pos, timestamp 的字典
        """
        if self._kinematics is None:
            raise RuntimeError("Kinematics not initialized. XML path is required.")
        
        with self._state_lock:
            joint_pos = self._joint_state.pos.copy()
            timestamp = self.get_timestamp()
            
            # 获取机械臂关节位置（不包括夹爪）
            if self._gripper_index is not None:
                arm_joint_pos = joint_pos[:self._gripper_index]
                gripper_pos = joint_pos[self._gripper_index]
            else:
                arm_joint_pos = joint_pos
                gripper_pos = 0.0
            
            # 计算正向运动学
            transform_matrix = self._kinematics.fk(arm_joint_pos)
            
            # 提取位置
            position = transform_matrix[:3, 3]
            
            # 提取旋转并转换为 roll, pitch, yaw
            rotation_matrix = transform_matrix[:3, :3]
            rot = Rotation.from_matrix(rotation_matrix)
            euler_angles = rot.as_euler('xyz')
            
            # 组合成 pose_6d
            pose_6d = np.concatenate([position, euler_angles])
            
            # 将夹爪位置从归一化空间转换到物理空间（米）
            if self._gripper_index is not None and self._gripper_limits is not None:
                # gripper_pos 在命令空间是归一化的 0-1，需要转换到物理空间
                # 假设 gripper_limits 是 [closed, open] 在物理空间（米）
                gripper_physical_pos = (
                    self._gripper_limits[0] + 
                    gripper_pos * (self._gripper_limits[1] - self._gripper_limits[0])
                )
            else:
                gripper_physical_pos = 0.0
        
        return {
            "pose_6d": pose_6d,
            "gripper_pos": gripper_physical_pos,
            "timestamp": timestamp,
        }

    def reset_to_home(self) -> None:
        """
        平滑移动机器人到零关节位置（初始位置）
        """
        # 零关节位置（包括夹爪）
        n_joints = len(self.motor_chain)
        home_joint_pos = np.zeros(n_joints)
        
        # 使用 move_joints 平滑移动到零位置
        self.move_joints(home_joint_pos, time_interval_s=2.0)

    def set_eef_cmd(self, pose_6d: np.ndarray, gripper_pos: Optional[float] = None) -> None:
        """
        设置末端执行器指令（通过逆运动学转换为关节位置指令）
        
        Args:
            pose_6d: 目标位姿 [x, y, z, roll, pitch, yaw]
            gripper_pos: 目标夹爪位置（米），如果为 None 则保持当前位置
        """
        if self._kinematics is None:
            raise RuntimeError("Kinematics not initialized. XML path is required.")
        
        # 将 pose_6d 转换为 4x4 变换矩阵
        position = pose_6d[:3]
        euler_angles = pose_6d[3:]  # roll, pitch, yaw
        
        # 创建旋转矩阵
        rot = Rotation.from_euler('xyz', euler_angles)
        rotation_matrix = rot.as_matrix()
        
        # 构建 4x4 变换矩阵
        transform_matrix = np.eye(4)
        transform_matrix[:3, :3] = rotation_matrix
        transform_matrix[:3, 3] = position
        
        # 获取当前关节位置作为逆运动学的初始值
        with self._state_lock:
            current_joint_pos = self._joint_state.pos.copy()
            if self._gripper_index is not None:
                current_arm_joint_pos = current_joint_pos[:self._gripper_index]
            else:
                current_arm_joint_pos = current_joint_pos
        
        # 求解逆运动学
        success, target_arm_joint_pos = self._kinematics.ik(
            transform_matrix,
            "grasp_site",
            init_q=current_arm_joint_pos,
            max_iters=200,
            verbose=False,
        )
        
        if not success:
            logging.warning("Inverse kinematics failed, using current joint position")
            target_arm_joint_pos = current_arm_joint_pos
        
        # 组合目标关节位置（包括夹爪）
        if self._gripper_index is not None:
            target_joint_pos = np.zeros(len(self.motor_chain))
            target_joint_pos[:self._gripper_index] = target_arm_joint_pos
            
            # 处理夹爪位置
            if gripper_pos is not None:
                # 将物理空间（米）转换为命令空间（归一化 0-1）
                if self._gripper_limits is not None:
                    gripper_range = self._gripper_limits[1] - self._gripper_limits[0]
                    if gripper_range > 0:
                        normalized_gripper_pos = (gripper_pos - self._gripper_limits[0]) / gripper_range
                        normalized_gripper_pos = np.clip(normalized_gripper_pos, 0.0, 1.0)
                    else:
                        normalized_gripper_pos = 0.0
                else:
                    normalized_gripper_pos = 0.0
                target_joint_pos[self._gripper_index] = normalized_gripper_pos
            else:
                # 保持当前夹爪位置
                target_joint_pos[self._gripper_index] = current_joint_pos[self._gripper_index]
        else:
            target_joint_pos = target_arm_joint_pos
        
        # 发送关节位置指令
        self.command_joint_pos(target_joint_pos)

    def set_to_damping(self) -> None:
        """
        设置为阻尼模式：kp=0, kd=default_kd，保持当前位置
        这样机器人会保持当前位置，只有阻尼起作用
        """
        logging.info(f"Setting {self} to damping mode")
        
        # 获取当前位置
        with self._state_lock:
            current_joint_pos = self._joint_state.pos.copy()
        
        # 设置 kp=0, kd 保持默认值
        self._kp = np.zeros(len(self.motor_chain))
        # kd 保持当前值不变（已经是默认的阻尼值）
        
        # 将当前位置设为目标位置（保持当前位置），并应用新的 kp/kd
        self.command_joint_pos(current_joint_pos)


if __name__ == "__main__":
    import argparse
    import time

    from i2rt.robots.get_robot import get_yam_robot
    from i2rt.utils.utils import override_log_level

    # 设置日志级别
    override_log_level(level=logging.INFO)

    args = argparse.ArgumentParser()
    args.add_argument("--gripper_type", type=str, default="linear_4310")
    args.add_argument("--channel", type=str, default="can0")
    args.add_argument("--operation_mode", type=str, default="gravity_comp")

    args = args.parse_args()

    # 从字符串获取夹爪类型枚举
    gripper_type = GripperType.from_string_name(args.gripper_type)

    print(f"Initializing yam with gripper type: {gripper_type}")
    # 获取机器人实例 (工厂函数)
    robot = get_yam_robot(args.channel, gripper_type=gripper_type)

    if args.operation_mode == "gravity_comp":
        # 仅运行重力补偿模式
        while True:
            print(robot.get_observations())
            time.sleep(1)
    elif args.operation_mode == "test_gripper":
        # 测试夹爪开合
        assert gripper_type != GripperType.YAM_TEACHING_HANDLE, (
            "test_gripper is not supported for YAM_TEACHING_HANDLE, teaching handle is a passive device"
        )
        for _ in range(30):
            for gripper_pos in [0.01, 0.98]: # [0.8, 0.01]
                print(f"gripper_pos: {gripper_pos}")
                # 仅改变夹爪位置 (假设是6轴机械臂，第7个值是夹爪)
                robot.command_joint_pos(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, gripper_pos]))
                time.sleep(4)
                print(robot.get_observations())
    elif args.operation_mode == "stay_current_qpos":
        # 保持当前姿态 (Position Hold)
        current_qpos = robot.get_joint_pos()
        robot.command_joint_pos(current_qpos)
        while True:
            time.sleep(1)