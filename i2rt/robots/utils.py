import enum
import logging
import os
import queue
import time
from functools import partial
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from i2rt.motor_drivers.dm_driver import DMChainCanInterface

# 获取i2rt文件夹作为根目录
I2RT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YAM_XML_PATH = os.path.join(I2RT_ROOT, "robot_models/yam/yam.xml")
YAM_XML_LW_GRIPPER_PATH = os.path.join(I2RT_ROOT, "robot_models/yam/yam_lw_gripper.xml")
YAM_XML_LINEAR_4310_PATH = os.path.join(I2RT_ROOT, "robot_models/yam/yam_4310_linear.xml")
YAM_TEACHING_HANDLE_PATH = os.path.join(I2RT_ROOT, "robot_models/yam/yam_teaching_handle.xml")
YAM_NO_GRIPPER_PATH = os.path.join(I2RT_ROOT, "robot_models/yam/yam_no_gripper.xml")

class GripperType(enum.Enum):
    """
    夹爪类型枚举，定义了支持的不同夹爪硬件及其属性。
    """
    CRANK_4310 = "crank_4310"  # 使用 4310 电机驱动的曲柄连杆夹爪
    LINEAR_3507 = "linear_3507"  # 使用 3507 电机驱动的直线执行器夹爪
    LINEAR_4310 = "linear_4310"  # 使用 4310 电机驱动的直线执行器夹爪

    YAM_TEACHING_HANDLE = "yam_teaching_handle" # yam handle示教手柄
    NO_GRIPPER = "no_gripper" # 无夹爪

    @classmethod
    def from_string_name(cls, name: str) -> "GripperType":
        """根据字符串名称返回对应的枚举实例"""
        if name == "crank_4310":
            return cls.CRANK_4310
        elif name == "linear_3507":
            return cls.LINEAR_3507
        elif name == "linear_4310":
            return cls.LINEAR_4310
        elif name == "yam_teaching_handle":
            return cls.YAM_TEACHING_HANDLE
        elif name == "no_gripper":
            return cls.NO_GRIPPER
        else:
            raise ValueError(
                f"Unknown gripper type: {name}, gripper has to be one of the following: {GripperType.available_grippers()}"
            )
    @classmethod
    def available_grippers(cls) -> List[str]:
        """返回所有可用夹爪的名称列表"""
        return [gripper.value for gripper in GripperType]

    def get_gripper_limits(self) -> Optional[tuple[float, float]]:
        """
        获取夹爪的物理限位（弧度）
        返回 None 表示需要在运行时校准或无限位
        """
        if self == GripperType.CRANK_4310:
            return 0.0, -2.7 # 曲柄夹爪有固定的角度范围
        elif self in [GripperType.LINEAR_3507, GripperType.LINEAR_4310]:
            return None # 直线夹爪通常需要在上电时检测限位
        elif self in [GripperType.YAM_TEACHING_HANDLE, GripperType.NO_GRIPPER]:
            return None

    def get_gripper_needs_calibration(self) -> bool:
        """判断该类型夹爪是否需要启动时校准（归零）"""
        if self == GripperType.CRANK_4310:
            return False
        elif self in [GripperType.LINEAR_3507, GripperType.LINEAR_4310]:
            return True # 需要启动时校准
        elif self in [GripperType.YAM_TEACHING_HANDLE, GripperType.NO_GRIPPER]:
            return False

    def get_xml_path(self) -> str:
        """获取该夹爪对应的 MuJoCo XML 模型文件路径"""
        if self == GripperType.CRANK_4310:
            return YAM_XML_PATH
        elif self == GripperType.LINEAR_3507:
            return YAM_XML_LW_GRIPPER_PATH
        elif self == GripperType.LINEAR_4310:
            return YAM_XML_LINEAR_4310_PATH
        elif self == GripperType.YAM_TEACHING_HANDLE:
            return YAM_TEACHING_HANDLE_PATH
        elif self == GripperType.NO_GRIPPER:
            return YAM_NO_GRIPPER_PATH
        else:
            raise ValueError(f"Unknown gripper type: {self}")

    def get_motor_kp_kd(self) -> tuple[float, float]:
        """获取电机控制的默认 PD 参数 (Kp, Kd)"""
        if self in [GripperType.CRANK_4310, GripperType.LINEAR_4310]:
            return 20, 0.5
        elif self in [GripperType.LINEAR_3507]:
            return 10, 0.3
        elif self == GripperType.YAM_TEACHING_HANDLE:
            return -1.0, -1.0  # 示教手柄不需要 PD 控制（通常是零力模式）
        else:
            raise ValueError(f"Unknown gripper type: {self}")

    def get_motor_type(self) -> str:
        """获取驱动电机的型号"""
        if self in [GripperType.CRANK_4310, GripperType.LINEAR_4310]:
            return "DM4310"
        elif self in [GripperType.LINEAR_3507]:
            return "DM3507"
        elif self == GripperType.YAM_TEACHING_HANDLE:
            return ""  # 或者抛出未实现错误
        else:
            raise ValueError(f"Unknown gripper type: {self}")

    def get_gripper_limiter_params(self) -> tuple[float, float, float, callable]:
        """
        获取夹爪力限制器的参数
        返回:
            clog_force_threshold: 阻塞力阈值（判断是否夹住物体）
            clog_speed_threshold: 阻塞速度阈值
            sign: 方向符号，
            gripper_force_torque_map: 力矩与夹持力的映射函数
        """
        if self == GripperType.CRANK_4310:
            return (
                0.5,
                0.2,
                1.0,
                partial(
                    zero_linkage_crank_gripper_force_torque_map,
                    motor_reading_to_crank_angle=lambda x: (-x + 0.174), # 角度转换函数
                    gripper_close_angle=8 / 180.0 * np.pi,
                    gripper_open_angle=170 / 180.0 * np.pi,
                    gripper_stroke=0.071,  # 单位：米
                ),
            )
        elif self == GripperType.LINEAR_3507:
            return (
                0.5, 
                0.3,  
                1.0, 
                partial(
                    linear_gripper_force_torque_map,
                    motor_stroke=6.57, # 电机总行程（rad）
                    gripper_stroke=0.096, # 夹爪总行程（m）
                ),
            )
        # 根据情况修改所有参数
        elif self == GripperType.LINEAR_4310:
            return (
                0.5, # 根据摩擦力微调，0.4~0.6
                0.3,
                1.0, # 电机正转，夹爪张开
                partial(
                    linear_gripper_force_torque_map,
                    motor_stroke=5.09, # 电机总行程（rad）
                    gripper_stroke=0.088 # 夹爪总行程（米）
                ),
            )
        elif self in [GripperType.YAM_TEACHING_HANDLE, GripperType.NO_GRIPPER]:
            return -1.0, -1.0, -1.0, None


class JointMapper:
    def __init__(self, index_range_map: Dict[int, Tuple[float, float]], total_dofs: int):
        """_summary_
        该类用于将指令空间（通常归一化或特定范围）的关节位置映射到机器人实际的关节空间
        Args:
            index_range_map (Dict[int, Tuple[float, float]]): 0 索引的映射表，键是关节索引，值是 (起始位置, 结束位置)
            total_dofs (int): 机器人的总自由度数（包括夹爪）
        """
        self.empty = len(index_range_map) == 0
        if not self.empty:
            self.joints_one_hot = np.zeros(total_dofs).astype(bool)
            self.joint_limits = []
            for idx, (start, end) in index_range_map.items():
                self.joints_one_hot[idx] = True # 标记需要映射的关节
                self.joint_limits.append((start, end))
            self.joint_limits = np.array(self.joint_limits)
            # 计算每个关节的活动范围
            self.joint_range = self.joint_limits[:, 1] - self.joint_limits[:, 0]

    def to_robot_joint_pos_space(self, command_joint_pos: np.ndarray) -> np.ndarray:
        """将指令位置映射到机器人实际关节位置"""
        if self.empty:
            return command_joint_pos
        command_joint_pos = np.asarray(command_joint_pos, order="C")
        result = command_joint_pos.copy()
        needs_remapping = command_joint_pos[self.joints_one_hot]
        # 线性插值映射：cmd * range + min
        needs_remapping = needs_remapping * self.joint_range + self.joint_limits[:, 0]
        result[self.joints_one_hot] = needs_remapping
        return result

    def to_robot_joint_vel_space(self, command_joint_vel: np.ndarray) -> np.ndarray:
        """将指令速度映射到机器人实际关节速度"""
        if self.empty:
            return command_joint_vel
        result = command_joint_vel.copy()
        needs_remapping = command_joint_vel[self.joints_one_hot]
        # 速度只需要乘以范围比例
        needs_remapping = needs_remapping * self.joint_range
        result[self.joints_one_hot] = needs_remapping
        return result

    def to_command_joint_vel_space(self, robot_joint_vel: np.ndarray) -> np.ndarray:
        """将机器人实际关节速度反向映射到指令速度"""
        if self.empty:
            return robot_joint_vel
        result = robot_joint_vel.copy()
        needs_remapping = robot_joint_vel[self.joints_one_hot]
        # 反向映射除以范围
        needs_remapping = needs_remapping / self.joint_range
        result[self.joints_one_hot] = needs_remapping
        return result

    def to_command_joint_pos_space(self, robot_joint_pos: np.ndarray) -> np.ndarray:
        """将机器人实际关节位置反向映射到指令位置"""
        if self.empty:
            return robot_joint_pos
        result = robot_joint_pos.copy()
        needs_remapping = robot_joint_pos[self.joints_one_hot]
        # 反向线性插值：(pos - min) / range
        needs_remapping = (needs_remapping - self.joint_limits[:, 0]) / self.joint_range
        result[self.joints_one_hot] = needs_remapping
        return result


def linear_gripper_force_torque_map(
    motor_stroke: float, gripper_stroke: float, gripper_force: float, current_angle: float
) -> float:
    """
    计算直线夹爪在给定夹持力下所需的电机扭矩
    原理：基于虚功原理或传动比，Force * Linear_Dist = Torque * Angular_Dist
    Args:
        motor_stroke (float): 电机总行程（rad）
        gripper_stroke (float): 夹爪总行程（m）
        gripper_force (float): 目标夹持力（N）
    """
    # torque = gripper_force * gripper_stroke / motor_stroke (反向推导)
    return gripper_force * gripper_stroke / motor_stroke


def zero_linkage_crank_gripper_force_torque_map(
    gripper_close_angle: float,
    gripper_open_angle: float,
    motor_reading_to_crank_angle: Callable[[float], float],
    gripper_stroke: float,
    current_angle: float,
    gripper_force: float,
) -> float:
    """
    计算曲柄连杆夹爪在给定夹持力下所需的电机扭矩
    """
    current_angle = motor_reading_to_crank_angle(current_angle)
    # 计算曲柄半径，基于总行程和角度变化
    crank_radius = gripper_stroke / (2 * (np.cos(gripper_close_angle) - np.cos(gripper_open_angle)))
    # 夹爪位置计算（此处注释掉了）
    # gripper_position = crank_radius * (np.cos(gripper_close_angle) - np.cos(current_angle))
    
    # 计算夹爪位置对角度的梯度（导数），用于力/力矩转换
    grad_gripper_position = crank_radius * np.sin(current_angle)

    # 计算目标力矩：Torque = Force * (dx/dtheta)
    target_torque = gripper_force * grad_gripper_position
    return target_torque


class GripperForceLimiter:
    """
    夹爪力限制器，用于防止夹爪输出过大的力，并检测是否夹住物体（阻塞检测）
    """
    def __init__(
        self,
        max_force: float,
        gripper_type: GripperType,
        kp: float,
        average_torque_window: float = 0.1,  # 时间窗口（秒）
        debug: bool = False,
    ):
        self.max_force = max_force
        self.gripper_type = gripper_type
        self._is_clogged = False # 标记是否发生阻塞（夹住物体）
        self._gripper_adjusted_qpos = None # 调整后的目标位置
        self._kp = kp
        self._past_gripper_effort_queue = queue.Queue(maxsize=1000) # 用于存储历史力矩数据
        self.average_torque_window = average_torque_window
        self.debug = debug
        # 获取该夹爪类型的阈值参数和映射函数
        (self.clog_force_threshold, self.clog_speed_threshold, self.sign, _gripper_force_torque_map) = (
            self.gripper_type.get_gripper_limiter_params()
        )
        # 偏函数绑定最大力参数
        self.gripper_force_torque_map = partial(
            _gripper_force_torque_map,
            gripper_force=self.max_force,
        )

    def compute_target_gripper_torque(self, gripper_state: Dict[str, float]) -> float:
        """
        根据当前状态计算目标力矩，并判断是否进入或退出阻塞状态
        """
        current_speed = gripper_state["current_qvel"]
        # 提取历史力矩数据
        history_ts, history_effort = zip(*self._past_gripper_effort_queue.queue, strict=False)
        history_ts = np.array(history_ts)
        history_effort = np.array(history_effort)
        
        # 只计算时间窗口内的平均力矩
        valid_idx = history_ts > time.time() - self.average_torque_window
        average_effort = np.abs(np.mean(history_effort[valid_idx]))

        if self.debug:
            print(f"average_effort: {average_effort}")

        if self._is_clogged:
            # 如果已经阻塞，检查是否满足解除条件（目标位置发生变化，或者力矩变小）
            normalized_current_qpos = gripper_state["current_normalized_qpos"]
            normalized_target_qpos = gripper_state["target_normalized_qpos"]
            # 0 代表闭合, 1 代表张开
            # 如果想张开 (current < target) 或者平均力矩很小，则解除阻塞
            if (normalized_current_qpos < normalized_target_qpos) or average_effort < 0.2:  # want to open
                self._is_clogged = False
        elif average_effort > self.clog_force_threshold and np.abs(current_speed) < self.clog_speed_threshold:
            # 如果未阻塞，但力矩超过阈值且速度很低，则判定为阻塞
            self._is_clogged = True

        if self._is_clogged:
            # 如果阻塞，根据映射函数计算在当前角度下维持最大力所需的力矩
            target_eff = self.gripper_force_torque_map(current_angle=gripper_state["current_qpos"])
            self._is_clogged = True
            return target_eff + 0.3  # 额外增加 0.3 用于补偿摩擦力
        else:
            return None

    def update(self, gripper_state: Dict[str, float]) -> None:
        """
        更新限制器状态，并返回限制后的目标位置，该方法利用力控制逻辑修改位置指令，模拟阻抗控制效果
        """
        # 维护历史队列大小
        if self._past_gripper_effort_queue.full():
            self._past_gripper_effort_queue.get()
        current_ts = time.time()
        self._past_gripper_effort_queue.put((current_ts, gripper_state["current_eff"]))
        
        # 计算是否有目标力矩（即是否阻塞）
        target_eff = self.compute_target_gripper_torque(gripper_state)

        if target_eff is not None:
            # 如果需要限制力矩
            command_sign = np.sign(gripper_state["target_qpos"] - gripper_state["current_qpos"]) * self.sign
            # 反算在 PD 控制下，产生 0 力矩所需的“虚拟位置”
            current_zero_eff_pos = (
                gripper_state["last_command_qpos"] - command_sign * np.abs(gripper_state["current_eff"]) / self._kp
            )
            # 计算为了产生 target_eff 力矩，需要设定的目标位置
            target_gripper_raw_pos = current_zero_eff_pos + command_sign * np.abs(target_eff) / self._kp
            if self.debug:
                print("clogged")
                print(f"gripper_state: {gripper_state}")
                print("current zero eff")
                print(current_zero_eff_pos)
                print(f"target_gripper_raw_pos: {target_gripper_raw_pos}")
            
            # 更新调整后的目标位置（使用低通滤波平滑变化）
            a = 0.1
            if self._gripper_adjusted_qpos is None: # 初始化为目标位置
                self._gripper_adjusted_qpos = target_gripper_raw_pos
            self._gripper_adjusted_qpos = (1 - a) * self._gripper_adjusted_qpos + a * target_gripper_raw_pos
            return self._gripper_adjusted_qpos
        else:
            if self.debug:
                print("unclogged")
            # 如果没有阻塞，直接使用新的指令位置，并重置调整变量
            self._gripper_adjusted_qpos = gripper_state["current_qpos"]
            return gripper_state["target_qpos"]


def detect_gripper_limits(
    motor_chain: DMChainCanInterface,
    gripper_index: int = 6,
    test_torque: float = 0.15, # 夹爪检测用的测试力矩 (Nm)，不能超过0.2
    max_duration: float = 2.0,
    position_threshold: float = 0.01,
    check_interval: float = 0.05,
) -> List[float]:
    """
    通过施加测试力矩并监测位置变化来检测夹爪的物理限位

    Args:
        motor_chain: 电机链接口
        gripper_index: 夹爪电机的索引
        test_torque: 用于检测的测试力矩 (Nm)
        max_duration: 每个方向的最大测试持续时间 (秒)
        position_threshold: 判断电机是否仍在移动的位置变化阈值 (弧度)
        check_interval: 检查间隔 (秒)

    Returns:
        检测到的限位列表 [limit1, limit2]
    """
    logger = logging.getLogger(__name__)
    positions = []
    num_motors = len(motor_chain.motor_list)
    zero_torques = np.zeros(num_motors)

    # 获取夹爪电机的方向配置
    motor_direction = motor_chain.motor_direction[gripper_index]

    # 记录初始位置
    initial_states = motor_chain.read_states()
    init_torque = np.array([state.eff for state in initial_states])
    initial_pos = initial_states[gripper_index].pos
    positions.append(initial_pos)
    logger.info(f"Gripper calibration starting from position: {initial_pos:.4f}")

    # 测试两个方向 (1 和 -1)
    for direction in [1, -1]:
        logger.info(f"Testing gripper direction: {direction}")
        test_torques = init_torque
        test_torques[gripper_index] = direction * test_torque

        start_time = time.time()
        last_pos = None
        position_stable_count = 0

        while time.time() - start_time < max_duration:
            motor_chain.set_commands(torques=test_torques)
            time.sleep(check_interval)

            states = motor_chain.read_states()
            current_pos = states[gripper_index].pos
            positions.append(current_pos)

            # 检查位置是否停止变化（夹爪碰到限位）
            if last_pos is not None:
                pos_change = abs(current_pos - last_pos)
                if pos_change < position_threshold:
                    position_stable_count += 1
                else:
                    position_stable_count = 0

                # 如果位置连续稳定多次，认为已碰到限位
                if position_stable_count >= 3: # 连续稳定3次，认为已碰到限位
                    logger.info(f"Gripper limit detected: pos={current_pos:.4f}")
                    break

            last_pos = current_pos

        time.sleep(0.3)

    # 计算检测到的范围
    min_pos = min(positions)
    max_pos = max(positions)

    # 根据电机方向排序限位
    if motor_direction > 0:
        # 正向：[最大值, 最小值]
        detected_limits = [max_pos, min_pos]
    else:
        # 负向：[最小值, 最大值]
        detected_limits = [min_pos, max_pos]

    logger.info(f"Motor direction: {motor_direction}, detected limits: {detected_limits}")
    return detected_limits