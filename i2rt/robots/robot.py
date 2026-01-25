import enum
from abc import abstractmethod
from typing import Any, Dict, Protocol, Union, runtime_checkable

import numpy as np
from dm_env.specs import Array

# 定义动作规范的类型别名
# ActionSpec 可以是一个单独的 Array，也可以是一个嵌套的字典结构
# 用于描述机器人接受的动作数据格式（例如：形状、数据类型）
ActionSpec = Union[Array, Dict[str, "ActionSpec"]]
"""Action specification for the agent/robot. It also includes the action space for the gripper."""


@enum.unique
class RobotType(enum.Enum):
    """
    机器人类型枚举
    """
    ARM = "arm"                  # 机械臂
    MOBILE_BASE = "mobile_base"  # 移动底盘


@runtime_checkable
class Robot(Protocol):
    """
    通用的机器人协议（接口）
    使用 @runtime_checkable 装饰器使得可以使用 isinstance(obj, Robot) 进行运行时检查
    """

    @abstractmethod
    def num_dofs(self) -> int:
        """
        获取机器人可控自由度的数量
        必须在子类中实现
        """
        raise NotImplementedError

    def get_joint_pos(self) -> np.ndarray:
        """
        获取机器人当前的关节位置（rad）
        """
        pass

    def get_joint_state(self) -> Dict[str, np.ndarray]:
        """
        获取机器人当前的关节状态（包含位置和速度）
        Returns:
            Dict[str, np.ndarray]: 包含 'pos' (位置) 和 'vel' (速度) 的字典，单位均为弧度
        """
        pass

    def command_joint_pos(self, joint_pos: np.ndarray) -> None:
        """
        向机器人发送关节位置控制指令
        Args:
            joint_pos (np.ndarray): 目标关节位置数组
        """
        pass

    def command_target_vel(self, joint_vel: np.ndarray) -> None:
        """
        向机器人发送关节速度控制指令
        Args:
            joint_vel (np.ndarray): 目标关节速度数组
        """
        pass

    def command_joint_state(self, joint_state: Dict[str, np.ndarray]) -> None:
        """
        向机器人发送关节状态指令（通常包含位置、速度甚至力矩）
        Args:
            joint_state (Dict[str, np.ndarray]): 包含目标状态的字典
        """
        pass

    @abstractmethod
    def get_observations(self) -> Dict[str, np.ndarray]:
        """
        获取机器人的当前观测数据
        必须在子类中实现

        这不仅仅是关节状态，还可以包含所有可用的传感器信息，例如相机图像、力传感器数据、IMU 数据等
        Returns:
            Dict[str, np.ndarray]: 观测数据字典
        """
        raise NotImplementedError

    def joint_pos_spec(self) -> ActionSpec:
        """
        返回机器人关节位置控制的动作规范 (Spec)，使用 dm_env.specs.Array 描述数据的形状和类型
        """
        return Array(
            shape=(self.num_dofs(),),  # 形状为 (自由度数量,)
            dtype=np.float32,          # 数据类型为 float32
        )

    def joint_state_spec(self) -> ActionSpec:
        """
        返回机器人关节状态控制的动作规范，包含位置 (pos) 和速度 (vel) 两个部分
        """
        return dict(
            {
                "pos": Array(
                    shape=(self.num_dofs(),),
                    dtype=np.float32,
                ),
                "vel": Array(
                    shape=(self.num_dofs(),),
                    dtype=np.float32,
                ),
            }
        )

    def get_robot_info(self) -> Dict[str, Any]:
        """
        获取机器人的元数据信息，例如：kp、kd、关节限位、夹爪限位等
        """
        return {}

    def get_robot_type(self) -> RobotType:
        """
        获取机器人类型（默认为机械臂 ARM）
        """
        return RobotType.ARM