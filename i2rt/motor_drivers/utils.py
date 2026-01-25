from dataclasses import dataclass
import numpy as np
import enum
from typing import List


def uint_to_float(x_int: int, x_min: float, x_max: float, bits: int) -> float:
    """
    将无符号整数转换为浮点数，用于将CAN总线传输的整数值转换为实际的物理量（如位置、速度、力矩等）
    """
    span = x_max - x_min  # 浮点数范围
    offset = x_min  # 偏移量
    return (x_int * span / ((1 << bits) - 1)) + offset


def float_to_uint(x: float, x_min: float, x_max: float, bits: int) -> int:
    """
    将浮点数转换为无符号整数，用于将物理量转换为CAN总线传输的整数值
    """
    span = x_max - x_min  # 浮点数范围
    offset = x_min  # 偏移量
    # 限制输入值在有效范围内
    x = min(x, x_max)
    x = max(x, x_min)
    return int((x - offset) * ((1 << bits) - 1) / span)


@dataclass
class MotorConstants:
    """
    电机常量配置类
    
    定义电机的各项参数限制，包括位置、速度、力矩、电流和控制增益的范围
    不同型号的电机有不同的参数限制，可通过MotorType.get_motor_constants()获取
    """
    # 位置限制 (rad)
    POSITION_MAX: float = 12.5
    POSITION_MIN: float = -12.5

    # 速度限制 (rad/s)
    VELOCITY_MAX: float = 45
    VELOCITY_MIN: float = -45

    # 力矩限制 (Nm)
    TORQUE_MAX: float = 54
    TORQUE_MIN: float = -54

    ####### 以下参数可能用于其他电机型号 #######
    # 电流限制（归一化值）
    CURRENT_MAX: float = 1.0
    CURRENT_MIN: float = -1.0
    KT: float = 1.0  # 力矩常数（Nm/A）
    ##############################

    # 位置增益Kp限制
    KP_MAX: float = 500.0
    KP_MIN: float = 0.0
    
    # 速度增益Kd限制
    KD_MAX: float = 5.0
    KD_MIN: float = 0.0


@dataclass
class MotorInfo:
    """
    电机信息类
    
    用于存储电机的实时状态信息，包括位置、速度、力矩、温度等
    
    Args:
        id (int): 电机ID
        error_code (int): 错误码
        target_torque (int): 目标力矩值 (Nm)
        vel (float): 电机速度 (rad/s)
        eff (float): 电机电流/力矩
        pos (float): 编码器位置值 (rad)
        voltage (float): 电机电压 (V)
        temp_mos (float): MOS管温度 (°C)
        temp_rotor (float): 转子温度 (°C)
    """
    id: int                    # 电机ID
    error_code: int            # 错误码
    target_torque: int = 0     # 目标力矩
    vel: float = 0.0           # 速度
    eff: float = 0             # 电流/力矩
    pos: float = 0             # 位置
    voltage: float = -1        # 电压（-1表示未读取）
    temp_mos: float = -1       # MOS管温度（-1表示未读取）
    temp_rotor: float = -1     # 转子温度（-1表示未读取）


@dataclass
class FeedbackFrameInfo:
    """
    反馈帧信息类，用于存储从CAN总线接收到的电机反馈数据帧解析后的信息
    """
    id: int                    # 电机ID
    error_code: int            # 错误码
    error_message: str         # 错误信息描述
    position: float            # 位置（弧度）
    velocity: float            # 速度 (rad/s)
    torque: float              # 力矩 (Nm)
    temperature_mos: float     # MOS管温度 (°C)
    temperature_rotor: float   # 转子温度 (°C)


@dataclass
class EncoderInfo:
    """
    编码器信息类，用于存储电机编码器的原始值和处理后的值
    """
    encoder = -1         # 处理后的编码器值
    encoder_raw = -1     # 原始编码器值
    encoder_offset = -1  # 编码器零点偏移


class MotorErrorCode:
    """
    电机错误码定义类，定义了达妙电机的各种错误状态码及其含义
    """
    # 错误码定义
    disabled = 0x0                  # 禁用状态
    normal = 0x1                    # 正常状态
    over_voltage = 0x8              # 过压
    under_voltage = 0x9             # 欠压
    over_current = 0xA              # 过流
    mosfet_over_temperature = 0xB   # MOS管过温
    motor_over_temperature = 0xC    # 电机过温
    loss_communication = 0xD        # 通信丢失
    overload = 0xE                  # 过载

    # 错误码到错误信息的映射字典
    motor_error_code_dict = {
        normal: "normal",                              # 正常
        disabled: "disabled",                          # 禁用
        over_voltage: "over voltage",                  # 过压
        under_voltage: "under voltage",                # 欠压
        over_current: "over current",                  # 过流
        mosfet_over_temperature: "mosfet over temperature",  # MOS过温
        motor_over_temperature: "motor over temperature",    # 电机过温
        loss_communication: "loss communication",      # 通信丢失
        overload: "overload",                          # 过载
    }
    # 将键转换为十进制整数
    motor_error_code_dict = {int(k): v for k, v in motor_error_code_dict.items()}

    @classmethod
    def get_error_message(cls, error_code: int) -> str:
        """
        根据错误码获取错误信息
        """
        return cls.motor_error_code_dict.get(int(error_code), f"Unknown error code: {error_code}")


class MotorType:
    """
    电机型号定义类，定义了支持的达妙电机型号及其对应的参数配置
    """

    DM8009 = "DM8009"
    DM4310 = "DM4310"
    DM4310V = "DM4310V" 
    DM4340 = "DM4340"
    DMH6215 = "DMH6215"
    DMH6215MIT = "DMH6215MIT"
    DM3507 = "DM3507"
    DM_FLOW_WHEEL = "DM_FLOW_WHEEL"

    @classmethod
    def get_motor_constants(cls, motor_type: str) -> MotorConstants:
        """
        根据电机型号获取电机常量配置
        """
        if motor_type == cls.DM8009:
            return MotorConstants(
                POSITION_MAX=12.5,
                POSITION_MIN=-12.5,
                VELOCITY_MAX=45,
                VELOCITY_MIN=-45,
                TORQUE_MAX=54,
                TORQUE_MIN=-54,
            )
        elif motor_type == cls.DM4310:
            return MotorConstants(
                POSITION_MAX=12.5,
                POSITION_MIN=-12.5,
                VELOCITY_MAX=30,
                VELOCITY_MIN=-30,
                TORQUE_MAX=10,
                TORQUE_MIN=-10,
                # max kp 500
                # max kd 5
            )
        elif motor_type in [cls.DM4310V, cls.DM_FLOW_WHEEL, cls.DMH6215]:
            return MotorConstants(
                POSITION_MAX=3.1415926,
                POSITION_MIN=-3.1415926,
                VELOCITY_MAX=30,
                VELOCITY_MIN=-30,
                TORQUE_MAX=10,
                TORQUE_MIN=-10,
            )
        elif motor_type == cls.DM4340:
            return MotorConstants(
                POSITION_MAX=12.5,
                POSITION_MIN=-12.5,
                VELOCITY_MAX=10,
                VELOCITY_MIN=-10,
                TORQUE_MAX=28,
                TORQUE_MIN=-28,
                # max kp 500
                # max kd 5
            )
        elif motor_type == cls.DMH6215MIT:
            return MotorConstants(
                POSITION_MAX=12.5,
                POSITION_MIN=-12.5,
                VELOCITY_MAX=45,
                VELOCITY_MIN=-45,
                TORQUE_MAX=10,
                TORQUE_MIN=-10,
            )
        elif motor_type == cls.DM3507:
            return MotorConstants(
                POSITION_MAX=12.5,
                POSITION_MIN=-12.5,
                VELOCITY_MAX=50,
                VELOCITY_MIN=-50,
                TORQUE_MAX=5,
                TORQUE_MIN=-5,
            )
        else:
            raise ValueError(f"Motor type '{motor_type}' not recognized.")


class AutoNameEnum(enum.Enum):
    """
    自动命名枚举基类，继承此类的枚举会自动使用成员名称作为其值
    """
    def _generate_next_value_(name: str, start: int, count: int, last_values: List[str]) -> str:
        return name


class ReceiveMode(AutoNameEnum):
    """
    CAN消息接收模式枚举，定义了电机响应消息ID的计算方式，不同控制模式使用不同的receive_id计算方式
    """
    p16 = enum.auto()
    same = enum.auto()
    zero = enum.auto()
    plus_one = enum.auto()

    def get_receive_id(self, motor_id: int) -> int:
        """
        根据电机ID计算期望的响应消息ID
        """
        if self == ReceiveMode.p16: # master id
            return motor_id + 16
        elif self == ReceiveMode.same:
            return motor_id
        elif self == ReceiveMode.zero:
            return 0
        elif self == ReceiveMode.plus_one:
            return motor_id + 1
        else:
            raise NotImplementedError(f"receive_mode: {self} not recognized")

    def to_motor_id(self, receive_id: int) -> int:
        """
        根据响应消息ID反推电机ID
        """
        if self == ReceiveMode.p16:
            return receive_id - 16
        elif self == ReceiveMode.same:
            return receive_id
        elif self == ReceiveMode.zero:
            return 0
        else:
            raise NotImplementedError(f"receive_mode: {self} not recognized")
