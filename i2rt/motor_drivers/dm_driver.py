import enum
import logging
import os
import struct
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Protocol, Tuple
from i2rt.motor_drivers.utils import MotorInfo, MotorConstants, FeedbackFrameInfo, MotorErrorCode, MotorType, uint_to_float, float_to_uint, MotorInfo, ReceiveMode
import can
import numpy as np
from i2rt.motor_drivers.can_interface import CanInterface

from i2rt.utils.utils import RateRecorder

log_level = os.getenv("LOGLEVEL", "ERROR").upper()

# 如果没有设置日志级别，则设置为WARNING
logging.basicConfig(level=log_level)


# 参数可以调整
CONTROL_FREQ = 250  # 控制频率
CONTROL_PERIOD = 1.0 / CONTROL_FREQ  # 控制周期 4ms

EXPECTED_CONTROL_PERIOD = 0.007  # 期望的控制周期阈值 (s)
REPORT_INTERVAL = 30.0  # 性能报告间隔 (s)


class ControlMode:
    """
    达妙电机控制模式定义类
    
    支持三种控制模式：MIT模式、位置速度模式、速度模式
    不同模式使用不同的CAN ID偏移量
    """
    MIT = "MIT"
    POS_VEL = "POS_VEL"
    VEL = "VEL"

    @classmethod
    def get_id_offset(cls, control_mode: str) -> int:
        """
        根据控制模式获取CAN ID偏移量
        """
        if control_mode == cls.MIT:
            return 0x000  # MIT模式无偏移
        elif control_mode == cls.POS_VEL:
            return 0x100  # 位置速度模式偏移0x100
        elif control_mode == cls.VEL:
            return 0x200  # 速度模式偏移0x200
        else:
            raise ValueError(f"Control mode '{control_mode}' not recognized.")


######### for passive encoder #########
@dataclass
class PassiveEncoderInfo:
    """
    被动编码器信息类，用于存储被动编码器（如旋钮、滑块等输入设备）的状态
    """
    id: int
    """设备ID (uint8)"""
    position: float
    """位置 (rad)"""
    velocity: float
    """速度 (rad/s)"""
    io_inputs: List[bool]
    """yam handle两个预留按钮的映射状态"""


class PassiveEncoderReader:
    """
    被动编码器读取器，用于通过CAN总线读取被动编码器的位置和速度信息
    """
    def __init__(self, can_interface: CanInterface, receive_mode: ReceiveMode = ReceiveMode.plus_one):
        """
        初始化被动编码器读取器
        Args:
            can_interface: CAN接口实例
            receive_mode: 接收模式，用于计算响应ID
        """
        self.can_interface = can_interface
        self.receive_mode = receive_mode

    def read_encoder(self, encoder_id: int) -> PassiveEncoderInfo:
        """
        读取编码器数据
        Args:
            encoder_id: 编码器ID
            
        Returns:
            PassiveEncoderInfo: 编码器状态信息
        """
        # 编码器触发消息为0x02
        data = [0xFF, 0x02]
        message = self.can_interface._send_message_get_response(
            encoder_id, encoder_id, data, expected_id=self.receive_mode.get_receive_id(0x50E), max_retry=15
        )
        pos, vel, button_state = self._parse_encoder_message(message)
        pos_range = [-0.7, 0.7]
        pos = np.clip(pos, pos_range[0], pos_range[1])
        # 将位置归一化到0-1范围
        delta = np.abs(0.0 - pos)
        pos = delta / 0.7
        result = PassiveEncoderInfo(id=encoder_id, position=pos, velocity=vel, io_inputs=button_state)
        return result

    def _parse_encoder_message(self, message: can.Message) -> PassiveEncoderInfo:
        """
        解析编码器CAN消息
        Args:
            message: CAN消息
            
        Returns:
            tuple: (位置rad, 速度rad/s, 按钮状态列表)
        """
        # 标准格式：设备ID(1字节) + 位置(2字节) + 速度(2字节) + 数字输入(1字节)
        struct_format = "!B h h B"
        device_id, position, velocity, digital_inputs = struct.unpack(struct_format, message.data)

        # 将位置和速度转换为弧度
        position_rad = position * 2 * np.pi / 4096
        velocity_rad = velocity * 2 * np.pi / 4096
        # 解析按钮状态
        button_state = [digital_inputs % 2, digital_inputs // 2]

        return position_rad, velocity_rad, button_state


class EncoderChain:
    """
    编码器链类，用于管理多个被动编码器，批量读取状态
    """
    def __init__(self, encoder_ids: List[int], encoder_interface: CanInterface):
        """
        初始化编码器链
        
        Args:
            encoder_ids: 编码器ID列表
            encoder_interface: CAN接口实例
        """
        self.encoder_ids = encoder_ids
        self.encoder_interface = encoder_interface

    def read_states(self) -> List[PassiveEncoderInfo]:
        """
        读取所有编码器状态
        
        Returns:
            List[PassiveEncoderInfo]: 所有编码器的状态列表
        """
        return [self.encoder_interface.read_encoder(encoder_id) for encoder_id in self.encoder_ids]


class DMSingleMotorCanInterface(CanInterface):
    """
    达妙单电机CAN接口类
    
    继承自CanInterface，提供达妙电机的专用控制功能，包括：
    - 电机使能/失能
    - MIT模式控制（位置、速度、力矩、Kp、Kd）
    - 速度模式控制
    - 错误清除
    - 零位保存
    """

    def __init__(
        self,
        control_mode: str = ControlMode.MIT, # mit模式
        channel: str = "PCAN_USBBUS1",
        bustype: str = "socketcan",
        bitrate: int = 1000000,
        receive_mode: ReceiveMode = ReceiveMode.p16,
        name: str = "default_can_DM_interface",
        use_buffered_reader: bool = False,
    ):
        """
        初始化达妙电机CAN接口
        Args:
            control_mode: 控制模式 (MIT/POS_VEL/VEL)
            channel: CAN通道名称
            bustype: CAN总线类型
            bitrate: 波特率
            receive_mode: 接收模式
            name: 接口名称
            use_buffered_reader: 是否使用缓冲读取器
        """
        super().__init__(
            channel, bustype, bitrate, receive_mode=receive_mode, name=name, use_buffered_reader=use_buffered_reader
        )
        self.control_mode = control_mode
        self.cmd_idoffset = ControlMode.get_id_offset(self.control_mode)
        self.receive_mode = receive_mode

    def _get_frame_id(self, motor_id: int) -> int:
        """
        计算控制帧ID，根据控制模式和电机ID计算实际的CAN帧ID
        """
        return self.cmd_idoffset + motor_id

    def motor_on(self, motor_id: int, motor_type: str) -> None:
        """
        使能电机，发送使能命令，如果电机有错误会先清除错误再使能
        Args:
            motor_id: 电机ID
            motor_type: 电机型号
            
        Returns:
            FeedbackFrameInfo: 电机状态反馈
        """
        current_level = logging.getLogger().getEffectiveLevel()
        logging.getLogger().setLevel(logging.ERROR)

        id = motor_id
        # 使能命令：7个0xFF + 0xFC
        data = [0xFF] * 7 + [0xFC]

        message = self._send_message_get_response(id, motor_id, data)

        # 检查电机状态
        motor_info = self.parse_recv_message(message, MotorType.DM4310, ignore_error=True)
        if int(motor_info.error_code, 16) != MotorErrorCode.normal:
            # 如果有错误，循环清除错误直到正常
            while int(motor_info.error_code, 16) != MotorErrorCode.normal:
                logging.info(f"motor {motor_id} error: {motor_info.error_message}")
                self.clean_error(motor_id=motor_id)
                self.try_receive_message()
                logging.info(f"motor {motor_id} error cleaned")
                # 重新使能
                message = self._send_message_get_response(id, motor_id, data)
                motor_info = self.parse_recv_message(message, motor_type, ignore_error=True)
        else:
            logging.info(f"motor {motor_id} is already on")
        logging.getLogger().setLevel(current_level)
        motor_info = self.parse_recv_message(message, motor_type)
        return motor_info

    def clean_error(self, motor_id: int) -> None:
        """
        清除电机错误，发送清除错误命令，连续发送3次以确保成功
        Args:
            motor_id: 电机ID
        """
        id = motor_id
        # 清除错误命令：7个0xFF + 0xFB
        data = [0xFF] * 7 + [0xFB]
        logging.info("clear error")
        message = can.Message(arbitration_id=motor_id, data=data, is_extended_id=False)
        for _ in range(3):
            try:
                self.bus.send(message)
            except Exception as e:
                logging.warning(e)
                logging.warning(
                    "\033[91m" + "CAN Error: Failed to communicate with motor over can bus. Retrying..." + "\033[0m"
                )

    def motor_off(self, motor_id: int) -> None:
        """
        失能电机
        Args:
            motor_id: 电机ID
        """
        id = self._get_frame_id(motor_id)
        # 失能命令：7个0xFF + 0xFD
        data = [0xFF] * 7 + [0xFD]
        message = self._send_message_get_response(id, motor_id, data)

    def save_zero_position(self, motor_id: int) -> None:
        """
        保存当前位置为零位，将电机当前位置设置为零点位置
        Args:
            motor_id: 电机ID
        """
        id = self._get_frame_id(motor_id)
        # 保存零位命令：7个0xFF + 0xFE
        data = [0xFF] * 7 + [0xFE]
        try:
            message = self._send_message_get_response(id, motor_id, data, 2)
        except AssertionError:
            pass
        # 检查零位设置是否成功
        current_state = self.set_control(id, MotorType.DM4310, 0, 0, 0, 0, 0)
        diff = abs(current_state.position)
        if diff < 0.01:
            logging.info(f"motor {motor_id} set zero position success, current position: {current_state.position}")

    def set_control(
        self,
        motor_id: int,
        motor_type: str,
        pos: float,
        vel: float,
        kp: float,
        kd: float,
        torque: float,
    ) -> FeedbackFrameInfo:
        """
        发送控制命令并获取电机状态，根据控制模式发送相应的控制命令：
        - MIT模式：发送位置、速度、Kp、Kd、力矩的混合命令
        - VEL模式：仅发送速度命令
        
        Args:
            motor_id: 电机ID
            motor_type: 电机型号（参考MotorType类）
            pos: 目标位置 (rad)
            vel: 目标速度 (rad/s)
            kp: 位置增益
            kd: 速度增益
            torque: 目标力矩 (Nm)
            
        Returns:
            FeedbackFrameInfo: 电机当前状态，包括ID、错误码、位置、速度、力矩、温度
        """
        frame_id = self._get_frame_id(motor_id)
        # 准备CAN消息数据（8字节）
        data = bytearray(8)
        
        if self.control_mode == ControlMode.MIT:
            # MIT模式数据打包
            const = MotorType.get_motor_constants(motor_type)

            # 将浮点数转换为无符号整数
            pos_tmp = float_to_uint(pos, const.POSITION_MIN, const.POSITION_MAX, 16)
            vel_tmp = float_to_uint(vel, const.VELOCITY_MIN, const.VELOCITY_MAX, 12)
            kp_tmp = float_to_uint(kp, const.KP_MIN, const.KP_MAX, 12)
            kd_tmp = float_to_uint(kd, const.KD_MIN, const.KD_MAX, 12)
            tor_tmp = float_to_uint(torque, const.TORQUE_MIN, const.TORQUE_MAX, 12)

            # 按MIT协议格式打包数据
            # "& 0xFF" 用于确保只保留最低8位
            data[0] = (pos_tmp >> 8) & 0xFF      # 位置高8位
            data[1] = pos_tmp & 0xFF             # 位置低8位
            data[2] = (vel_tmp >> 4) & 0xFF      # 速度高8位
            data[3] = ((vel_tmp & 0xF) << 4) | (kp_tmp >> 8)  # 速度低4位 + Kp高4位
            data[4] = kp_tmp & 0xFF              # Kp低8位
            data[5] = (kd_tmp >> 4) & 0xFF       # Kd高8位
            data[6] = ((kd_tmp & 0xF) << 4) | (tor_tmp >> 8)  # Kd低4位 + 力矩高4位
            data[7] = tor_tmp & 0xFF             # 力矩低8位
            
        elif self.control_mode == ControlMode.VEL:
            # 速度模式：只发送速度值（小端序浮点数）
            can_data = struct.pack("<f", vel)
            data[0:4] = can_data[0:4]

        # 发送CAN消息并等待响应
        message = self._send_message_get_response(frame_id, motor_id, data, max_retry=15)

        # 解析响应消息获取电机状态
        motor_info = self.parse_recv_message(message, motor_type)
        return motor_info

    def parse_recv_message(
        self, message: can.Message, motor_type: str, ignore_error: bool = False
    ) -> FeedbackFrameInfo:
        """
        解析接收到的电机反馈消息，从CAN消息中提取电机状态信息，包括错误码、位置、速度、力矩、温度
        Args:
            message: 接收到的CAN消息
            motor_type: 电机型号
            ignore_error: 是否忽略错误（不抛出异常）
            
        Returns:
            FeedbackFrameInfo: 电机当前状态
        """
        data = message.data
        # 提取错误码（数据第0字节的高4位）
        error_int = (data[0] & 0xF0) >> 4

        # 转换错误码为十六进制字符串
        error_hex = hex(error_int)
        error_message = MotorErrorCode.get_error_message(error_int)

        # 从响应ID反推电机ID
        motor_id_of_this_response = self.receive_mode.to_motor_id(message.arbitration_id)
        
        if error_hex != "0x1":  # 0x1为正常状态
            logging.warning(
                f"motor id: {motor_id_of_this_response}, error: {error_message} at {self.name} and channel {self.bus.channel_info}"
            )
            if not ignore_error:
                logging.error(
                    f"motor id: {motor_id_of_this_response}, error: {error_message} at {self.name} and channel {self.bus.channel_info}"
                )
                raise RuntimeError(
                    f"Motor error detected: motor id: {motor_id_of_this_response}, error: {error_message}"
                )
        
        # 解析位置（16位）、速度（12位）、力矩（12位）
        p_int = (data[1] << 8) | data[2]
        v_int = (data[3] << 4) | (data[4] >> 4)
        t_int = ((data[4] & 0xF) << 8) | data[5]
        temporature_mos = data[6]      # MOS管温度
        temperature_rotor = data[7]    # 转子温度

        # 将整数转换为实际物理量
        const = MotorType.get_motor_constants(motor_type)
        position = uint_to_float(p_int, const.POSITION_MIN, const.POSITION_MAX, 16)
        velocity = uint_to_float(v_int, const.VELOCITY_MIN, const.VELOCITY_MAX, 12)
        torque = uint_to_float(t_int, const.TORQUE_MIN, const.TORQUE_MAX, 12)
        temperature_mos = float(temporature_mos)
        temperature_rotor = float(temperature_rotor)

        return FeedbackFrameInfo(
            id=motor_id_of_this_response,
            error_code=error_hex,
            error_message=error_message,
            position=position,
            velocity=velocity,
            torque=torque,
            temperature_mos=temperature_mos,
            temperature_rotor=temperature_rotor,
        )


@dataclass
class MotorCmd:
    """
    电机控制命令类，封装单个电机的控制指令
    """
    type: str = "pos_vel_torque"  # 命令类型，PVT
    pos: float = 0.0              # 目标位置 (rad)
    vel: float = 0.0              # 目标速度 (rad/s)
    torque: float = 0.0           # 目标力矩 (Nm)
    kp: float = 0.0               # 位置增益
    kd: float = 0.0               # 速度增益


class MotorChain(Protocol):
    """
    电机链协议类，定义电机链的接口规范，用于管理多个电机的批量控制
    """

    def __len__(self) -> int:
        """获取电机链中的电机数量"""
        raise NotImplementedError

    def set_commands(
        self,
        torques: np.ndarray,
        pos: Optional[np.ndarray] = None,
        vel: Optional[np.ndarray] = None,
        kp: Optional[np.ndarray] = None,
        kd: Optional[np.ndarray] = None,
    ) -> List[MotorInfo]:
        """向电机链中的所有电机发送控制命令"""
        raise NotImplementedError


class DMChainCanInterface(MotorChain):
    """
    （单机械臂）达妙电机链CAN接口类，用于管理连接在同一CAN总线上的多个达妙电机：
    - 批量电机使能/失能
    - 后台控制循环（固定频率）
    - 位置累积计算（处理编码器溢出）
    - 坐标变换（电机编码器真实坐标 <-> URDF仿真坐标）
    - 同总线设备支持（如被动编码器）
    """
    
    def __init__(
        self,
        motor_list: List[Tuple[int, str]],
        motor_offset: np.ndarray,
        motor_direction: np.ndarray,
        channel: str = "PCAN_USBBUS1",
        bitrate: int = 1000000,
        start_thread: bool = True,
        motor_chain_name: str = "default_motor_chain",
        receive_mode: ReceiveMode = ReceiveMode.p16,
        control_mode: ControlMode = ControlMode.MIT, # mit模式
        get_same_bus_device_driver: Optional[Callable] = None,
        use_buffered_reader: bool = False,
    ):
        """
        初始化达妙电机链
        Args:
            motor_list: 电机列表，每项为(电机ID, 电机型号)的元组
            motor_offset: 电机零位偏移数组 (rad)
            motor_direction: 电机方向数组（1或-1）
            channel: CAN通道名称
            bitrate: 波特率
            start_thread: 是否启动后台控制线程
            motor_chain_name: 电机链名称（用于日志）
            receive_mode: 接收模式
            control_mode: 控制模式
            get_same_bus_device_driver: 同总线设备驱动获取函数
            use_buffered_reader: 是否使用缓冲读取器（不推荐）
        """
        assert not use_buffered_reader, (
            "buffered reader is not very stable, the latest encoder fix allows us to use the non-buffered reader"
        )
        assert len(motor_list) > 0
        assert len(motor_list) == len(motor_offset) == len(motor_direction), (
            f"len{len(motor_list)}, len{len(motor_offset)}, len{len(motor_direction)}"
        )
        self.motor_list = motor_list
        self.motor_offset = np.array(motor_offset)
        self.motor_direction = np.array(motor_direction)
        self.channel = channel
        logging.info(f"Channel: {channel}, Bitrate: {bitrate}")
        
        # 根据channel类型创建电机接口
        if "can" in channel:
            self.motor_interface = DMSingleMotorCanInterface(
                channel=channel,
                bustype="socketcan",
                receive_mode=receive_mode,
                name=motor_chain_name,
                control_mode=control_mode,
                use_buffered_reader=use_buffered_reader,
            )
        else:
            self.motor_interface = DMSingleMotorCanInterface(
                channel=channel,
                bitrate=bitrate,
                name=motor_chain_name,
                use_buffered_reader=use_buffered_reader,
            )
        
        # 状态相关变量
        self.state = None
        self.state_lock = threading.Lock()

        # 同总线设备相关
        self.same_bus_device_states = None
        self.same_bus_device_lock = threading.Lock()
        if get_same_bus_device_driver is not None:
            self.same_bus_device_driver = get_same_bus_device_driver(self.motor_interface)
        else:
            self.same_bus_device_driver = None

        # 初始化绝对位置和使能电机
        self.absolute_positions = None
        self._motor_on()
        
        # 初始化命令为当前力矩
        starting_command = []
        for motor_state in self.state:
            starting_command.append(MotorCmd(torque=motor_state.torque))
        logging.info(f"Initializing motorchain with starting command: {starting_command}")
        self.commands = starting_command
        self.command_lock = threading.Lock()

        # 启动后台控制线程
        self.start_thread_flag = start_thread
        if start_thread:
            self.start_thread()

    def __repr__(self) -> str:
        return f"DMChainCanInterface(channel={self.channel})"

    def _update_absolute_positions(self, motor_feedback: List[MotorInfo]) -> None:
        """
        更新绝对位置，处理编码器溢出问题，将周期性位置转换为连续的绝对位置
        Args:
            motor_feedback: 电机反馈列表
        """
        init_mode = False
        if self.absolute_positions is None:
            self.absolute_positions = np.zeros(len(self.motor_list))
            init_mode = True

        for idx, motor_info in enumerate(self.motor_list):
            motor_id, motor_type = motor_info
            const = MotorType.get_motor_constants(motor_type)
            position_min = const.POSITION_MIN
            position_max = const.POSITION_MAX
            position_range = position_max - position_min

            # 当前反馈位置
            current_position = motor_feedback[idx].position

            # 上一次的绝对位置
            previous_position = self.absolute_positions[idx]

            # 处理位置溢出（编码器回绕）
            delta_position = current_position - (previous_position % position_range)
            if delta_position > position_range / 2:  # 反向回绕
                delta_position -= position_range
            elif delta_position < -position_range / 2:  # 正向回绕
                delta_position += position_range

            if init_mode:
                self.absolute_positions[idx] = current_position
            else:
                self.absolute_positions[idx] += delta_position

    def __len__(self):
        """获取电机数量"""
        return len(self.motor_list)

    def _joint_position_real_to_sim(self, joint_position_real: float) -> float:
        """
        真实位置转仿真位置（批量），应用偏移和方向变换
        """
        return (joint_position_real - self.motor_offset) * self.motor_direction

    def _joint_position_real_to_sim_idx(self, joint_position_real: float, idx: int) -> float:
        """
        真实位置转仿真位置（单个电机）
        """
        return (joint_position_real - self.motor_offset[idx]) * self.motor_direction[idx]

    def _joint_position_sim_to_real_idx(self, joint_position_sim: float, idx: int) -> float:
        """
        仿真位置转真实位置（单个电机）
        """
        return joint_position_sim * self.motor_direction[idx] + self.motor_offset[idx]

    def _motor_on(self) -> None:
        """
        使能所有电机，清空接收缓冲区后依次使能每个电机
        """
        motor_feedback = []
        # 清空CAN接收缓冲区
        for _ in range(7):
            self.motor_interface.try_receive_message(timeout=0.001)
        # 依次使能每个电机
        for motor_id, motor_type in self.motor_list:
            logging.info(f"Turning on motor_id: {motor_id}, motor_type: {motor_type}")
            time.sleep(0.003)
            motor_feedback.append(self.motor_interface.motor_on(motor_id, motor_type))
        self._update_absolute_positions(motor_feedback)
        self.state = motor_feedback
        self.running = True
        logging.info("starting separate thread for control loop")

    def _motor_off(self) -> None:
        """
        失能所有电机，清空接收缓冲区后依次失能每个电机
        """
        # 清空CAN接收缓冲区
        for _ in range(7):
            self.motor_interface.try_receive_message(timeout=0.001)
        # 依次失能每个电机
        for motor_id, motor_type in self.motor_list:
            logging.info(f"Turning off motor_id: {motor_id}, motor_type: {motor_type}")
            time.sleep(0.003)
            self.motor_interface.motor_off(motor_id)
        logging.info("All motors disabled")

    def start_thread(self) -> None:
        """
        启动后台控制线程，重新使能电机并启动控制循环线程
        """
        # 对于启用了超时功能的电机，再次清除错误
        self._motor_on()
        thread = threading.Thread(target=self._set_torques_and_update_state)
        thread.start()
        time.sleep(0.1)
        # 等待第一次状态更新
        while self.state is None:
            time.sleep(0.1)
            logging.info("waiting for the first state")

    # 250hz控制循环
    def _set_torques_and_update_state(self) -> None:
        """
        控制循环主函数，以固定频率更新电机力矩和状态，如果控制周期超过阈值，会定期报告统计信息
        """
        last_step_time = time.time()
        step_time_exceed_count = 0  # 超时计数
        step_time_sum = 0.0         # 周期时间累计
        step_time_count = 0         # 周期计数
        report_start_time = time.time()
        
        with RateRecorder(name=self) as rate_recorder:
            while self.running:
                try:
                    # 维持控制频率
                    while time.time() - last_step_time < CONTROL_PERIOD - 0.001:
                        time.sleep(0.001)
                    curr_time = time.time()
                    step_time = curr_time - last_step_time
                    last_step_time = curr_time

                    # 统计控制周期
                    step_time_sum += step_time
                    step_time_count += 1
                    if step_time > EXPECTED_CONTROL_PERIOD:
                        step_time_exceed_count += 1

                    # 定期报告性能统计
                    if step_time_exceed_count > 0 and curr_time - report_start_time >= REPORT_INTERVAL:
                        mean_step_time = step_time_sum / step_time_count if step_time_count > 0 else 0.0
                        logging.info(
                            f"[{self} {REPORT_INTERVAL}s Report] step_time > {EXPECTED_CONTROL_PERIOD}s: {step_time_exceed_count} times, mean step_time: {mean_step_time:.6f} s"
                        )
                        step_time_exceed_count = 0
                        step_time_sum = 0.0
                        step_time_count = 0
                        report_start_time = curr_time

                    # 发送命令并更新状态
                    with self.command_lock:
                        motor_feedback = self._set_commands(self.commands)
                        # 检查是否有电机错误
                        errors = np.array([motor_feedback[i].error_code != "0x1" for i in range(len(motor_feedback))])
                        if np.any(errors):
                            self.running = False
                            logging.error(f"motor errors: {errors}")
                            raise Exception("motors have errors, stopping control loop")

                    # 更新状态
                    with self.state_lock:
                        self.state = motor_feedback
                        self._update_absolute_positions(motor_feedback)
                    
                    # 读取同总线设备状态（如被动编码器）
                    if self.same_bus_device_driver is not None:
                        time.sleep(0.001)
                        with self.same_bus_device_lock:
                            self.same_bus_device_states = self.same_bus_device_driver.read_states()
                    
                    time.sleep(0.0005)  # 必要的延时，确保锁能被释放
                    rate_recorder.track()
                    
                except Exception as e:
                    print(f"DM Error in control loop: {e}")
                    self.running = False
                    raise e

    def _set_commands(self, commands: List[MotorCmd]) -> List[MotorInfo]:
        """
        发送控制命令到所有电机
        """
        motor_feedback = []
        for idx, motor_info in enumerate(self.motor_list):
            motor_id, motor_type = motor_info
            # 应用方向变换
            torque = commands[idx].torque * self.motor_direction[idx]
            pos = self._joint_position_sim_to_real_idx(commands[idx].pos, idx)
            vel = commands[idx].vel * self.motor_direction[idx]
            kp = commands[idx].kp
            kd = commands[idx].kd
            
            try:
                fd_back = self.motor_interface.set_control(
                    motor_id=motor_id,
                    motor_type=motor_type,
                    pos=pos,
                    vel=vel,
                    kp=kp,
                    kd=kd,
                    torque=torque,
                )
            except Exception as e:
                logging.error(f"{idx}th motor at DMChainCanInterface {self} failed with info {motor_info}")
                raise e

            motor_feedback.append(fd_back)
        return motor_feedback

    def read_states(self, torques: Optional[np.ndarray] = None) -> List[MotorInfo]:
        """
        读取所有电机状态
        """
        motor_infos = []
        with self.state_lock:
            for idx in range(len(self.motor_list)):
                state = self.state[idx]
                motor_infos.append(
                    MotorInfo(
                        id=state.id,
                        error_code=state.error_code,
                        target_torque=torques[idx] if torques is not None else 0.0,
                        vel=state.velocity * self.motor_direction[idx],
                        eff=state.torque * self.motor_direction[idx],
                        pos=self._joint_position_real_to_sim_idx(self.absolute_positions[idx], idx),
                        temp_rotor=state.temperature_rotor,
                        temp_mos=state.temperature_mos,
                    )
                )
        return motor_infos

    def set_commands(
        self,
        torques: np.ndarray,
        pos: Optional[np.ndarray] = None,
        vel: Optional[np.ndarray] = None,
        kp: Optional[np.ndarray] = None,
        kd: Optional[np.ndarray] = None,
        get_state: bool = True,
    ) -> List[MotorInfo]:
        """
        设置电机控制命令，将命令写入命令缓冲区，由后台线程发送
        Args:
            torques: 力矩数组 (Nm)
            pos: 位置数组 (rad)，可选
            vel: 速度数组 (rad/s)，可选
            kp: 位置增益数组，可选
            kd: 速度增益数组，可选
            get_state: 是否返回当前状态
            
        Returns:
            List[MotorInfo]: 如果get_state=True，返回电机状态列表
        """
        command = []
        for idx in range(len(self.motor_list)):
            command.append(
                MotorCmd(
                    torque=torques[idx],
                    pos=pos[idx] if pos is not None else 0.0,
                    vel=vel[idx] if vel is not None else 0.0,
                    kp=kp[idx] if kp is not None else 0.0,
                    kd=kd[idx] if kd is not None else 0.0,
                )
            )
        with self.command_lock:
            self.commands = command
        if get_state:
            return self.read_states(torques=torques)

    def get_same_bus_device_states(self) -> Any:
        """
        获取同总线设备状态，返回同总线设备的状态（如被动编码器状态）
        """
        with self.same_bus_device_lock:
            return self.same_bus_device_states

    def close(self) -> None:
        """
        关闭电机链，停止后台控制循环并失能所有电机
        """
        self.running = False
        # 等待控制线程结束
        time.sleep(0.1)
        # 失能所有电机
        self._motor_off()


class MultiDMChainCanInterface(MotorChain):
    """
    （多机械臂）多电机链接口类，用于管理多个独立的CAN总线上的电机链，提供统一的控制接口
    """

    def __init__(
        self,
        interfaces: List[DMChainCanInterface],
    ):
        """
        初始化多电机链接口
        """
        self.interfaces = interfaces

    def __len__(self):
        """获取所有电机链的电机总数"""
        return sum([len(inter) for inter in self.interfaces])

    def set_commands(
        self,
        torques: np.ndarray,
        pos: Optional[np.ndarray] = None,
        vel: Optional[np.ndarray] = None,
        kp: Optional[np.ndarray] = None,
        kd: Optional[np.ndarray] = None,
    ) -> List[MotorInfo]:
        """
        向所有电机链发送控制命令，自动将命令数组分配到各个机械臂电机链
        Args:
            torques: 力矩数组
            pos: 位置数组，可选
            vel: 速度数组，可选
            kp: Kp数组，可选
            kd: Kd数组，可选
            
        Returns:
            List[MotorInfo]: 所有电机的状态列表
        """
        start_idx = 0
        motor_infos = []
        for inter in self.interfaces:
            inter_len = len(inter)
            end_idx = start_idx + inter_len
            # 切分命令数组
            inter_torques = torques[start_idx:end_idx]
            inter_pos = pos[start_idx:end_idx] if pos is not None else None
            inter_vel = vel[start_idx:end_idx] if vel is not None else None
            inter_kp = kp[start_idx:end_idx] if kp is not None else None
            inter_kd = kd[start_idx:end_idx] if kd is not None else None
            # 发送命令
            infos = inter.set_commands(inter_torques, inter_pos, inter_vel, inter_kp, inter_kd)
            motor_infos.extend(infos)
            start_idx = end_idx
        return motor_infos

    def close(self) -> None:
        """
        关闭所有电机链，停止后台控制循环并失能所有电机
        """
        for inter in self.interfaces:
            inter.close()


if __name__ == "__main__":
    # 测试代码：连接机械臂电机链并发送零力矩命令
    import argparse

    from i2rt.utils.utils import override_log_level

    override_log_level(level=logging.INFO)

    args = argparse.ArgumentParser()
    args.add_argument("--channel", type=str, default="can0")
    args.add_argument("--print_state", action="store_true")
    args.add_argument("--print_pos", action="store_true")

    args = args.parse_args()
    channel = args.channel
    motor_chain_name = "yam_real"
    # 7个DM4310电机，ID为1-7
    motor_list = [
        [0x01, "DM4310"],
        [0x02, "DM4310"],
        [0x03, "DM4310"],
        [0x04, "DM4310"],
        [0x05, "DM4310"],
        [0x06, "DM4310"],
        [0x07, "DM4310"],
    ]
    motor_offsets = [0] * len(motor_list)
    motor_directions = [1] * len(motor_list)
    motor_chain = DMChainCanInterface(
        motor_list,
        motor_offsets,
        motor_directions,
        channel,
        motor_chain_name,
        receive_mode=ReceiveMode.p16,
    )
    while True:
        # 发送零力矩命令，每个机械臂电机都发送零力矩命令
        motor_chain.set_commands(np.zeros(len(motor_list)))
        if args.print_state:
            print(motor_chain.read_states())
        if args.print_pos:
            print([state.pos for state in motor_chain.read_states()])
        time.sleep(0.1)
