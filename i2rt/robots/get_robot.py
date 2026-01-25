import logging
import time
from functools import partial

import numpy as np

from i2rt.motor_drivers.dm_driver import (
    CanInterface,
    DMChainCanInterface,
    EncoderChain,
    PassiveEncoderReader,
    ReceiveMode,
)
from i2rt.robots.motor_chain_robot import MotorChainRobot
from i2rt.robots.utils import GripperType


def get_encoder_chain(can_interface: CanInterface) -> EncoderChain:
    """
    获取编码器链对象，用于读取示教手柄等外部编码器数据
    """
    passive_encoder_reader = PassiveEncoderReader(can_interface)
    # 0x50E 是示教手柄或其他被动编码器的 CAN ID
    return EncoderChain([0x50E], passive_encoder_reader)


def get_yam_robot(
    channel: str = "can0",
    gripper_type: GripperType = GripperType.LINEAR_4310,
    zero_gravity_mode: bool = True,
) -> MotorChainRobot:
    """
    工厂函数：用于初始化并返回一个 YAM 机器人实例
    
    Args:
        channel: CAN 总线通道名称，默认为 "can0"
        gripper_type: 夹爪类型枚举，默认为直线 4310 夹爪
        zero_gravity_mode: 是否在初始化时开启零重力补偿模式
    """
    
    # 根据夹爪类型判断是否包含夹爪或示教手柄
    with_gripper = True
    with_teaching_handle = False
    if gripper_type == GripperType.YAM_TEACHING_HANDLE:
        with_gripper = False
        with_teaching_handle = True
    if gripper_type == GripperType.NO_GRIPPER:
        with_gripper = False
        with_teaching_handle = False

    # 获取对应夹爪的 XML 模型文件路径
    model_path = gripper_type.get_xml_path()
    
    # 定义机械臂本体的电机列表 [CAN_ID, 型号]
    motor_list = [
        [0x01, "DM4340"],
        [0x02, "DM4340"],
        [0x03, "DM4340"],
        [0x04, "DM4310"],
        [0x05, "DM4310"],
        [0x06, "DM4310"],
    ]
    # 初始化电机零位偏移量
    motor_offsets = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    
    # 定义关节物理限位 [min, max] (单位：弧度)
    joint_limits = np.array([[-2.617, 3.13], [0, 3.65], [0.0, 3.13], [-1.57, 1.57], [-1.57, 1.57], [-2.09, 2.09]])
    # 给限位增加一点安全缓冲 (Buffer)，防止软限位过于极限
    joint_limits[:,0] += -0.15 
    joint_limits[:,1] += 0.15

    # 定义电机旋转方向 (1 或 -1)
    motor_directions = [1, 1, 1, 1, 1, 1]
    
    # 需要调节
    kp = np.array([80, 80, 80, 40, 10, 10])
    kd = np.array([5, 5, 5, 1.5, 1.5, 1.5])
    
    # 如果配置了夹爪，将夹爪电机添加到配置列表中
    if with_gripper:
        motor_type = gripper_type.get_motor_type()
        # 从 GripperType 枚举中获取该夹爪的 Kp、Kd 参数
        gripper_kp, gripper_kd = gripper_type.get_motor_kp_kd()
        assert motor_type != ""
        logging.info(
            f"adding gripper motor with type: {motor_type}, gripper_kp: {gripper_kp}, gripper_kd: {gripper_kd}"
        )
        # 夹爪电机 ID 设为 0x07
        motor_list.append([0x07, motor_type])
        motor_offsets.append(0.0)
        motor_directions.append(1)
        # 将夹爪的 Kp、Kd 参数拼接到总参数数组中
        kp = np.concatenate([kp, np.array([gripper_kp])])
        kd = np.concatenate([kd, np.array([gripper_kd])])

    # 第一次初始化 CAN 接口：仅用于读取当前电机状态
    motor_chain = DMChainCanInterface(
        motor_list,       # 电机列表   
        motor_offsets,    # 电机零位偏移量
        motor_directions, # 电机旋转方向
        channel,
        motor_chain_name="yam_real",
        receive_mode=ReceiveMode.p16, # 使用 16 位精度接收数据
        start_thread=False, # 不启动后台收发线程，只读一次
    )
    motor_states = motor_chain.read_states()
    print(f"motor_states: {motor_states}")
    motor_chain.close() # 读取完毕后立即关闭，准备重新初始化

    current_pos = [m.pos for m in motor_states]
    logging.info(f"current_pos: {current_pos}")

    # --- 零位偏移自动调整逻辑 ---
    # 由于电机可能是多圈绝对值，这里根据当前位置将偏移量调整到 [-pi, pi] 附近
    # 避免上电时关节角度数值过大（例如显示为 2*pi + 0.1 而不是 0.1）
    for idx, motor_state in enumerate(motor_states):
        motor_position = motor_state.pos
        # 如果位置小于 -pi，说明转了一圈以上，调整 offset
        if motor_position < -np.pi:
            logging.info(f"motor {idx} is at {motor_position}, adding {2 * np.pi}")
            extra_offset = -2 * np.pi
        # 如果位置大于 pi，说明正向转了一圈以上
        elif motor_position > np.pi:
            logging.info(f"motor {idx} is at {motor_position}, subtracting {2 * np.pi}")
            extra_offset = +2 * np.pi
        else:
            extra_offset = 0.0
        motor_offsets[idx] += extra_offset

    time.sleep(0.5)
    logging.info(f"adjusted motor_offsets: {motor_offsets}")

    # 第二次初始化 CAN 接口：使用调整后的 Offset 正式启动
    motor_chain = DMChainCanInterface(
        motor_list,
        motor_offsets,
        motor_directions,
        channel,
        motor_chain_name="yam_real",
        receive_mode=ReceiveMode.p16,
        # 如果有示教手柄，挂载同一个总线上的编码器驱动
        get_same_bus_device_driver=get_encoder_chain if with_teaching_handle else None,
        use_buffered_reader=False,
    )
    motor_states = motor_chain.read_states()
    logging.info(f"YAM initial motor_states: {motor_states}")
    
    # 使用偏函数 (partial) 预填充 Robot 类的通用参数
    get_robot = partial(
        MotorChainRobot,
        motor_chain=motor_chain,
        xml_path=model_path,
        use_gravity_comp=True,   # 启用重力补偿
        gravity_comp_factor=1.0, # 摩擦补偿系数，可以调节
        joint_limits=joint_limits,
        kp=kp,
        kd=kd,
        zero_gravity_mode=zero_gravity_mode,
    )

    # 增加夹爪
    if with_gripper:
        return get_robot(
            gripper_index=6, # 夹爪电机在列表中的索引（第7个电机）
            gripper_limits=gripper_type.get_gripper_limits(),
            enable_gripper_calibration=gripper_type.get_gripper_needs_calibration(),
            gripper_type=gripper_type,
            limit_gripper_force=50.0, # 限制夹爪最大力，urdf是114N
        )
    else:
        return get_robot() # 返回最终构建的 Robot 对象


if __name__ == "__main__":
    robot = get_yam_robot(channel="can0", gripper_type=GripperType.LINEAR_4310)
    while True:
        time.sleep(1)
        print(robot.get_observations())