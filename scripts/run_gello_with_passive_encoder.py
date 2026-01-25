import time

from i2rt.motor_drivers.dm_driver import (
    CanInterface,
    DMChainCanInterface,
    EncoderChain,
    MotorType,
    PassiveEncoderReader,
    ReceiveMode,
)

motor_list = [
    [0x01, MotorType.DM4310],
    [0x02, MotorType.DM4310],
    [0x03, MotorType.DM4310],
    [0x04, MotorType.DM4310],
    [0x05, MotorType.DM3507],
    [0x06, MotorType.DM3507],
    [0x07, MotorType.DM3507],
]

# 定义每个电机的零位偏移量（单位通常是弧度）
motor_offset = [0, 0, 0, 0, 0, 0, 0]
# 定义每个电机的旋转方向
# 1 表示正向，-1 表示反向（用于修正硬件安装导致的旋转方向差异）
motor_direction = [1, -1, 1, -1, 1, 1, 1]

channel = "can0"


def get_encoder_chain(can_interface: CanInterface) -> None:
    """
    回调函数：用于初始化并获取挂载在同一 CAN 总线上的编码器链对象，常用于读取示教手柄或其他外部编码器的数据
    """
    # 初始化被动编码器读取器
    passive_encoder_reader = PassiveEncoderReader(can_interface)
    # 创建编码器链，监听 CAN ID 为 0x50E 的设备
    return EncoderChain([0x50E], passive_encoder_reader)


# 初始化达妙电机链 CAN 接口
motor_chain = DMChainCanInterface(
    motor_list,
    motor_offset,
    motor_direction,
    channel,
    motor_chain_name = "yam_real",       # 赋予该电机链一个名称
    receive_mode = ReceiveMode.p16,      # master id
    start_thread = True,                 # 启动后台线程进行 CAN 通信，提高实时性
    get_same_bus_device_driver = get_encoder_chain, # 传入回调函数，让驱动同时也管理同一总线上的编码器
    use_buffered_reader=True,          # 使用缓冲读取器，防止数据丢包
)


# 主循环：持续读取并打印状态
while True:
    # 读取所有电机的当前状态（位置、速度、力矩、温度等）
    motor_states = motor_chain.read_states()
    
    # 读取同一总线上其他设备（这里指编码器/示教手柄）的状态
    encoder_states = motor_chain.get_same_bus_device_states()
    
    # 打印状态信息到控制台
    print(motor_states)
    print(encoder_states)
    
    # 暂停 0.1 秒，控制循环频率约为 10Hz
    time.sleep(0.1)