"""
读取yam handle编码器的触发位置和预留按钮的映射状态
"""

import time
import sys
from i2rt.motor_drivers.dm_driver import CanInterface
from i2rt.robots.get_robot import get_encoder_chain
import argparse

# 初始化命令行参数解析器
parser = argparse.ArgumentParser()
# 添加 --channel 参数，允许用户指定 CAN 通道（例如 "can0" 或 "can1"），默认值为 "can0"
parser.add_argument("--channel", type=str, default="can0")
args = parser.parse_args()

# 初始化 CAN 接口
# use_buffered_reader=False 表示不使用缓冲读取，确保读取到的是最新的实时数据
can_interface = CanInterface(channel=args.channel, use_buffered_reader=False)

# 获取编码器链对象，用于与硬件上的编码器进行通信
encoder_chain = get_encoder_chain(can_interface)

# 进入主循环，持续读取和显示数据
while True:
    # 读取编码器链的当前状态
    # read_states() 返回一个列表，[0] 取出第一个设备的状态
    encoder_state = encoder_chain.read_states()[0]
    
    # 提取编码器的位置信息（通常是角度或计数值）
    encoder_positions = encoder_state.position
    # 提取编码器的 IO 输入状态（通常对应手柄上的按钮状态）
    encoder_button = encoder_state.io_inputs
    
    # 将状态打印到标准输出
    # \r (回车符) 会将光标移动到行首，从而覆盖上一行的内容，实现单行刷新效果，而不是刷屏
    sys.stdout.write(
        f"\rpos: {encoder_positions:.1f} button: {encoder_button}"
    )
    # 强制刷新缓冲区，确保内容立即显示在屏幕上
    sys.stdout.flush()

    # 睡眠 0.01 秒（10毫秒），防止循环运行过快占用过多 CPU 资源
    time.sleep(0.01)