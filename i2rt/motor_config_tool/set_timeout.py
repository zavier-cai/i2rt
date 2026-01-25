import argparse
import time

from utils import RawCanInterface, get_special_message_response, save_to_memory, write_special_message

from i2rt.motor_drivers.dm_driver import ControlMode, DMSingleMotorCanInterface

# 设置命令行参数
args = argparse.ArgumentParser()
args.add_argument("--channel", type=str, default="can0")
args.add_argument("--timeout", action="store_true") # 是否启用超时
args.add_argument("--motor_id", type=int, default=-1) # 目标电机 ID

args = args.parse_args()
# 初始化 RawCanInterface
can_interface = RawCanInterface(
    channel=args.channel,
    bustype="socketcan",
)

if args.timeout:
    timeout = 8000
else:
    timeout = 0 # 禁用超时保护，重力补偿模式下会有危险  

motor_id = args.motor_id
# 如果未指定 ID，默认处理 1-7 号电机
if motor_id < 0:
    motor_ids = [1, 2, 3, 4, 5, 6, 7]
else:
    motor_ids = [motor_id]

# 遍历电机列表并配置超时参数
for motor_id in motor_ids:
    control_interface = DMSingleMotorCanInterface(
        channel=args.channel, bustype="socketcan", control_mode=ControlMode.MIT
    )
    # 关闭电机控制模式
    control_interface.motor_off(motor_id)
    print("#" * 30)
    print(f"processing motor {motor_id}, before removing timeout")
    # 在修改前读取当前寄存器设置
    for reg_name in ["id", "master_id", "timeout"]:
        info = get_special_message_response(can_interface, motor_id, reg_name)
        print(f"current setting: {reg_name} = {info}")
        time.sleep(0.1)

    # 写入新的超时设置
    write_special_message(can_interface, motor_id, "timeout", timeout)
    # 保存设置到 Flash
    print(save_to_memory(can_interface, motor_id, "timeout"))

    print("after removing timeout")
    # 修改后再次读取确认
    for reg_name in ["id", "master_id", "timeout"]:
        info = get_special_message_response(can_interface, motor_id, reg_name)
        print(f"current setting: {reg_name} = {info}")
        time.sleep(0.1)
    # 清空接收缓冲区
    for _ in range(4):
        can_interface.try_receive_message(motor_id)
    control_interface.close()
