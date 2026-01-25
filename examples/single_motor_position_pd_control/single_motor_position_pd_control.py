import argparse
import time
import curses
import numpy as np
from i2rt.motor_drivers.dm_driver import DMChainCanInterface
from i2rt.motor_drivers.utils import ReceiveMode

def main(stdscr):
    # 解析命令行参数
    parser = argparse.ArgumentParser()
    parser.add_argument("--channel", type=str, default="can0")  # CAN 通道
    parser.add_argument("--motor_id", type=int, default=1)  # 电机 ID
    parser.add_argument("--motor_type", type=str, default="DM4340")  # 电机型号
    parser.add_argument("--kp", type=float, default=80.0)  # 位置增益
    parser.add_argument("--kd", type=float, default=3.0)  # 速度增益
    # parser.add_argument("--can_receive_mode", type=str, default="ReceiveMode.p16")  # CAN 接收模式
    parser.add_argument("--rate_hz", type=float, default=200.0)  # 控制循环频率
    parser.add_argument("--step", type=float, default=0.01)      # 每次按键的步长（弧度）
    args = parser.parse_args()

    # 初始化电机链
    motor_list = [[args.motor_id, args.motor_type]]
    motor_directions = [1]
    motor_chain = DMChainCanInterface(motor_list, [0], motor_directions, channel=args.channel, receive_mode=ReceiveMode.p16)

    # 读取当前位置并将其作为初始目标
    motor_states = motor_chain.read_states()
    current_pos = motor_states[0].pos
    target_pos = float(current_pos)

    # 设置 curses 终端界面
    curses.curs_set(0)  # 隐藏光标
    stdscr.nodelay(True)  # 非阻塞输入
    stdscr.timeout(0)

    dt = 1.0 / args.rate_hz
    step = float(args.step)
    running = True
    last_print = 0.0

    try:
        while running:
            t0 = time.monotonic()

            # Non-blocking key read
            # 非阻塞读取键盘输入
            key = stdscr.getch()
            if key != -1:
                if key in (curses.KEY_RIGHT, ord('l')):   # → / 'l' 向右移动
                    target_pos += step
                elif key in (curses.KEY_LEFT, ord('h')):  # ← / 'h' 向左移动
                    target_pos -= step
                elif key in (curses.KEY_UP, ord('k')):    # ↑ / 'k' : increase step 增大步长
                    step *= 1.25 # 1.25倍增长，不要超过10次
                elif key in (curses.KEY_DOWN, ord('j')):  # ↓ / 'j' : decrease step 减小步长
                    step = max(step / 1.25, 1e-4)
                elif key == ord('r'):                     # reset target to current 重置目标为当前位置
                    motor_states = motor_chain.read_states()
                    target_pos = float(motor_states[0].pos)
                elif key == ord(' '):                     # hold (no-op) 保持（无操作）
                    pass
                elif key in (ord('q'), 27):               # 'q' or ESC 退出
                    running = False

            # Send PD command: pos=target_pos, vel_ff=0, kp/kd from args
            motor_chain.set_commands(
                np.array([0.0]),                 # velocity feedforward or torque_ff (keep 0.0 per your API) 速度前馈或力矩前馈
                np.array([target_pos]),          # position target 目标位置
                np.array([0.0]),                 # torque/effort ff (0.0) 力矩前馈
                np.array([args.kp]),  # 位置增益
                np.array([args.kd]),  # 速度增益
            )

            # # Periodic status
            # now = time.monotonic()
            # if now - last_print > 0.1:
            #     motor_states = motor_chain.read_states()
            #     pos = float(motor_states[0].pos)
            #     stdscr.erase()
            #     stdscr.addstr(0, 0, "Arrow-key PD teleop (q to quit)")
            #     stdscr.addstr(1, 0, f"Current pos: {pos:+.5f} rad")
            #     stdscr.addstr(2, 0, f"Target  pos: {target_pos:+.5f} rad")
            #     stdscr.addstr(3, 0, f"Step size : {step:.5f} rad   (↑ bigger / ↓ smaller)")
            #     stdscr.addstr(4, 0, f"KP={args.kp:.2f}  KD={args.kd:.2f}")
            #     stdscr.addstr(6, 0, "Controls: ←/→ move • r reset-to-current • SPACE hold • q quit")
            #     stdscr.refresh()
            #     last_print = now

            # 定期更新状态显示
            now = time.monotonic()
            if now - last_print > 0.1:
                motor_states = motor_chain.read_states()
                state = motor_states[0]  # 因为此脚本只有一个电机
                pos = float(state.pos)
                vel = float(state.vel)
                torque = float(state.eff)
                temp_rotor = state.temp_rotor
                temp_mos = state.temp_mos
                err = state.error_code

                # 清空屏幕并显示状态信息
                stdscr.erase()
                stdscr.addstr(0, 0, "Arrow-key PD teleop (q to quit)")
                stdscr.addstr(1, 0, f"Current pos : {pos:+.5f} rad")
                stdscr.addstr(2, 0, f"Target  pos : {target_pos:+.5f} rad")
                stdscr.addstr(3, 0, f"Velocity    : {vel:+.5f} rad/s")
                stdscr.addstr(4, 0, f"Torque      : {torque:+.5f} Nm (or driver units)")
                stdscr.addstr(5, 0, f"Temp rotor  : {temp_rotor:.1f} °C   Temp MOS: {temp_mos:.1f} °C")
                stdscr.addstr(6, 0, f"Error code  : {err}")
                stdscr.addstr(8, 0, f"Step size   : {step:.5f} rad   (↑ bigger / ↓ smaller)")
                stdscr.addstr(9, 0, f"KP={args.kp:.2f}  KD={args.kd:.2f}")
                stdscr.addstr(11, 0, "Controls: ←/→ move • r reset-to-current • SPACE hold • q quit")
                stdscr.refresh()
                last_print = now



            # 休眠以维持循环频率
            elapsed = time.monotonic() - t0
            if elapsed < dt:
                time.sleep(dt - elapsed)
    finally:
        # 发送最终的保持当前位置命令以确保安全
        try:
            motor_states = motor_chain.read_states()
            hold_pos = float(motor_states[0].pos)
            motor_chain.set_commands(
                np.array([0.0]),
                np.array([hold_pos]),
                np.array([0.0]),
                np.array([args.kp]),
                np.array([args.kd]),
            )
        except Exception:
            pass

if __name__ == "__main__":
    curses.wrapper(main)
