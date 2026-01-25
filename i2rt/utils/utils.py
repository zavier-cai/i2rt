import logging
import time


class RateRecorder:
    """
    用于记录循环控制频率的工具类
    可以监控代码块的控制频率，并在频率低于设定阈值时抛出异常
    """
    def __init__(self, name: str | None = None, report_interval: float = 10, min_required_frequency: float | None = None):
        """
        初始化频率记录器
        :param report_interval: 报告速率的时间间隔（秒），即每隔多少秒打印一次频率信息
        :param min_required_frequency: 最低要求的频率（Hz），如果为 None，则不进行频率检查
        """
        self.report_interval = report_interval
        self.last_report_time = None
        self.iteration_count = 0
        self.name = name
        self.min_required_frequency = min_required_frequency

    def __enter__(self):
        # 支持上下文管理器协议 (with 语句)，进入时自动开始计时
        return self.start()

    def start(self) -> None:
        # 初始化计时变量和计数器
        self.last_report_time = time.time()
        self.iteration_count = 0
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        # 退出上下文管理器时，进行最后一次速率报告
        if self.last_report_time is not None:
            self._report_rate()

    def _report_rate(self) -> float:
        # 计算并打印每秒的迭代速率
        assert self.last_report_time is not None, "RateRecorder must be started before reporting."
        elapsed_time = time.time() - self.last_report_time
        # 计算频率：迭代次数 / 经过的时间
        rate = self.iteration_count / elapsed_time if elapsed_time > 0 else 0
        logging.info(f"{self.name} Total rate: {rate:.2f} iterations per second over {elapsed_time:.2f} seconds.")
        return rate

    def track(self) -> None:
        """
        此方法应在每次循环迭代中调用一次，它会追踪计数，并在每经过 `report_interval` 秒后报告速率
        """
        self.iteration_count += 1
        current_time = time.time()

        assert self.last_report_time is not None, "RateRecorder must be started before tracking."

        # 检查是否到了报告速率的时间
        if current_time - self.last_report_time >= self.report_interval:
            # 计算并报告自上次重置以来的总速率
            interval_rate = self._report_rate()

            # 如果设置了最低频率要求，进行检查
            if self.min_required_frequency is not None and interval_rate < self.min_required_frequency:
                # 如果实际频率低于最低要求，抛出运行时异常
                raise RuntimeError(
                    f"{self.name} frequency too low: {interval_rate:.2f} Hz "
                    f"(required: {self.min_required_frequency:.2f} Hz) over {self.report_interval:.1f}s interval"
                )

            # 重置计时器和计数器，准备下一个间隔的统计
            self.last_report_time = current_time
            self.iteration_count = 0

def override_log_level(level: int = logging.INFO) -> None:
    """
    强制重置并设置全局日志级别
    """
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    # 移除现有的所有日志处理器，防止重复日志
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    # 重新配置基础日志设置
    logging.basicConfig(level=level)