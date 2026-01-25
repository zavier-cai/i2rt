import can
import time
from typing import List, Optional
import logging
from i2rt.motor_drivers.utils import ReceiveMode



# 本模块提供了CAN总线通信的封装，用于与电机驱动器进行通信，支持同步和异步（缓冲读取）两种消息接收模式
class CanInterface:
    """
    该类封装了python-can库，提供了发送和接收CAN消息的功能
    支持使用BufferedReader进行异步消息处理
    """
    
    def __init__(
        self,
        channel: str = "PCAN_USBBUS1",
        bustype: str = "socketcan",
        bitrate: int = 1000000,
        name: str = "default_can_interface",
        receive_mode: ReceiveMode = ReceiveMode.p16,
        use_buffered_reader: bool = False,
    ):
        """
        初始化CAN接口

        Args:
            channel (str): CAN通道名称，默认为"PCAN_USBBUS1"，实际使用can0等
            bustype (str): CAN总线类型，默认为"socketcan"（Linux系统使用socketcan）
            bitrate (int): 波特率，默认为1000000（1Mbps）
            name (str): 接口名称，用于日志标识
            receive_mode (ReceiveMode): 接收模式，用于计算期望的响应ID
            use_buffered_reader (bool): 是否使用缓冲读取器进行异步消息处理
        """
        # 创建CAN总线实例
        self.bus = can.interface.Bus(bustype=bustype, channel=channel, bitrate=bitrate)
        # 保存总线状态
        self.busstate = self.bus.state
        self.name = name
        self.receive_mode = receive_mode
        self.use_buffered_reader = use_buffered_reader
        logging.info(f"Can interface {self.name} use_buffered_reader: {use_buffered_reader}")
        
        if use_buffered_reader:
            # 初始化BufferedReader用于异步消息处理
            # BufferedReader会在后台线程中接收消息并缓存
            self.buffered_reader = can.BufferedReader()
            # Notifier负责监听CAN总线并将消息分发给监听器
            self.notifier = can.Notifier(self.bus, [self.buffered_reader])

    def close(self) -> None:
        """
        关闭CAN总线连接
        
        释放CAN总线资源，如果使用了缓冲读取器，需要先停止通知器
        """
        if self.use_buffered_reader:
            # 停止后台消息监听
            self.notifier.stop()
        # 关闭CAN总线
        self.bus.shutdown()

    def _send_message_get_response(
        self, id: int, motor_id: int, data: List[int], max_retry: int = 5, expected_id: Optional[int] = None
    ) -> can.Message:
        """
        发送CAN消息并等待响应
        
        发送消息后会等待电机的响应，如果响应ID匹配则返回响应消息
        支持重试机制，最多重试max_retry次
        
        Args:
            id (int): 消息的仲裁ID（即目标电机的CAN ID）
            motor_id (int): 电机ID，用于计算期望的响应ID
            data (List[int]): 消息的数据载荷（最多8字节）
            max_retry (int): 最大重试次数，默认为5次
            expected_id (Optional[int]): 期望的响应ID，如果为None则根据receive_mode计算
            
        Returns:
            can.Message: 接收到的响应消息
            
        Raises:
            AssertionError: 如果在最大重试次数内未能成功通信
        """
        # 构造CAN消息，使用标准帧（11位ID）
        message = can.Message(arbitration_id=id, data=data, is_extended_id=False)
        
        for _ in range(max_retry):
            try:
                # 发送消息
                self.bus.send(message)
                # 等待响应，超时时间为200ms
                response = self._receive_message(motor_id, timeout=0.2)

                # 如果未指定期望ID，则根据接收模式计算
                if expected_id is None:
                    expected_id = self.receive_mode.get_receive_id(motor_id)
                    
                # 检查响应ID是否匹配
                if response and (expected_id == response.arbitration_id):
                    return response
                    
                # 尝试接收可能残留在总线上的消息
                self.try_receive_message(id)
                
            except (can.CanError, AssertionError) as e:
                # CAN通信错误，记录警告日志
                logging.warning(e)
                logging.warning(
                    "\033[91m"  # 红色文本
                    + f"CAN Error {self.name}: Failed to communicate with motor {id} over can bus. Retrying..."
                    + "\033[0m"  # 重置颜色
                )
            # 短暂等待后重试
            time.sleep(0.001)
            
        # 超过最大重试次数，抛出异常
        raise AssertionError(
            f"fail to communicate with the motor {id} on {self.name} at can channel {self.bus.channel_info}"
        )

    def try_receive_message(self, motor_id: Optional[int] = None, timeout: float = 0.009) -> Optional[can.Message]:
        """
        尝试接收CAN消息（不抛出异常）
        
        这是_receive_message的安全封装，用于清理总线上可能残留的消息，
        或者在不确定是否有响应时尝试接收
        
        Args:
            motor_id (Optional[int]): 电机ID，用于日志记录
            timeout (float): 等待超时时间（秒），默认为9ms
            
        Returns:
            Optional[can.Message]: 接收到的消息，如果超时则返回None
        """
        try:
            return self._receive_message(motor_id, timeout, supress_warning=True)
        except AssertionError:
            return None

    def _receive_message(
        self, motor_id: Optional[int] = None, timeout: float = 0.009, supress_warning: bool = False
    ) -> Optional[can.Message]:
        """
        从CAN总线接收消息
        
        在指定的超时时间内等待并接收CAN消息
        支持两种接收模式：使用BufferedReader或直接从总线接收
        
        Args:
            motor_id (Optional[int]): 电机ID，用于超时警告日志
            timeout (float): 等待超时时间（秒），默认为9ms
            supress_warning (bool): 是否抑制超时警告，默认为False
            
        Returns:
            Optional[can.Message]: 接收到的消息
            
        Note:
            如果超时未收到消息且supress_warning为False，会记录警告日志
        """
        start_time = time.time()
        
        # 在超时时间内循环尝试接收消息
        while (time.time() - start_time) < timeout:
            if self.use_buffered_reader:
                # 使用BufferedReader获取消息（从缓冲区读取）
                message = self.buffered_reader.get_message(timeout=0.002)
            else:
                # 直接从CAN总线接收消息
                message = self.bus.recv(timeout=0.002)
                
            if message:
                return message
            else:
                # 如果第一次尝试失败，再尝试一次更短的超时
                message = self.bus.recv(timeout=0.0008)
                if message:
                    return message
                    
        # 超时未收到消息，记录警告日志
        if not supress_warning:
            logging.warning(
                "\033[91m"  # 红色文本
                + f"Failed to receive message, {self.name} motor id {motor_id} motor timeout. Check if the motor is powered on or if the motor ID exists."
                + "\033[0m"  # 重置颜色
            )
