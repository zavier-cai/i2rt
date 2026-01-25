from typing import Any, Callable

from i2rt.motor_drivers.dm_driver import CanInterface, EncoderChain, PassiveEncoderReader


def get_encoder_chain(can_interface: CanInterface) -> EncoderChain:
    """Return an EncoderChain that shares the same CAN bus with DM motors. (返回一个与 DM 电机共享同一 CAN 总线的编码器链)

    This helper is used by DMChainCanInterface via the ``get_same_bus_device_driver``
    argument so that the passive encoder (ID 0x50E) can be polled in the same
    control loop without opening another CAN channel.
    (此辅助函数由 DMChainCanInterface 通过 ``get_same_bus_device_driver`` 参数使用，
    以便可以在同一个控制循环中轮询被动编码器 (ID 0x50E)，而无需打开另一个 CAN 通道)

    Parameters
    ----------
    can_interface : CanInterface
        The CAN interface instance internally created by ``DMChainCanInterface``.
        (由 ``DMChainCanInterface`` 内部创建的 CAN 接口实例)

    Returns
    -------
    EncoderChain
        A chain that contains the single passive encoder on ID ``0x50E``.
        (包含 ID 为 ``0x50E`` 的单个被动编码器的链)
    """
    passive_encoder_reader = PassiveEncoderReader(can_interface)
    # The passive encoder report frame is sent with ID 0x50E+receive_mode offset.
    # (被动编码器报告帧使用 ID 0x50E + receive_mode 偏移量发送)
    # We only have one encoder in this setup, hence the singleton list.
    # (在此设置中我们只有一个编码器，因此使用单元素列表)
    return EncoderChain([0x50E], passive_encoder_reader)


def make_get_encoder_chain() -> Callable[[Any], EncoderChain]:
    """Factory that returns the *callable* ``get_encoder_chain`` itself. (返回可调用对象 ``get_encoder_chain`` 本身的工厂函数)

    Used in YAML so that the config instantiate step invokes this factory with
    no arguments, giving back the callable which will later receive the
    ``can_interface`` from ``DMChainCanInterface`` at runtime.
    (在 YAML 中使用，以便配置实例化步骤不带参数地调用此工厂，返回该可调用对象，
    稍后在运行时它将从 ``DMChainCanInterface`` 接收 ``can_interface``)
    """
    return get_encoder_chain
