import os

import mujoco
import numpy as np


class MuJoCoKDL:
    """
    一个使用 MuJoCo 计算逆动力学的简单工具，类似于KDL的功能，但底层使用 MuJoCo 引擎
    """

    def __init__(self, path: str):
        """
        初始化 MuJoCoKDL 类，path是XML模型的路径
        """
        # 加载 XML 模型文件并创建 MjModel 对象
        self.model = mujoco.MjModel.from_xml_path(os.path.expanduser(path))
        # 根据模型创建 MjData 对象，用于存储仿真状态数据
        self.data = mujoco.MjData(self.model)
        # 设置默认重力加速度
        self.set_gravity(np.array([0, 0, -9.81]))

        # 禁用所有碰撞检测
        # geom_contype 和 geom_conaffinity 控制几何体的碰撞属性，设置为 0 表示不参与碰撞
        self.model.geom_contype[:] = 0
        self.model.geom_conaffinity[:] = 0
        # 禁用所有关节限制
        # jnt_limited 控制是否启用关节限位，设置为 0 表示禁用
        self.model.jnt_limited[:] = 0

    @property
    def joint_limits(self):
        """
        获取关节的运动范围限制
        """
        return self.model.jnt_range

    def compute_inverse_dynamics(self, q: np.ndarray, qdot: np.ndarray, qdotdot: np.ndarray) -> np.ndarray:
        """
        计算逆动力学：给定关节位置、速度和加速度，计算所需的关节力矩
        求解方程：tau = M(q)q_ddot + C(q, q_dot) + G(q)
        """
        # 确保输入数据的长度一致
        assert len(q) == len(qdot) == len(qdotdot)
        length = len(q)
        
        # 将输入状态赋值给 MuJoCo 的数据对象
        self.data.qpos[:length] = q
        self.data.qvel[:length] = qdot
        self.data.qacc[:length] = qdotdot
        
        # 调用 MuJoCo 的逆动力学求解函数
        # 结果会存储在 self.data.qfrc_inverse 中
        mujoco.mj_inverse(self.model, self.data)
        
        # 返回计算出的力矩数组，这个值作为mit的前馈力矩
        return self.data.qfrc_inverse[:length]

    def set_gravity(self, gravity: np.ndarray) -> None:
        """
        设置重力矢量
        """
        assert gravity.shape == (3,)
        # 修改模型选项中的重力参数
        self.model.opt.gravity = gravity