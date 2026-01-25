import numpy as np
import pytest

from i2rt.robots.kinematics import Kinematics
from i2rt.robots.utils import YAM_XML_PATH


# 初始化 Kinematics 对象的 pytest fixture
@pytest.fixture
def kinematics_yam() -> Kinematics:
    return Kinematics(YAM_XML_PATH, "grasp_site")


# 测试正向运动学
def test_fk(kinematics_yam: Kinematics) -> None:
    q = np.zeros(6)
    pose = kinematics_yam.fk(q)
    assert pose.shape == (4, 4), "FK should return a 4x4 matrix"

    # Add more assertions based on expected pose values
    # 根据期望的位姿值添加更多断言
    rotation = pose[:3, :3]
    translation = pose[:3, 3]

    # 定义初始位置的旋转矩阵和平移向量
    start_rot = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    start_trans = np.array([0.245, 0.0, 0.164])
    # 验证计算结果与期望值是否接近
    np.testing.assert_allclose(rotation, start_rot, atol=1e-5)
    np.testing.assert_allclose(translation, start_trans, atol=1e-5)


# IK 冒烟测试：验证逆运动学求解器的基本功能
def test_ik_smoke(kinematics_yam: Kinematics) -> None:
    q = np.ones(6)
    # 先计算一个已知的位姿
    pose = kinematics_yam.fk(q)
    # 尝试求解该位姿的逆运动学
    success, q_ik = kinematics_yam.ik(pose, "grasp_site")
    assert success, "IK should succeed"
    assert q_ik.shape == (6,), "IK should return a joint configuration of size 6"


# 循环测试：FK -> IK -> FK 一致性验证
def test_cycle(kinematics_yam: Kinematics) -> None:
    for _ in range(10):
        # 随机生成关节配置
        q = np.random.uniform(0, np.pi / 2, 6)
        # 计算正向运动学得到目标位姿
        pose = kinematics_yam.fk(q)
        # 施加微小扰动作为 IK 的初始猜测
        q_init_for_ik = q + np.random.uniform(-0.1, 0.1, 6)
        # 求解逆运动学
        success, q_ik = kinematics_yam.ik(pose, "grasp_site", init_q=q_init_for_ik)
        assert success, f"IK failed for target pose {pose}, init_q: {q_init_for_ik}"
        # 验证求解出的关节配置对应的位姿与目标位姿是否一致
        pose_reconstructed = kinematics_yam.fk(q_ik)
        np.testing.assert_allclose(pose, pose_reconstructed, atol=1e-4)
