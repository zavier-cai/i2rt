import time
from typing import List, Optional, Tuple

import mink
import mujoco
import numpy as np

from i2rt.robots.utils import YAM_XML_PATH


class Kinematics:
    # 初始化 Kinematics 对象
    def __init__(self, xml_path: str, site_name: Optional[str]):
        """
        Args:
            xml_path (str): Path to the MuJoCo XML model file. (MuJoCo XML 模型文件路径)
            site_name (Optional[str]): Name of the site for which to compute the forward kinematics. (用于计算正向运动学的站点名称)
        """
        # 加载 MuJoCo 模型
        model = mujoco.MjModel.from_xml_path(xml_path)
        # 初始化 mink 配置，用于运动学计算
        self._configuration = mink.Configuration(model)
        self._site_name = site_name

    def fk(self, q: np.ndarray, site_name: Optional[str] = None) -> np.ndarray:
        """Compute the forward kinematics for the given joint configuration. (计算给定关节配置的正向运动学)

        Args:
            q (np.ndarray): The joint configuration. (关节配置)
            site_name (Optional[str]): Name of the site for which to compute the forward kinematics. (目标站点名称)
                       If not provided, the default site name is used. (如果未提供，则使用默认站点名称)

        Returns:
            (np.ndarray): Site frame in world frame. Shape: (4, 4) (世界坐标系下的站点帧，形状 (4, 4))
        """
        # 更新关节配置
        self._configuration.update(q)
        site_name = site_name or self._site_name
        assert site_name is not None, "site_name must be provided"
        # 获取站点相对于世界的变换矩阵
        return self._configuration.get_transform_frame_to_world(site_name, "site").as_matrix()

    def ik(
        self,
        target_pose: np.ndarray,
        site_name: str,
        init_q: Optional[np.ndarray] = None,
        limits: Optional[List[mink.Limit]] = None,
        dt: float = 0.01,
        solver: str = "quadprog",
        pos_threshold: float = 1e-4,
        ori_threshold: float = 1e-4,
        damping: float = 1e-4,
        max_iters: int = 200,
        verbose: bool = False,
    ) -> Tuple[bool, np.ndarray]:
        """Differential ik solver, leverging mink. (基于 differential IK 的逆运动学解算器，利用 mink 库)

        Args:
            target_pose (np.ndarray): The target pose to reach. (目标位姿)
            site_name (str): Name of the desired site. (目标站点名称)
            limits (List[mink.Limit]): List of limits to enforce. (需要强制执行的限制列表)
            init_q (Optional[np.ndarray]): Initial joint configuration. (初始关节配置)
            dt (float): Integration timestep in [s]. (积分时间步长 [秒])
            solver (str): Quadratic program solver. (二次规划求解器)
            pos_threshold (float): Position threshold for convergence. (位置收敛阈值)
            ori_threshold (float): Orientation threshold for convergence. (方向收敛阈值)
            damping (float): Levenberg-Marquardt damping. (Levenberg-Marquardt 阻尼)
            max_iters (int): Maximum number of iterations. (最大迭代次数)
            verbose (bool): Whether to print debug information. (是否打印调试信息)

        Returns:
            Tuple[bool, np.ndarray]: Success flag and the converged joint configuration. (成功标志和收敛后的关节配置)
        """
        if init_q is not None:
            self._configuration.update(init_q)

        # 定义末端执行器任务 (位置和方向)
        end_effector_task = mink.FrameTask(
            frame_name=site_name,
            frame_type="site",
            position_cost=1.0,
            orientation_cost=1.0,
            lm_damping=1.0,
        )

        end_effector_task.set_target(mink.SE3.from_matrix(target_pose))
        tasks = [end_effector_task]

        start_time = time.time()  # Start timing

        for j in range(max_iters):
            # 使用 mink 求解 IK 速度
            vel = mink.solve_ik(self._configuration, tasks, dt, solver, damping=damping, limits=limits)
            # 积分更新关节位置
            self._configuration.integrate_inplace(vel, dt)
            # 计算误差
            err = end_effector_task.compute_error(self._configuration)

            # 检查是否满足收敛条件
            pos_achieved = np.linalg.norm(err[:3]) <= pos_threshold
            ori_achieved = np.linalg.norm(err[3:]) <= ori_threshold
            if pos_achieved and ori_achieved:
                end_time = time.time()  # End timing
                elapsed_time = end_time - start_time
                if verbose:
                    print(
                        f"Exiting after {j} iterations, configuration: {self._configuration.q}, time taken: {elapsed_time:.4f} seconds"
                    )
                return True, self._configuration.q

        end_time = time.time()  # End timing
        elapsed_time = end_time - start_time
        if verbose:
            print(
                f"Failed to converge after {max_iters} iterations, time taken: {elapsed_time:.4f} seconds, pos_err: {err[:3]}, rot_err: {err[3:]}"
            )
        return False, self._configuration.q


def main() -> None:
    mj_model = Kinematics(YAM_XML_PATH, "grasp_site")
    q = np.zeros(6)
    pose = mj_model.fk(q)
    print(pose)

    new_q = q + np.random.uniform(0, 0.1, 6)
    pose1 = mj_model.fk(new_q)
    print(pose1)
    q_ik = mj_model.ik(pose1, "grasp_site")
    print(f"gt q: {new_q}, ik q: {q_ik}, error: {np.linalg.norm(new_q - q_ik[1])}")


if __name__ == "__main__":
    main()