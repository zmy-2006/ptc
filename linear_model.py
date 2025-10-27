# linear_model.py
import numpy as np

class Vehicle_LModel:
    """
    用于LTV MPC的线性时变(LTV)运动学车辆模型。
    状态 x = [s, n, delta_phi] (弧长, 法向误差, 航向误差)
    控制 u = [v, delta] (速度, 转向角)
    """
    def __init__(self, s_ref_full, kapparef_full, L, dt):
        """
        初始化模型
        :param s_ref_full: 完整的参考弧长序列 (用于查找)
        :param kapparef_full: 完整的参考曲率序列
        :param L: 轴距
        :param dt: 离散化时间步长
        """
        print("[linear_model] LTV运动学模型已初始化。")
        self.kapparef_full = kapparef_full
        self.s_ref_full = s_ref_full
        self.L = L
        self.dt = dt

    def get_linear_matrix(self, v_ref_k, k_index):
        """
        在参考点 (x_ref_k=[s_k,0,0], u_ref_k=[v_k,0]) 处进行线性化和离散化。
        使用 k_index 从完整曲率列表中查找 kappa_k。
        """
        # 确保索引在范围内
        k_index = min(max(k_index, 0), len(self.kapparef_full) - 1)
        kappa_k = self.kapparef_full[k_index]
        v_k = max(v_ref_k, 0.01) # 避免速度为0

        # 连续时间矩阵 (如之前推导)
        A_c = np.array([
            [0., v_k * kappa_k, 0.],
            [0., 0.,         v_k],
            [0., -v_k * kappa_k**2, 0.]
        ])

        B_c = np.array([
            [1., 0.],
            [0., 0.],
            [-kappa_k, v_k / self.L]
        ])

        # 离散化 (一阶欧拉)
        Ad = np.eye(3) + A_c * self.dt
        Bd = B_c * self.dt

        return Ad, Bd