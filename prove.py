import numpy as np
import scipy.sparse as sparse
from scipy.interpolate import CubicSpline
import ptc_solver # <--- [!! 关键 !!] 导入编译好的 C++ 模块
import time
import osqp
from linear_model import Vehicle_LModel # <--- 导入线性模型

# ==============================================================================
# 辅助函数 (用于轨迹处理)
# ==============================================================================
def _calculate_curvature_and_s(x_ref, y_ref):
    dx = np.gradient(x_ref); dy = np.gradient(y_ref); ds = np.sqrt(dx**2 + dy**2); s = np.cumsum(ds)
    unique_indices = np.where(np.diff(s, prepend=-1) > 1e-6)[0]
    if len(unique_indices) < 2: return s, np.zeros_like(s)
    s_unique = s[unique_indices]; x_ref_unique = x_ref[unique_indices]; y_ref_unique = y_ref[unique_indices]
    cs_x = CubicSpline(s_unique, x_ref_unique); cs_y = CubicSpline(s_unique, y_ref_unique)
    d_x = cs_x(s_unique, 1); d_y = cs_y(s_unique, 1); d2_x = cs_x(s_unique, 2); d2_y = cs_y(s_unique, 2)
    kappa = (d_x * d2_y - d_y * d2_x) / np.maximum((d_x**2 + d_y**2)**1.5, 1e-6)
    kappa_full = np.interp(s, s_unique, kappa)
    return s, kappa_full

def generate_frenet_reference_trajectory(waypoints, num_points, max_speed, cornering_factor, track_width):
    waypoints = np.array(waypoints); distance = np.cumsum(np.sqrt(np.sum(np.diff(waypoints, axis=0)**2, axis=1))); distance = np.insert(distance, 0, 0)
    unique_indices = np.where(np.diff(distance, prepend=-1) > 1e-6)[0]
    if len(unique_indices) < 2: raise ValueError("路点太少或重合")
    distance = distance[unique_indices]; waypoints = waypoints[unique_indices]
    if np.linalg.norm(waypoints[0] - waypoints[-1]) < 1.0:
        cs_x = CubicSpline(distance, waypoints[:, 0], bc_type='periodic'); cs_y = CubicSpline(distance, waypoints[:, 1], bc_type='periodic')
    else:
        cs_x = CubicSpline(distance, waypoints[:, 0]); cs_y = CubicSpline(distance, waypoints[:, 1])
    s_full = np.linspace(0, distance[-1], num_points); x_full = cs_x(s_full); y_full = cs_y(s_full)
    s_full_calc, kappa_full = _calculate_curvature_and_s(x_full, y_full); v_full = max_speed / (1.0 + cornering_factor * np.abs(kappa_full))
    dx = cs_x(s_full, 1); dy = cs_y(s_full, 1); phi_full = np.arctan2(dy, dx)
    ref_path_global = {'x': x_full, 'y': y_full, 'phi': phi_full, 'v': v_full}
    ref_path_frenet = {'s': s_full_calc, 'n': np.zeros_like(s_full), 'delta_phi': np.zeros_like(s_full), 'v': v_full, 'delta': np.zeros_like(s_full), 'kappa': kappa_full, 'l_bound': np.full_like(s_full, track_width / 2.0), 'r_bound': np.full_like(s_full, -track_width / 2.0)}
    return ref_path_global, ref_path_frenet

# ==============================================================================
# 稀疏 MPC QP 问题构建器 (与之前版本相同，包含所有修复)
# ==============================================================================
class SparseMPC_QP_Builder_Kinematic:
    def __init__(self, mpc_params, vehicle_L, s_ref_full, kapparef_full): # 添加轨迹依赖
        self.N = mpc_params['N']; self.dt = mpc_params['dt']; self.L = vehicle_L
        self.DIM_X = 3; self.DIM_U = 2
        self.Q = mpc_params['Q']; self.R = mpc_params['R']; self.P_term = mpc_params['P_term']
        self.u_min = np.array([mpc_params['v_min'], mpc_params['delta_min']]); self.u_max = np.array([mpc_params['v_max'], mpc_params['delta_max']])
        self.du_min = np.array([mpc_params['du_min'], mpc_params['ddelta_min']]); self.du_max = np.array([mpc_params['du_max'], mpc_params['ddelta_max']])
        self.du_min_dt = self.du_min * self.dt; self.du_max_dt = self.du_max * self.dt
        self.num_states_total = (self.N + 1) * self.DIM_X; self.num_inputs_total = self.N * self.DIM_U
        self.num_vars_total = self.num_states_total + self.num_inputs_total
        self.num_eq_cons_total = (self.N + 1) * self.DIM_X
        self.num_ineq_u_limits = self.N * self.DIM_U * 2
        self.num_ineq_du_limits = (self.N - 1) * self.DIM_U * 2 # 修复3
        self.num_ineq_n_limits = self.N * 2                 # 修复1
        self.num_ineq_cons_total = (self.num_ineq_u_limits + self.num_ineq_du_limits + self.num_ineq_n_limits)
        self.S_n = np.array([0., 1., 0.]); self.S_n_sparse = sparse.csc_matrix(self.S_n)
        # 初始化线性模型
        self.vehicle_Lmodel = Vehicle_LModel(s_ref_full, kapparef_full, self.L, self.dt)

    def x_slice(self, k): return slice(k * self.DIM_X, (k + 1) * self.DIM_X)
    def u_slice(self, k): return slice(self.num_states_total + k * self.DIM_U, self.num_states_total + (k + 1) * self.DIM_U)
    # 不再需要 _get_linear_model，直接调用 self.vehicle_Lmodel

    def build_qp_problem(self, current_frenet_state, u_previous, ref_states_N, ref_inputs_N, k_index_start, l_bound_N, r_bound_N):
        H = sparse.lil_matrix((self.num_vars_total, self.num_vars_total))
        c = np.zeros(self.num_vars_total)
        C = sparse.lil_matrix((self.num_eq_cons_total, self.num_vars_total))
        p = np.zeros(self.num_eq_cons_total)
        D = sparse.lil_matrix((self.num_ineq_cons_total, self.num_vars_total))
        q = np.zeros(self.num_ineq_cons_total)

        C[self.x_slice(0), self.x_slice(0)] = sparse.eye(self.DIM_X); p[0 : self.DIM_X] = current_frenet_state
        for k in range(1, self.N + 1):
            k_global_index = k_index_start + k - 1 # 获取 A_{k-1}, B_{k-1}
            v_ref = ref_inputs_N[k-1, 0]
            Ad, Bd = self.vehicle_Lmodel.get_linear_matrix(v_ref, k_global_index) # 使用线性模型类
            eq_row_slice = slice(k * self.DIM_X, (k + 1) * self.DIM_X)
            C[eq_row_slice, self.x_slice(k)] = sparse.eye(self.DIM_X)
            C[eq_row_slice, self.x_slice(k - 1)] = -Ad
            C[eq_row_slice, self.u_slice(k - 1)] = -Bd

        for k in range(self.N):
            H[self.x_slice(k), self.x_slice(k)] = self.Q; c[self.x_slice(k)] = -self.Q @ ref_states_N[k]
            H[self.u_slice(k), self.u_slice(k)] = self.R; c[self.u_slice(k)] = -self.R @ ref_inputs_N[k]
        H[self.x_slice(self.N), self.x_slice(self.N)] = self.P_term; c[self.x_slice(self.N)] = -self.P_term @ ref_states_N[self.N]

        I_u = sparse.eye(self.DIM_U); row_idx = 0
        for k in range(self.N): # 块 1: 控制量
            uk_slice = self.u_slice(k)
            D[row_idx : row_idx + self.DIM_U, uk_slice] = I_u; q[row_idx : row_idx + self.DIM_U] = self.u_max; row_idx += self.DIM_U
            D[row_idx : row_idx + self.DIM_U, uk_slice] = -I_u; q[row_idx : row_idx + self.DIM_U] = -self.u_min; row_idx += self.DIM_U
        for k in range(1, self.N): # 块 2: 控制率 (修复3)
            uk_slice = self.u_slice(k); uk_minus_1_slice = self.u_slice(k - 1)
            D[row_idx : row_idx + self.DIM_U, uk_slice] = I_u; D[row_idx : row_idx + self.DIM_U, uk_minus_1_slice] = -I_u; q[row_idx : row_idx + self.DIM_U] = self.du_max_dt; row_idx += self.DIM_U
            D[row_idx : row_idx + self.DIM_U, uk_slice] = -I_u; D[row_idx : row_idx + self.DIM_U, uk_minus_1_slice] = I_u; q[row_idx : row_idx + self.DIM_U] = -self.du_min_dt; row_idx += self.DIM_U
        for k in range(self.N): # 块 3: 状态 (修复1)
            xk_slice = self.x_slice(k + 1)
            D[row_idx, xk_slice] = self.S_n_sparse; q[row_idx] = l_bound_N[k]; row_idx += 1
            D[row_idx, xk_slice] = -self.S_n_sparse; q[row_idx] = -r_bound_N[k]; row_idx += 1

        return H.tocsc(), c, C.tocsc(), p, D.tocsc(), q

# ==============================================================================
# 主函数 (多步验证)
# ==============================================================================
if __name__ == "__main__":

    VEHICLE_L = 0.32
    mpc_params = {
        'N': 30,
        'dt': 0.1, # <-- 使用 10Hz
        'Q': sparse.diags([0.1, 100.0, 10.0]),
        'R': sparse.diags([0.5, 5.0]), # <-- 10Hz 对应的 R
        'P_term': sparse.diags([0.1, 100.0, 10.0]),
        'v_min': 0.0, 'v_max': 10.0,
        'delta_min': -0.4, 'delta_max': 0.4,
        'du_min': -5.0, 'ddelta_min': -0.5,
        'du_max': 5.0, 'ddelta_max': 0.5
    }

    waypoints = [[0, 0], [15, 0], [25, 5], [30, 10], [25, 15], [15, 15], [10, 10], [15, 5], [25, 0], [40, 0]]
    num_points = 500
    TRACK_WIDTH = 1.2

    ref_path_global, ref_path_frenet = generate_frenet_reference_trajectory(
        waypoints, num_points=num_points, max_speed=8.0,
        cornering_factor=2.0, track_width=TRACK_WIDTH
    )

    # 将轨迹信息传递给构建器
    builder = SparseMPC_QP_Builder_Kinematic(mpc_params, VEHICLE_L,
                                             ref_path_frenet['s'],
                                             ref_path_frenet['kappa'])

    current_state_frenet = np.array([ref_path_frenet['s'][0], 0.5, 0.0])
    u_previous = np.array([ref_path_frenet['v'][0], 0.0])
    current_ref_index = 0
    SIMULATION_STEPS_TO_VALIDATE = 5

    print(f"--- 启动 {SIMULATION_STEPS_TO_VALIDATE} 步仿真验证 (对比 PTC 与 OSQP) ---")
    print(f"频率: {1.0/mpc_params['dt']:.0f} Hz (dt={mpc_params['dt']}s)")
    print(f"约束: u, du (k>=1), n (k>=1)\n")

    for k in range(SIMULATION_STEPS_TO_VALIDATE):
        print(f"================ 模拟步 {k} ================")

        # 1. 提取参考
        idx_start = current_ref_index
        idx_end_state = idx_start + builder.N + 1
        idx_end_input = idx_start + builder.N
        idx_end_bounds = idx_start + builder.N

        if idx_end_state > num_points: break

        ref_states_N = np.vstack([ref_path_frenet['s'][idx_start:idx_end_state], ref_path_frenet['n'][idx_start:idx_end_state], ref_path_frenet['delta_phi'][idx_start:idx_end_state]]).T
        ref_inputs_N = np.vstack([ref_path_frenet['v'][idx_start:idx_end_input], ref_path_frenet['delta'][idx_start:idx_end_input]]).T
        l_bound_N = ref_path_frenet['l_bound'][idx_start:idx_end_bounds]
        r_bound_N = ref_path_frenet['r_bound'][idx_start:idx_end_bounds]

        # 2. 构建QP
        print(f"  > 正在为 k={k} 构建QP...")
        print(f"  > 当前状态 x_0: {current_state_frenet.round(3)}")
        tic = time.perf_counter()
        H, c, C, p, D, q = builder.build_qp_problem(
            current_state_frenet, u_previous,
            ref_states_N, ref_inputs_N,
            k, # 传递 k_index_start (即当前步 k)
            l_bound_N, r_bound_N
        )
        build_time = (time.perf_counter() - tic) * 1000
        print(f"  > QP构建完成 (耗时: {build_time:.2f} ms)")

        # ===============================================
        # 3a. 调用 C++ PTC 求解器
        # ===============================================
        print(f"  > 正在调用 C++ PTC 求解器...")
        tic = time.perf_counter()
        try:
            # [!! 修改 !!] 重命名变量以便对比
            optimal_y_ptc = ptc_solver.solve(H, c, C, p, D, q, prim_inf_atol=1e-3) # <-- 尝试放宽容差
            solve_time_ptc = (time.perf_counter() - tic) * 1000
            print(f"  > C++ PTC 求解成功 (耗时: {solve_time_ptc:.2f} ms)")
            u_opt_ptc = optimal_y_ptc[builder.u_slice(0)]

        except Exception as e:
            print(f"  > !!! C++ 求解器在第 {k} 步失败: {e} !!!")
            import traceback
            traceback.print_exc()
            break
            
        # ===============================================
        # 3b. [!! 新增 !!] 调用 OSQP 求解器
        # ===============================================
        print(f"  > 正在调用 OSQP 求解器...")
        
        # 将 (H, c, C, p, D, q) 转换为 OSQP 格式 (P, q, A, l, u)
        # 
        #   min 0.5 * y'Py + q_osqp'y
        #   s.t. l <= Ay <= u
        #
        # P = H
        # q_osqp = c
        # A = vstack([C, D])
        # l = hstack([p, -inf])
        # u = hstack([p, q])
        
        P_osqp = H.tocsc()
        q_osqp = c
        A_osqp = sparse.vstack([C, D], format='csc')
        l_osqp = np.hstack([
            p,  # 等式约束的下限 (l=p)
            -np.inf * np.ones(D.shape[0]) # 不等式约束的下限 (l=-inf, 因为是 D_y <= q)
        ])
        u_osqp = np.hstack([
            p,  # 等式约束的上限 (u=p)
            q   # 不等式约束的上限 (u=q)
        ])

        tic = time.perf_counter()
        try:
            m = osqp.OSQP()
            m.setup(P=P_osqp, q=q_osqp, A=A_osqp, l=l_osqp, u=u_osqp, 
                    verbose=False,       # 关闭 OSQP 打印
                    eps_abs=1e-3,        # 设置与 PTC 相似的容差
                    eps_rel=1e-3,
                    adaptive_rho=True,
                    polish=True)         # 开启 polish 以获得高精度解
            
            res = m.solve()
            solve_time_osqp = (time.perf_counter() - tic) * 1000
            
            if res.info.status == 'solved':
                print(f"  > OSQP 求解成功 (耗时: {solve_time_osqp:.2f} ms)")
                optimal_y_osqp = res.x
                u_opt_osqp = optimal_y_osqp[builder.u_slice(0)]
                # 检查两个求解器的结果是否一致
                sol_diff = np.linalg.norm(u_opt_ptc - u_opt_osqp)
                print(f"  > ... (PTC 与 OSQP 解的差异 [u_0]: {sol_diff:.4f})")
            else:
                print(f"  > !!! OSQP 求解失败: {res.info.status} !!!")
                solve_time_osqp = -1.0 # 标记失败

        except Exception as e:
            print(f"  > !!! OSQP 求解器在第 {k} 步崩溃: {e} !!!")
            import traceback
            traceback.print_exc()
            break
        # ===============================================


        # 4. 提取控制 (我们仍然使用 PTC 的解来推进仿真)
        u_opt = u_opt_ptc 
        print(f"  > 最优控制 u_0* (PTC): {u_opt.round(3)}")


        # 5. 更新状态 (使用线性模型模拟)
        Ad, Bd = builder.vehicle_Lmodel.get_linear_matrix(ref_inputs_N[0, 0], k)
        current_state_frenet = Ad @ current_state_frenet + Bd @ u_opt
        u_previous = u_opt
        current_ref_index += 1
        print(f"  > 状态更新, 新的 Frenet 状态 (k+1): {current_state_frenet.round(3)}")

        total_time_ms = build_time + solve_time_ptc
        print(f"  > -----------------------------------")
        print(f"  > 总计时间 (PTC): {total_time_ms:.2f} ms")
        if total_time_ms > mpc_params['dt'] * 1000:
             print(f"  > [!!! 警告 !!!] 总时间 ({total_time_ms:.2f}ms) > 预算 ({mpc_params['dt']*1000:.0f}ms)")
        print(f"  > -----------------------------------")