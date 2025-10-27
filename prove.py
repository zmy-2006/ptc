import numpy as np
import scipy.sparse as sparse
from scipy.interpolate import CubicSpline
import ptc_solver # <--- 导入你刚编译好的 C++ 模块
import osqp
import time
from linear_model import Vehicle_LModel
import matplotlib.pyplot as plt
import matplotlib.animation as animation # <--- 导入动画库

# ==============================================================================
# 辅助函数 (用于轨迹处理)
# (与之前相同)
# ==============================================================================
def _calculate_curvature_and_s(x_ref, y_ref):
    dx = np.gradient(x_ref); dy = np.gradient(y_ref); ds = np.sqrt(dx**2 + dy**2); s = np.cumsum(ds)
    unique_indices = np.where(np.diff(s, prepend=-1) > 1e-6)[0]
    if len(unique_indices) < 2: return s, np.zeros_like(s)
    s_unique = s[unique_indices]; x_ref_unique = x_ref[unique_indices]; y_ref_unique = y_ref[unique_indices]
    cs_x = CubicSpline(s_unique, x_ref_unique); cs_y = CubicSpline(s_unique, y_ref_unique)
    d_x = cs_x(s_unique, 1); d_y = cs_y(s_unique, 1); d2_x = cs_x(s_unique, 2); d2_y = cs_y(s_unique, 2)
    kappa = (d_x * d2_y - d_y * d2_x) / np.maximum((d_x**2 + dy**2)**1.5, 1e-6)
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
# 稀疏 MPC QP 问题构建器
# (与之前相同)
# ==============================================================================
class SparseMPC_QP_Builder_Kinematic:
    def __init__(self, mpc_params, vehicle_L, s_ref_full, kapparef_full):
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
        self.num_ineq_du_limits = (self.N - 1) * self.DIM_U * 2
        self.num_ineq_n_limits = self.N * 2
        self.num_ineq_cons_total = (self.num_ineq_u_limits + self.num_ineq_du_limits + self.num_ineq_n_limits)
        self.S_n = np.array([0., 1., 0.]); self.S_n_sparse = sparse.csc_matrix(self.S_n)
        self.vehicle_Lmodel = Vehicle_LModel(s_ref_full, kapparef_full, self.L, self.dt)

    def x_slice(self, k): return slice(k * self.DIM_X, (k + 1) * self.DIM_X)
    def u_slice(self, k): return slice(self.num_states_total + k * self.DIM_U, self.num_states_total + (k + 1) * self.DIM_U)

    def build_qp_problem(self, current_frenet_state, u_previous, ref_states_N, ref_inputs_N, k_index_start, l_bound_N, r_bound_N):
        H = sparse.lil_matrix((self.num_vars_total, self.num_vars_total))
        c = np.zeros(self.num_vars_total)
        C = sparse.lil_matrix((self.num_eq_cons_total, self.num_vars_total))
        p = np.zeros(self.num_eq_cons_total)
        D = sparse.lil_matrix((self.num_ineq_cons_total, self.num_vars_total))
        q = np.zeros(self.num_ineq_cons_total)

        C[self.x_slice(0), self.x_slice(0)] = sparse.eye(self.DIM_X); p[0 : self.DIM_X] = current_frenet_state
        for k in range(1, self.N + 1):
            k_global_index = k_index_start + k - 1
            v_ref = ref_inputs_N[k-1, 0]
            Ad, Bd = self.vehicle_Lmodel.get_linear_matrix(v_ref, k_global_index)
            eq_row_slice = slice(k * self.DIM_X, (k + 1) * self.DIM_X)
            C[eq_row_slice, self.x_slice(k)] = sparse.eye(self.DIM_X)
            C[eq_row_slice, self.x_slice(k - 1)] = -Ad
            C[eq_row_slice, self.u_slice(k - 1)] = -Bd

        for k in range(self.N):
            H[self.x_slice(k), self.x_slice(k)] = self.Q; c[self.x_slice(k)] = -self.Q @ ref_states_N[k]
            H[self.u_slice(k), self.u_slice(k)] = self.R; c[self.u_slice(k)] = -self.R @ ref_inputs_N[k]
        H[self.x_slice(self.N), self.x_slice(self.N)] = self.P_term; c[self.x_slice(self.N)] = -self.P_term @ ref_states_N[self.N]

        I_u = sparse.eye(self.DIM_U); row_idx = 0
        for k in range(self.N):
            uk_slice = self.u_slice(k)
            D[row_idx : row_idx + self.DIM_U, uk_slice] = I_u; q[row_idx : row_idx + self.DIM_U] = self.u_max; row_idx += self.DIM_U
            D[row_idx : row_idx + self.DIM_U, uk_slice] = -I_u; q[row_idx : row_idx + self.DIM_U] = -self.u_min; row_idx += self.DIM_U
        for k in range(1, self.N):
            uk_slice = self.u_slice(k); uk_minus_1_slice = self.u_slice(k - 1)
            D[row_idx : row_idx + self.DIM_U, uk_slice] = I_u; D[row_idx : row_idx + self.DIM_U, uk_minus_1_slice] = -I_u; q[row_idx : row_idx + self.DIM_U] = self.du_max_dt; row_idx += self.DIM_U
            D[row_idx : row_idx + self.DIM_U, uk_slice] = -I_u; D[row_idx : row_idx + self.DIM_U, uk_minus_1_slice] = I_u; q[row_idx : row_idx + self.DIM_U] = -self.du_min_dt; row_idx += self.DIM_U
        for k in range(self.N):
            xk_slice = self.x_slice(k + 1)
            D[row_idx, xk_slice] = self.S_n_sparse; q[row_idx] = l_bound_N[k]; row_idx += 1
            D[row_idx, xk_slice] = -self.S_n_sparse; q[row_idx] = -r_bound_N[k]; row_idx += 1

        return H.tocsc(), c, C.tocsc(), p, D.tocsc(), q

# ==============================================================================
# [!! 主函数 - 大幅修改 !!]
# ==============================================================================

# [!! 新增 !!] 辅助函数：将 Frenet 状态转回全局坐标
def frenet_to_global(s_current, n_current, ref_path_frenet_s, ref_path_global_x, ref_path_global_y, ref_path_global_phi):
    s_idx = np.argmin(np.abs(ref_path_frenet_s - s_current))
    x_ref = ref_path_global_x[s_idx]
    y_ref = ref_path_global_y[s_idx]
    phi_ref = ref_path_global_phi[s_idx]
    x_global = x_ref - n_current * np.sin(phi_ref)
    y_global = y_ref + n_current * np.cos(phi_ref)
    return x_global, y_global

if __name__ == "__main__":

    # --- 1. 配置 ---
    VEHICLE_L = 0.32
    mpc_params = {
        'N': 30,
        'dt': 0.1, 
        'Q': sparse.diags([0.1, 100.0, 10.0]),
        'R': sparse.diags([0.5, 5.0]), 
        'P_term': sparse.diags([0.1, 100.0, 10.0]),
        'v_min': 0.0, 'v_max': 10.0,
        'delta_min': -0.4, 'delta_max': 0.4,
        'du_min': -5.0, 'ddelta_min': -0.5,
        'du_max': 5.0, 'ddelta_max': 0.5
    }
    
    waypoints = [
        [0, 0], [10, 0], [20, 5], [30, 10], [40, 10], [50, 0],
        [60, -10], [70, -10], [80, -5], [90, 0], [100, 0]
    ]
    num_points = 500
    TRACK_WIDTH = 1.2
    SOLVER_TOL = 1e-4

    ref_path_global, ref_path_frenet = generate_frenet_reference_trajectory(
        waypoints, num_points=num_points, max_speed=8.0,
        cornering_factor=2.0, track_width=TRACK_WIDTH
    )

    builder = SparseMPC_QP_Builder_Kinematic(mpc_params, VEHICLE_L,
                                             ref_path_frenet['s'],
                                             ref_path_frenet['kappa'])

    # --- 2. 初始化仿真 ---
    
    # [!! 修改 !!] 为 PTC 和 OSQP 分别设置状态
    initial_state_frenet = np.array([ref_path_frenet['s'][0], 0.5, 0.0]) # 从 0.5m 的侧向误差开始
    initial_u_previous = np.array([0.0, 0.0]) # 从静止开始
    
    current_state_frenet_ptc = initial_state_frenet.copy()
    current_state_frenet_osqp = initial_state_frenet.copy()
    
    u_previous_ptc = initial_u_previous.copy()
    u_previous_osqp = initial_u_previous.copy()

    current_ref_index_ptc = 0
    current_ref_index_osqp = 0
    
    SIMULATION_STEPS = num_points - mpc_params['N'] - 5

    # 暖启动变量
    ptc_lambda_prev = None
    osqp_m = osqp.OSQP()
    osqp_prev_x = None
    osqp_prev_y = None

    # [!! 修改 !!] 为 PTC 和 OSQP 分别设置日志
    log_time = []
    log_time_build = []
    log_time_ptc_solve = []
    log_time_osqp_solve = []

    log_frenet_state_ptc = []
    log_global_pos_ptc = []
    log_u_ptc = []
    
    log_frenet_state_osqp = []
    log_global_pos_osqp = []
    log_u_osqp = []


    print(f"--- 启动 {SIMULATION_STEPS} 步完整仿真 (对比 PTC 与 OSQP) ---")
    print(f"赛道总长: {ref_path_frenet['s'][-1]:.1f} m")

    # --- 3. 仿真循环 ---
    # [!! 修改 !!] 我们需要两个独立的循环。第一个循环用于 PTC，第二个用于 OSQP
    # 这样可以确保 QP 问题的构建（依赖于 u_previous）是独立进行的

    # === 3.A 仿真 PTC ===
    print("\n--- 3.A 正在运行 PTC 仿真 ---")
    for k in range(SIMULATION_STEPS):
        
        # 3.1 提取参考
        idx_start = current_ref_index_ptc
        idx_end_state = idx_start + builder.N + 1
        idx_end_input = idx_start + builder.N
        idx_end_bounds = idx_start + builder.N

        if idx_end_state > num_points: 
            break

        ref_states_N = np.vstack([ref_path_frenet['s'][idx_start:idx_end_state], ref_path_frenet['n'][idx_start:idx_end_state], ref_path_frenet['delta_phi'][idx_start:idx_end_state]]).T
        ref_inputs_N = np.vstack([ref_path_frenet['v'][idx_start:idx_end_input], ref_path_frenet['delta'][idx_start:idx_end_input]]).T
        l_bound_N = ref_path_frenet['l_bound'][idx_start:idx_end_bounds]
        r_bound_N = ref_path_frenet['r_bound'][idx_start:idx_end_bounds]

        # 3.2 构建QP
        tic = time.perf_counter()
        H, c, C, p, D, q = builder.build_qp_problem(
            current_state_frenet_ptc, u_previous_ptc, 
            ref_states_N, ref_inputs_N, k, l_bound_N, r_bound_N
        )
        build_time = (time.perf_counter() - tic) * 1000

        # 3.3.a 调用 C++ PTC 求解器
        tic = time.perf_counter()
        try:
            optimal_y_ptc, lambda_opt_ptc = ptc_solver.solve(
                H, c, C, p, D, q,
                lambda_0=ptc_lambda_prev,
                prim_inf_atol=SOLVER_TOL
            )
            solve_time_ptc = (time.perf_counter() - tic) * 1000
            ptc_lambda_prev = lambda_opt_ptc * 0.5 
            u_opt_ptc = optimal_y_ptc[builder.u_slice(0)]

        except Exception as e:
            print(f"  > !!! C++ 求解器在第 {k} 步失败: {e} !!!")
            break

        # 3.4 状态更新 (PTC)
        Ad, Bd = builder.vehicle_Lmodel.get_linear_matrix(ref_inputs_N[0, 0], k)
        current_state_frenet_ptc = Ad @ current_state_frenet_ptc + Bd @ u_opt_ptc
        u_previous_ptc = u_opt_ptc
        current_ref_index_ptc += 1

        # 3.5 记录数据 (PTC)
        log_time.append(k * mpc_params['dt'])
        log_frenet_state_ptc.append(current_state_frenet_ptc)
        log_u_ptc.append(u_opt_ptc)
        log_time_build.append(build_time)
        log_time_ptc_solve.append(solve_time_ptc)
        
        x_global, y_global = frenet_to_global(
            current_state_frenet_ptc[0], current_state_frenet_ptc[1],
            ref_path_frenet['s'], ref_path_global['x'], ref_path_global['y'], ref_path_global['phi']
        )
        log_global_pos_ptc.append([x_global, y_global])

        if k % 50 == 0:
             print(f"  > PTC 步 {k}/{SIMULATION_STEPS}")

    # === 3.B 仿真 OSQP ===
    print("\n--- 3.B 正在运行 OSQP 仿真 ---")
    is_osqp_setup = False # 重置 setup 标志
    osqp_prev_x = None      # 重置暖启动
    osqp_prev_y = None

    for k in range(SIMULATION_STEPS):
        
        # 3.1 提取参考
        idx_start = current_ref_index_osqp
        idx_end_state = idx_start + builder.N + 1
        idx_end_input = idx_start + builder.N
        idx_end_bounds = idx_start + builder.N

        if idx_end_state > num_points: 
            break

        ref_states_N = np.vstack([ref_path_frenet['s'][idx_start:idx_end_state], ref_path_frenet['n'][idx_start:idx_end_state], ref_path_frenet['delta_phi'][idx_start:idx_end_state]]).T
        ref_inputs_N = np.vstack([ref_path_frenet['v'][idx_start:idx_end_input], ref_path_frenet['delta'][idx_start:idx_end_input]]).T
        l_bound_N = ref_path_frenet['l_bound'][idx_start:idx_end_bounds]
        r_bound_N = ref_path_frenet['r_bound'][idx_start:idx_end_bounds]

        # 3.2 构建QP
        # (我们不记录构建时间，因为它与 PTC 循环中的相同)
        H, c, C, p, D, q = builder.build_qp_problem(
            current_state_frenet_osqp, u_previous_osqp,
            ref_states_N, ref_inputs_N, k, l_bound_N, r_bound_N
        )
        
        # 3.3.b 调用 OSQP 求解器
        P_osqp = H.tocsc()
        q_osqp = c
        A_osqp = sparse.vstack([C, D], format='csc')
        l_osqp = np.hstack([p, -np.inf * np.ones(D.shape[0])])
        u_osqp = np.hstack([p, q])

        tic = time.perf_counter()
        try:
            # 必须在每一步都 setup，因为稀疏矩阵 C 的结构在变化
            osqp_m = osqp.OSQP()
            osqp_m.setup(P=P_osqp, q=q_osqp, A=A_osqp, l=l_osqp, u=u_osqp, 
                         verbose=False, eps_abs=SOLVER_TOL, eps_rel=SOLVER_TOL,
                         polish=True)
                
            if osqp_prev_x is not None:
                osqp_m.warm_start(x=osqp_prev_x, y=osqp_prev_y)

            res = osqp_m.solve()
            solve_time_osqp = (time.perf_counter() - tic) * 1000

            if res.info.status != 'solved':
                print(f"  > !!! OSQP 求解失败: {res.info.status} !!!")
                # 如果失败，使用上一步的控制输入
                u_opt_osqp = u_previous_osqp 
            else:
                osqp_prev_x = res.x
                osqp_prev_y = res.y
                u_opt_osqp = res.x[builder.u_slice(0)]

        except Exception as e:
            print(f"  > !!! OSQP 求解器在第 {k} 步崩溃: {e} !!!")
            break

        # 3.4 状态更新 (OSQP)
        Ad, Bd = builder.vehicle_Lmodel.get_linear_matrix(ref_inputs_N[0, 0], k)
        current_state_frenet_osqp = Ad @ current_state_frenet_osqp + Bd @ u_opt_osqp
        u_previous_osqp = u_opt_osqp
        current_ref_index_osqp += 1

        # 3.5 记录数据 (OSQP)
        log_frenet_state_osqp.append(current_state_frenet_osqp)
        log_u_osqp.append(u_opt_osqp)
        log_time_osqp_solve.append(solve_time_osqp)
        
        x_global, y_global = frenet_to_global(
            current_state_frenet_osqp[0], current_state_frenet_osqp[1],
            ref_path_frenet['s'], ref_path_global['x'], ref_path_global['y'], ref_path_global['phi']
        )
        log_global_pos_osqp.append([x_global, y_global])

        if k % 50 == 0:
             print(f"  > OSQP 步 {k}/{SIMULATION_STEPS}")


    # --- 4. 仿真结束，数据处理 ---
    print("\n--- 仿真完成 ---")
    log_frenet_state_ptc = np.array(log_frenet_state_ptc)
    log_global_pos_ptc = np.array(log_global_pos_ptc)
    log_u_ptc = np.array(log_u_ptc)

    log_frenet_state_osqp = np.array(log_frenet_state_osqp)
    log_global_pos_osqp = np.array(log_global_pos_osqp)
    log_u_osqp = np.array(log_u_osqp)
    
    # 移除第一个数据点（通常是冷启动，干扰均值）
    log_time_ptc_warm = log_time_ptc_solve[1:]
    log_time_osqp_warm = log_time_osqp_solve[1:]

    # 安全检查，以防仿真步数太少
    if len(log_time_ptc_warm) == 0:
        log_time_ptc_warm = log_time_ptc_solve
    if len(log_time_osqp_warm) == 0:
        log_time_osqp_warm = log_time_osqp_solve

    print(f"平均构建时间: {np.mean(log_time_build):.2f} ms")
    print(f"PTC 平均求解时间 (暖启动): {np.mean(log_time_ptc_warm):.2f} ms (Max: {np.max(log_time_ptc_warm):.2f})")
    print(f"OSQP 平均求解时间 (暖启动): {np.mean(log_time_osqp_warm):.2f} ms (Max: {np.max(log_time_osqp_warm):.2f})")

    # --- 5. 静态可视化 ---
    print("正在生成静态图表...")
    
    # [!! 修改 !!] 解决中文乱码问题
    plt.rcParams['font.sans-serif'] = ['Heiti TC'] # 尝试使用黑体
    plt.rcParams['axes.unicode_minus'] = False # 解决负号显示问题
    
    fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 12), gridspec_kw={'height_ratios': [3, 1]})
    
    # 图 1: 2D 轨迹
    ax1.plot(ref_path_global['x'], ref_path_global['y'], 'k--', label="参考轨迹")
    ax1.plot(log_global_pos_ptc[:, 0], log_global_pos_ptc[:, 1], 'r-', label="实际轨迹 (PTC)")
    ax1.plot(log_global_pos_osqp[:, 0], log_global_pos_osqp[:, 1], 'g:', label="实际轨迹 (OSQP)", linewidth=2) # <-- 新增 OSQP 轨迹
    ax1.set_aspect('equal')
    ax1.set_title("2D 轨迹跟踪对比")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.legend()
    ax1.grid(True)
    
    # 图 2: 横向误差
    ax2.plot(log_time, log_frenet_state_ptc[:, 1], 'r-', label="横向误差 (PTC)")
    ax2.plot(log_time, log_frenet_state_osqp[:, 1], 'g:', label="横向误差 (OSQP)", linewidth=2) # <-- 新增 OSQP 误差
    ax2.axhline(TRACK_WIDTH/2, color='gray', linestyle='--', label="边界")
    ax2.axhline(-TRACK_WIDTH/2, color='gray', linestyle='--')
    ax2.set_title("横向误差对比")
    ax2.set_xlabel("时间 (s)")
    ax2.set_ylabel("误差 (m)")
    ax2.legend()
    ax2.grid(True)
    fig1.tight_layout()
    fig1.savefig("static_trajectory_comparison.png")
    print("已保存静态轨迹对比图: static_trajectory_comparison.png")

    # 图 3: 求解器时间对比
    fig2, (ax3, ax4) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    ax3.plot(log_time, log_time_ptc_solve, 'r-', label=f"PTC (Avg: {np.mean(log_time_ptc_warm):.2f} ms)")
    ax3.plot(log_time, log_time_osqp_solve, 'g-', label=f"OSQP (Avg: {np.mean(log_time_osqp_warm):.2f} ms)")
    ax3.plot(log_time, log_time_build, 'b--', label=f"Python QP Build (Avg: {np.mean(log_time_build):.2f} ms)")
    ax3.set_title("求解器时间 (全周期)")
    ax3.set_ylabel("时间 (ms)")
    ax3.legend()
    ax3.grid(True)
    
    ax4.plot(log_time, log_time_ptc_solve, 'r.-', label="PTC", markersize=2)
    ax4.plot(log_time, log_time_osqp_solve, 'g.-', label="OSQP", markersize=2)
    ax4.set_title("求解器时间 (放大)")
    ax4.set_ylabel("时间 (ms)")
    ax4.set_xlabel("时间 (s)")
    if len(log_time_ptc_warm) > 0:
        ax4.set_ylim(0, np.max(log_time_ptc_warm) * 1.5)
    ax4.legend()
    ax4.grid(True)
    fig2.tight_layout()
    fig2.savefig("static_timing_comparison.png")
    print("已保存静态时序对比图: static_timing_comparison.png")

    # 图 4: 控制输入
    fig3, (ax5, ax6) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    ax5.plot(log_time, log_u_ptc[:, 0], 'r-', label="PTC", alpha=0.8)
    ax5.plot(log_time, log_u_osqp[:, 0], 'g:', label="OSQP", linewidth=2)
    ax5.axhline(mpc_params['v_max'], color='gray', linestyle='--')
    ax5.axhline(mpc_params['v_min'], color='gray', linestyle='--')
    ax5.set_title("控制输入: 速度")
    ax5.set_ylabel("速度 (m/s)")
    ax5.legend()
    ax5.grid(True)
    
    ax6.plot(log_time, log_u_ptc[:, 1], 'r-', label="PTC", alpha=0.8)
    ax6.plot(log_time, log_u_osqp[:, 1], 'g:', label="OSQP", linewidth=2)
    ax6.axhline(mpc_params['delta_max'], color='gray', linestyle='--')
    ax6.axhline(mpc_params['delta_min'], color='gray', linestyle='--')
    ax6.set_title("控制输入: 转向角")
    ax6.set_ylabel("转向角 (rad)")
    ax6.set_xlabel("时间 (s)")
    ax6.legend()
    ax6.grid(True)
    fig3.tight_layout()
    fig3.savefig("static_controls_comparison.png")
    print("已保存静态控制输入对比图: static_controls_comparison.png")


    # --- 6. 制作动画 ---
    print("\n--- 正在生成动画 (这可能需要一些时间) ---")
    
    fig_anim, ax_anim = plt.subplots(figsize=(10, 8))
    
    # 静态元素
    ax_anim.plot(ref_path_global['x'], ref_path_global['y'], 'k--', label="参考轨迹")
    ax_anim.set_aspect('equal')
    ax_anim.set_xlabel("X (m)")
    ax_anim.set_ylabel("Y (m)")
    ax_anim.set_title("PTC vs OSQP 轨迹跟踪动画")
    
    # 动态元素
    line_ptc, = ax_anim.plot([], [], 'r-', label="PTC 轨迹")
    line_osqp, = ax_anim.plot([], [], 'g:', label="OSQP 轨迹", linewidth=2)
    
    # 当前位置标记
    point_ptc, = ax_anim.plot([], [], 'ro', markersize=8, label="PTC")
    point_osqp, = ax_anim.plot([], [], 'go', markersize=8, label="OSQP")
    
    time_text = ax_anim.text(0.02, 0.95, '', transform=ax_anim.transAxes)
    
    ax_anim.legend(loc='lower right')
    ax_anim.grid(True)
    
    # 确保 plot 的范围是固定的
    ax_anim.set_xlim(np.min(ref_path_global['x']) - 2, np.max(ref_path_global['x']) + 2)
    ax_anim.set_ylim(np.min(ref_path_global['y']) - 5, np.max(ref_path_global['y']) + 5)

    def init_anim():
        line_ptc.set_data([], [])
        line_osqp.set_data([], [])
        point_ptc.set_data([], [])
        point_osqp.set_data([], [])
        time_text.set_text('')
        return line_ptc, line_osqp, point_ptc, point_osqp, time_text

    def animate(i):
        # 轨迹历史
        line_ptc.set_data(log_global_pos_ptc[:i+1, 0], log_global_pos_ptc[:i+1, 1])
        line_osqp.set_data(log_global_pos_osqp[:i+1, 0], log_global_pos_osqp[:i+1, 1])
        
        # 当前位置
        point_ptc.set_data(log_global_pos_ptc[i, 0], log_global_pos_ptc[i, 1])
        point_osqp.set_data(log_global_pos_osqp[i, 0], log_global_pos_osqp[i, 1])
        
        # 时间
        time_text.set_text(f"Time: {log_time[i]:.1f} s")
        
        return line_ptc, line_osqp, point_ptc, point_osqp, time_text

    # 我们只对每 2 帧进行一次动画，以加快速度
    frames_to_animate = range(0, len(log_time), 2)
    
    ani = animation.FuncAnimation(fig_anim, animate, frames=frames_to_animate,
                                  init_func=init_anim, blit=True, interval=50) # interval (ms)
    
    # 使用 'pillow' writer 保存为 GIF
    try:
        ani.save('simulation_comparison.gif', writer='pillow', fps=15)
        print("动画已成功保存为: simulation_comparison.gif")
    except Exception as e:
        print(f"!!! 动画保存失败: {e} !!!")
        print("请确保你已安装 'pillow' (pip install pillow)")

    # 不再需要 plt.show()，因为脚本会自动退出
    # plt.show()
    
    print("\n脚本执行完毕。")