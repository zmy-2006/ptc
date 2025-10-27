/*
 * src/ptc_solver.cpp
 * 包含 PTC 核心逻辑和 Pybind11 绑定。
 * 依赖: Eigen 3, Pybind11
 */
#include <omp.h>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <vector>
#include <iostream>
#include <cmath>
#include <stdexcept>
#include <chrono>

// Pybind11 头文件
// Pybind11 头文件
// ... 其他 include ...

// Pybind11 头文件
#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>   // 这个头文件包含了稠密和稀疏 Eigen 转换
// #include <pybind11/eigen/sparse.h> // <-- 已删除或注释掉
#include <pybind11/stl.h>   // 用于 std::vector 等 (如果需要)

namespace py = pybind11;

// ... 后续代码 ...

// 使用 Eigen 库的类型
typedef Eigen::SparseMatrix<double> SpMat; // 稀疏矩阵类型 (列主序 CSC)
typedef Eigen::VectorXd Vec;            // 稠密向量类型

// --- 辅助函数 ---

/**
 * @brief (论文 Eq. 10 / MATLAB g_ptc) 截断函数 phi (逐元素 min)
 */
inline Vec truncate(const Vec& z, const Vec& b_ineq) {
    // 使用 Eigen 3.4+ 的 cwiseMin
    // 如果您使用的是 Eigen < 3.4，需要用 for 循环实现
    return z.cwiseMin(b_ineq);
}

// --- C++ 核心求解函数 (内部使用) ---

/**
 * @brief (内部) 求解稀疏 QP 问题 (H, c, C, p, D, q) 使用 PTC 算法。
 */
Vec solve_ptc_sparse_internal(
    const SpMat& H, const Vec& c, const SpMat& C, const Vec& p, const SpMat& D, const Vec& q,
    double beta, double T_ode, double h_init, double h_max,
    double atol_ode, double rtol_ode, double prim_inf_atol,
    int max_rk_iter)
{
    // === 阶段 1: 预计算 (论文 Eq. 13) ===
    Eigen::SimplicialLLT<SpMat> solver_H;
    solver_H.compute(H);
    if (solver_H.info() != Eigen::Success) {
        throw std::runtime_error("C++ PTC Error: H 矩阵 Cholesky 分解失败。");
    }

    SpMat Ct = C.transpose();
    SpMat H_inv_Ct = solver_H.solve(Ct);
    if (solver_H.info() != Eigen::Success) throw std::runtime_error("C++ PTC Error: 求解 H_inv_Ct 失败");
    SpMat X_matrix = C * H_inv_Ct;

    Eigen::SimplicialLLT<SpMat> solver_X;
    solver_X.compute(X_matrix);
    if (solver_X.info() != Eigen::Success) {
        throw std::runtime_error("C++ PTC Error: X = (C*H_inv*C^T) 矩阵 Cholesky 分解失败。");
    }

    Vec H_inv_c = solver_H.solve(c);
    if (solver_H.info() != Eigen::Success) throw std::runtime_error("C++ PTC Error: 求解 H_inv_c 失败");
    Vec tmp_vec_for_X = C * H_inv_c + p;
    Vec X_inv_tmp_vec = solver_X.solve(tmp_vec_for_X);
    if (solver_X.info() != Eigen::Success) throw std::runtime_error("C++ PTC Error: 求解 X_inv_tmp_vec 失败");
    Vec hp_part = Ct * X_inv_tmp_vec - c;
    Vec hp = solver_H.solve(hp_part);
    if (solver_H.info() != Eigen::Success) throw std::runtime_error("C++ PTC Error: 求解 hp 失败");

    SpMat Dt = D.transpose();
    SpMat H_inv_Dt = solver_H.solve(Dt);
    if (solver_H.info() != Eigen::Success) throw std::runtime_error("C++ PTC Error: 求解 H_inv_Dt 失败");
    SpMat C_H_inv_Dt = C * H_inv_Dt;
    SpMat X_inv_C_H_inv_Dt = solver_X.solve(C_H_inv_Dt);
    if (solver_X.info() != Eigen::Success) throw std::runtime_error("C++ PTC Error: 求解 X_inv_C_H_inv_Dt 失败");
    SpMat M1 = D * H_inv_Dt - (D * H_inv_Ct) * X_inv_C_H_inv_Dt;
    Vec m2 = D * hp;
    SpMat Gp_Dt = H_inv_Dt - H_inv_Ct * X_inv_C_H_inv_Dt;

    // === 阶段 2: ODE 积分 (RK23) ===
    double t_ode = 0.0;
    Vec lambda_vec = Vec::Zero(q.size());
    double h = h_init;
    int rk_iter = 0;
    int ineq_size = q.size(); 
    Vec k1(ineq_size), k2(ineq_size), k3(ineq_size), k4(ineq_size);
    Vec lambda_next(ineq_size);
    Vec z_k1(ineq_size);
    Vec z_next(ineq_size);

    z_k1 = M1 * lambda_vec + m2;
    k1 = beta * (truncate(z_k1, q) - z_k1);

    while (t_ode < T_ode && rk_iter < max_rk_iter) {
        rk_iter++;
        Vec tmp_lambda_k2 = lambda_vec + 0.5 * h * k1;
        Vec z_k2 = M1 * tmp_lambda_k2 + m2;
        k2 = beta * (truncate(z_k2, q) - z_k2);

        Vec tmp_lambda_k3 = lambda_vec + 0.75 * h * k2;
        Vec z_k3 = M1 * tmp_lambda_k3 + m2;
        k3 = beta * (truncate(z_k3, q) - z_k3);

        lambda_next = lambda_vec + h * (2.0/9.0 * k1 + 1.0/3.0 * k2 + 4.0/9.0 * k3);

        z_next = M1 * lambda_next + m2;
        k4 = beta * (truncate(z_next, q) - z_next);

        Vec err_vec = h * (-5.0/72.0 * k1 + 1.0/12.0 * k2 + 1.0/9.0 * k3 - 1.0/8.0 * k4);
        double err = err_vec.lpNorm<Eigen::Infinity>();

        double lambda_norm = std::max(lambda_next.lpNorm<Eigen::Infinity>(), lambda_vec.lpNorm<Eigen::Infinity>());
        if (lambda_norm < 1e-10) lambda_norm = 1.0;
        double err_tol = atol_ode + rtol_ode * lambda_norm;

        if (err < err_tol) {
            t_ode += h;
            lambda_vec = lambda_next;
            k1 = k4;

            double prim_inf_next = (z_next - truncate(z_next, q)).lpNorm<Eigen::Infinity>();
            if (prim_inf_next <= prim_inf_atol) {
                break;
            }
        }

        double q_step = 0.9;
        if (err > 1e-15) {
            q_step = 0.9 * std::pow(err_tol / err, 1.0/3.0);
            q_step = std::max(0.1, std::min(q_step, 5.0));
        }

        h = std::min(h_max, q_step * h);
        if (t_ode + h > T_ode) { h = T_ode - t_ode; }
        if (h <= 1e-10 * h_init) { break; }
    }

    if (rk_iter >= max_rk_iter) {
         std::cerr << "C++ PTC Warning: Maximum RK iterations (" << max_rk_iter << ") reached." << std::endl;
    }
     if (t_ode >= T_ode && (z_next - truncate(z_next, q)).lpNorm<Eigen::Infinity>() > prim_inf_atol) {
        std::cerr << "C++ PTC Warning: Maximum integration time (T_ode=" << T_ode << ") reached before convergence." << std::endl;
     }

    // === 阶段 3: 解恢复 (论文 Eq. 12a) ===
    Vec lambda_opt = lambda_vec;
    Vec y_opt = Gp_Dt * lambda_opt + hp;

    return y_opt;
}


// --- Pybind11 模块定义 ---
// 模块名 "ptc_solver" 将是 `import ptc_solver` 中的名字
PYBIND11_MODULE(ptc_solver, m) {
    m.doc() = "C++ accelerated PTC solver for sparse MPC"; // 模块文档

    // 定义 "solve" 函数，暴露给 Python
    m.def("solve",
        // 使用 Lambda 函数处理默认参数和类型转换
        [](const SpMat& H, const Vec& c, const SpMat& C, const Vec& p, const SpMat& D, const Vec& q,
           double beta = 1e2, double T_ode = 1e4, double h_init = 1.0, double h_max = 1e3,
           double atol_ode = 1e-2, double rtol_ode = 1e-2, double prim_inf_atol = 1e-4,
           int max_rk_iter = 10000) -> Vec // 明确返回类型为 Eigen::VectorXd
        {
            // 直接调用内部 C++ 函数
            return solve_ptc_sparse_internal(H, c, C, p, D, q, beta, T_ode, h_init, h_max,
                                             atol_ode, rtol_ode, prim_inf_atol, max_rk_iter);
        },
        "Solves the sparse QP problem using PTC (H, c, C, p, D, q)", // 函数文档
        // 定义 Python 端的关键字参数 (kwargs) 和默认值
        py::arg("H"), py::arg("c"), py::arg("C"), py::arg("p"), py::arg("D"), py::arg("q"),
        py::arg("beta") = 1e2,
        py::arg("T_ode") = 1e4,
        py::arg("h_init") = 1.0,
        py::arg("h_max") = 1e3,
        py::arg("atol_ode") = 1e-2,
        py::arg("rtol_ode") = 1e-2,
        py::arg("prim_inf_atol") = 1e-3,
        py::arg("max_rk_iter") = 10000
    );
}