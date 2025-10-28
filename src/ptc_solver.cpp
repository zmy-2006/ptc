/*
 * src/ptc_solver.cpp
 * [!! 已更新 !!]
 * 1. 增加了 PtcWarmSolver 类，用于缓存 H 矩阵的分解。
 * 2. 原始的 "solve" 函数保持不变 (用于冷启动对比)。
 */

#include <omp.h>
#include <Eigen/Dense>  // <-- 包含密集矩阵
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <vector>
#include <iostream>
#include <cmath>
#include <stdexcept>
#include <chrono>
#include <optional>
#include <utility>
#include <tuple> // <-- 包含 tuple

// Pybind11 头文件
#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include <pybind11/operators.h>
#include <pybind11/complex.h>
#include <pybind11/functional.h>
#include <pybind11/chrono.h>


namespace py = pybind11;

// 使用 Eigen 库的类型
typedef Eigen::SparseMatrix<double> SpMat;
typedef Eigen::VectorXd Vec;
typedef Eigen::MatrixXd Mat;

// --- 辅助函数 ---
inline Vec truncate(const Vec& z, const Vec& b_ineq) {
    return z.cwiseMin(b_ineq);
}

// --- C++ 核心求解函数 (冷启动 - 保持不变) ---
// (你原来的 solve_ptc_sparse_internal 函数... 我们保留它)
std::pair<Vec, Vec> solve_ptc_sparse_cold(
    const SpMat& H, const Vec& c, const SpMat& C, const Vec& p, const SpMat& D, const Vec& q,
    const std::optional<Vec>& lambda_0_opt,
    double beta, double T_ode, double h_init, double h_max,
    double atol_ode, double rtol_ode, double prim_inf_atol,
    int max_rk_iter)
{
    // === 阶段 1: 预计算 (冷启动) ===
    Eigen::SimplicialLLT<SpMat> solver_H;
    solver_H.compute(H); // <-- 昂贵的 H 分解
    if (solver_H.info() != Eigen::Success) {
        throw std::runtime_error("C++ PTC Error: H 矩阵 Cholesky 分解失败。");
    }

    SpMat Ct = C.transpose();
    SpMat H_inv_Ct = solver_H.solve(Ct);
    if (solver_H.info() != Eigen::Success) throw std::runtime_error("C++ PTC Error: 求解 H_inv_Ct 失败");
    SpMat X_matrix = C * H_inv_Ct;

    Eigen::SimplicialLLT<SpMat> solver_X;
    solver_X.compute(X_matrix); // <-- 昂贵的 X 分解
    if (solver_X.info() != Eigen::Success) {
        throw std::runtime_error("C++ PTC Error: X = (C*H_inv*C^T) 矩阵 Cholesky 分解失败。");
    }

    Vec H_inv_c = solver_H.solve(c);
    Vec tmp_vec_for_X = C * H_inv_c + p;
    Vec X_inv_tmp_vec = solver_X.solve(tmp_vec_for_X);
    Vec hp_part = Ct * X_inv_tmp_vec - c;
    Vec hp = solver_H.solve(hp_part);

    SpMat Dt = D.transpose();
    SpMat H_inv_Dt = solver_H.solve(Dt);
    SpMat C_H_inv_Dt = C * H_inv_Dt;
    SpMat X_inv_C_H_inv_Dt = solver_X.solve(C_H_inv_Dt);
    SpMat M1 = D * H_inv_Dt - (D * H_inv_Ct) * X_inv_C_H_inv_Dt;
    Vec m2 = D * hp;
    SpMat Gp_Dt = H_inv_Dt - H_inv_Ct * X_inv_C_H_inv_Dt;

    // === 阶段 2: ODE 积分 (与之前相同) ===
    double t_ode = 0.0;
    Vec lambda_vec;
    int ineq_size = q.size();
    if (lambda_0_opt.has_value() && lambda_0_opt->size() == ineq_size) {
        lambda_vec = *lambda_0_opt;
    } else {
        lambda_vec = Vec::Zero(ineq_size);
    }

    double h = h_init;
    int rk_iter = 0;
    Vec k1(ineq_size), k2(ineq_size), k3(ineq_size), k4(ineq_size);
    Vec lambda_next(ineq_size);
    Vec z_k1(ineq_size);
    Vec z_next(ineq_size);

    z_k1 = M1 * lambda_vec + m2;
    k1 = beta * (truncate(z_k1, q) - z_k1);
    z_next = z_k1;

    while (t_ode < T_ode && rk_iter < max_rk_iter) {
        // ... (完整的 RK23 循环代码, 与你之前的文件相同) ...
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
    // ... (循环结束) ...

    // === 阶段 3: 解恢复 (与之前相同) ===
    Vec y_opt = Gp_Dt * lambda_vec + hp;
    return std::make_pair(y_opt, lambda_vec);
}


// --- [!! 新增 !!] PtcWarmSolver 类 ---
class PtcWarmSolver {
public:
    Eigen::SimplicialLLT<SpMat> solver_H;
    bool is_setup;

    PtcWarmSolver() : is_setup(false) {}

    // 1. Setup 函数 (只分解 H)
    void setup(const SpMat& H) {
        solver_H.compute(H);
        if (solver_H.info() != Eigen::Success) {
            throw std::runtime_error("C++ PTC WarmSolver Error: H 矩阵 Cholesky 分解失败。");
        }
        is_setup = true;
    }

    // 2. Solve 函数 (重用 H 分解, 实时分解 X)
    std::pair<Vec, Vec> solve(
        const Vec& c, const SpMat& C, const Vec& p, const SpMat& D, const Vec& q,
        const std::optional<Vec>& lambda_0_opt,
        double beta, double T_ode, double h_init, double h_max,
        double atol_ode, double rtol_ode, double prim_inf_atol,
        int max_rk_iter)
    {
        if (!is_setup) {
            throw std::runtime_error("C++ PTC WarmSolver Error: 必须先调用 setup()。");
        }

        // === 阶段 1: 预计算 (暖启动) ===
        // [!! 优化 !!] H 的分解已被缓存 (this->solver_H)
        SpMat Ct = C.transpose();
        SpMat H_inv_Ct = this->solver_H.solve(Ct); // <-- 重用 H 分解
        SpMat X_matrix = C * H_inv_Ct;

        Eigen::SimplicialLLT<SpMat> solver_X;
        solver_X.compute(X_matrix); // <-- 昂贵的 X 分解 (必须每帧都做)
        if (solver_X.info() != Eigen::Success) {
            throw std::runtime_error("C++ PTC Error: X = (C*H_inv*C^T) 矩阵 Cholesky 分解失败。");
        }

        Vec H_inv_c = this->solver_H.solve(c); // <-- 重用 H 分解
        Vec tmp_vec_for_X = C * H_inv_c + p;
        Vec X_inv_tmp_vec = solver_X.solve(tmp_vec_for_X);
        Vec hp_part = Ct * X_inv_tmp_vec - c;
        Vec hp = this->solver_H.solve(hp_part); // <-- 重用 H 分解

        SpMat Dt = D.transpose();
        SpMat H_inv_Dt = this->solver_H.solve(Dt); // <-- 重用 H 分解
        SpMat C_H_inv_Dt = C * H_inv_Dt;
        SpMat X_inv_C_H_inv_Dt = solver_X.solve(C_H_inv_Dt);
        SpMat M1 = D * H_inv_Dt - (D * H_inv_Ct) * X_inv_C_H_inv_Dt;
        Vec m2 = D * hp;
        SpMat Gp_Dt = H_inv_Dt - H_inv_Ct * X_inv_C_H_inv_Dt;

        // === 阶段 2: ODE 积分 (与冷启动完全相同) ===
        double t_ode = 0.0;
        Vec lambda_vec;
        int ineq_size = q.size();
        if (lambda_0_opt.has_value() && lambda_0_opt->size() == ineq_size) {
            lambda_vec = *lambda_0_opt;
        } else {
            lambda_vec = Vec::Zero(ineq_size);
        }

        double h = h_init;
        int rk_iter = 0;
        Vec k1(ineq_size), k2(ineq_size), k3(ineq_size), k4(ineq_size);
        Vec lambda_next(ineq_size);
        Vec z_k1(ineq_size);
        Vec z_next(ineq_size);

        z_k1 = M1 * lambda_vec + m2;
        k1 = beta * (truncate(z_k1, q) - z_k1);
        z_next = z_k1;

        while (t_ode < T_ode && rk_iter < max_rk_iter) {
            // ... (完整的 RK23 循环代码, 与冷启动相同) ...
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
        // ... (循环结束) ...

        // === 阶段 3: 解恢复 (与冷启动相同) ===
        Vec y_opt = Gp_Dt * lambda_vec + hp;
        return std::make_pair(y_opt, lambda_vec);
    }
};


// --- Pybind11 模块定义 ---
PYBIND11_MODULE(ptc_solver, m) {
    m.doc() = "C++ accelerated PTC solver for sparse MPC";

    // 绑定 1: 原始的 "solve" 函数 (冷启动)
    m.def("solve_cold",
        &solve_ptc_sparse_cold,
        "Solves the QP using COLD START (re-decomposes H and X every time)",
        py::arg("H"), py::arg("c"), py::arg("C"), py::arg("p"), py::arg("D"), py::arg("q"),
        py::arg("lambda_0") = py::none(),
        py::arg("beta") = 1e2, py::arg("T_ode") = 1e4, py::arg("h_init") = 1.0, py::arg("h_max") = 1e3,
        py::arg("atol_ode") = 1e-2, py::arg("rtol_ode") = 1e-2, py::arg("prim_inf_atol") = 1e-4,
        py::arg("max_rk_iter") = 10000
    );

    // 绑定 2: [!! 新增 !!] PtcWarmSolver 类
    py::class_<PtcWarmSolver>(m, "PtcWarmSolver")
        .def(py::init<>())
        .def("setup", &PtcWarmSolver::setup,
             "Pre-computes and caches the Cholesky decomposition of H.",
             py::arg("H"))
        .def("solve", &PtcWarmSolver::solve,
             "Solves the QP using the cached H decomposition (WARM H START).",
             py::arg("c"), py::arg("C"), py::arg("p"), py::arg("D"), py::arg("q"),
             py::arg("lambda_0") = py::none(),
             py::arg("beta") = 1e2, py::arg("T_ode") = 1e4, py::arg("h_init") = 1.0, py::arg("h_max") = 1e3,
             py::arg("atol_ode") = 1e-2, py::arg("rtol_ode") = 1e-2, py::arg("prim_inf_atol") = 1e-4,
             py::arg("max_rk_iter") = 10000
        );
}