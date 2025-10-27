# PTC-Solver MPC Project

这是一个基于 C++ (Eigen / Pybind11) 加速的 PTC 求解器，用于运动学模型的 MPC 控制。

## 依赖

- Python 3.7+
- numpy, scipy, osqp, matplotlib
- pybind11
- Eigen (3.4+)

## 编译

1.  请从 [Eigen 官网](http://eigen.tuxfamily.org) 下载 Eigen 库。
2.  将其解压到项目根目录下的 `vendor/` 文件夹中。
    (确保 `vendor/Eigen/Core` 路径存在)
3.  运行编译:
    ```bash
    python setup.py build_ext --inplace
    ```

## 运行

```bash
python prove.py
```
