# setup.py
# 用于编译 C++ PTC 求解器 (ptc_solver)
# [!! 已更新 - 支持 OpenMP !!]

import sys
from setuptools import setup, Extension
import pybind11 # 确保已安装: pip install pybind11
import os

# --- 配置 Eigen 路径 ---
eigen_include_dir = 'vendor'

# --- 检查 Eigen 路径 ---
eigen_core_path = os.path.join(eigen_include_dir, 'Eigen', 'Core')
if not os.path.exists(eigen_core_path):
    print("="*50)
    print(f"错误: 未在 '{eigen_include_dir}/Eigen/Core' 找到 Eigen 核心头文件。")
    print("请确保 Eigen 库已下载并解压到 'vendor/' 目录下，")
    print("使得 'vendor/Eigen/Core' 文件存在。")
    print("您可以从 http://eigen.tuxfamily.org 下载 Eigen。")
    print("="*50)
    sys.exit(1)


# --- 编译器和平台特定设置 ---
# [!! 关键修改 !!] 添加了 '-fopenmp' 以启用 OpenMP
extra_compile_args = ['-std=c++17', '-O3', '-DNDEBUG', '-fopenmp'] 
extra_link_args = []

if sys.platform == 'darwin': # macOS 特殊处理
    extra_compile_args += ['-stdlib=libc++', '-mmacosx-version-min=10.14']
    # [!! 关键修改 !!] macOS 链接时也需要 -fopenmp
    extra_link_args += ['-stdlib=libc++', '-mmacosx-version-min=10.14', '-fopenmp'] 
elif sys.platform == 'win32': # Windows 特殊处理
    # [!! 关键修改 !!] Windows 上的 OpenMP 标志是 /openmp
    extra_compile_args = ['/std:c++17', '/O2', '/DNDEBUG', '/EHsc', '/openmp']
    extra_link_args += ['/openmp']


# --- 定义 C++ 扩展模块 ---
ext_modules = [
    Extension(
        'ptc_solver',
        ['src/ptc_solver.cpp'],
        include_dirs=[
            pybind11.get_include(),
            eigen_include_dir      
        ],
        language='c++',
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args
    ),
]

# --- 运行 setup ---
setup(
    name='ptc_solver',
    version='1.0.0',
    description='C++ accelerated PTC solver for sparse MPC (OpenMP enabled)',
    ext_modules=ext_modules,
    zip_safe=False,
    python_requires='>=3.7',
)