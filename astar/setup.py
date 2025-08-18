from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext

# 定义C++扩展模块
ext_modules = [
    Pybind11Extension(
        "astar_planner",  # 生成的模块名
        ["astar_planner.cpp"],  # C++源文件
        # 可选: 指定C++标准
        # cxx_std=17, 
    ),
]

setup(
    name="astar_planner_module",
    version="1.0.0",
    author="HuangJidong-HITsz",
    description="A C++ A* planner for Python",
    long_description="",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
    python_requires=">=3.7",
)
