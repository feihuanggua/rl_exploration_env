from setuptools import setup, find_packages
from pybind11.setup_helpers import Pybind11Extension, build_ext
import os

ext_modules = [
    Pybind11Extension(
        "rl_env_core",
        [os.path.join("csrc", "src", f) for f in [
            "ray_caster.cpp",
            "voxel_map.cpp",
            "depth_sensor.cpp",
            "uav_dynamics.cpp",
            "map_generator.cpp",
            "frontier_detector.cpp",
            "rl_engine.cpp",
        ]],
        include_dirs=[os.path.join("csrc", "include")],
        extra_compile_args=["-O3", "-march=native", "-fopenmp"],
        extra_link_args=["-fopenmp"],
        language="c++17",
    ),
]

setup(
    name="rl_exploration_env",
    version="0.1.0",
    description="RACER-based RL exploration environment for UAV swarms",
    packages=find_packages(where="python"),
    package_dir={"": "python"},
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    python_requires=">=3.8",
    install_requires=[
        "gymnasium>=0.28.0",
        "pettingzoo>=1.24.0",
        "numpy>=1.21.0",
        "pyyaml>=6.0",
    ],
)
