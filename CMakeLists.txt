cmake_minimum_required(VERSION 3.14)
project(rl_env_core LANGUAGES CXX)

# Compatibility with cmake 4.x
if(POLICY CMP0148)
    cmake_policy(SET CMP0148 OLD)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

# ===== Dependencies =====
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(pybind11 REQUIRED)

# Optional: OpenMP for parallel depth rendering
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP found - enabling parallel depth rendering")
endif()

# ===== Source directory =====
set(CSRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/csrc)

# ===== Include directories =====
include_directories(
    ${CSRC_DIR}/include
    ${EIGEN3_INCLUDE_DIR}
)

# ===== Build shared library =====
pybind11_add_module(rl_env_core SHARED
    ${CSRC_DIR}/src/ray_caster.cpp
    ${CSRC_DIR}/src/voxel_map.cpp
    ${CSRC_DIR}/src/depth_sensor.cpp
    ${CSRC_DIR}/src/uav_dynamics.cpp
    ${CSRC_DIR}/src/map_generator.cpp
    ${CSRC_DIR}/src/frontier_detector.cpp
    ${CSRC_DIR}/src/rl_engine.cpp
)

target_include_directories(rl_env_core PRIVATE
    ${CSRC_DIR}/include
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(rl_env_core PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(rl_env_core PRIVATE USE_OPENMP)
endif()

# Optimization flags
target_compile_options(rl_env_core PRIVATE -O3 -DNDEBUG)
