#pragma once
// Hash function for Eigen::Vector3i keys in unordered_map.
// Reference: path_searching/include/path_searching/matrix_hash.h
// Optimized for fixed 3-element vectors (unrolled loop).

#include <Eigen/Core>
#include <functional>
#include <cstddef>

namespace rl_env {

struct VoxelHash {
  std::size_t operator()(const Eigen::Vector3i& key) const {
    // Boost-style hash combine, unrolled for Vector3i
    std::size_t seed = 0;
    const std::hash<int> hasher{};

    seed ^= hasher(key[0]) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    seed ^= hasher(key[1]) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    seed ^= hasher(key[2]) + 0x9e3779b9 + (seed << 6) + (seed >> 2);

    return seed;
  }
};

}  // namespace rl_env
