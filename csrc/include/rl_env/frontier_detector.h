#pragma once
// Simplified frontier detection for reward shaping and observation.
// Reference: active_perception/src/frontier_finder.cpp (BFS search)

#include "rl_env/types.h"
#include <vector>
#include <Eigen/Core>

namespace rl_env {

class VoxelMap;

class FrontierDetector {
public:
  FrontierDetector();
  ~FrontierDetector();

  // Detect frontier voxels: FREE cells adjacent to UNKNOWN cells.
  // Returns frontier center positions.
  std::vector<Vec3> detectFrontiers(
      const VoxelMap& voxel_map,
      int max_frontiers = 50) const;

  // Find the nearest frontier from a given position.
  // Returns (found, position, distance).
  std::tuple<bool, Vec3, double> getNearestFrontier(
      const VoxelMap& voxel_map,
      const Vec3& pos) const;

  // Count total frontier voxels (proxy for exploration potential).
  int countFrontierVoxels(const VoxelMap& voxel_map) const;

private:
  static constexpr int SIX_DIRS[6][3] = {
    {1,0,0}, {-1,0,0}, {0,1,0}, {0,-1,0}, {0,0,1}, {0,0,-1}
  };
  static constexpr int TWENTY_SIX_DIRS[26][3] = {
    {-1,-1,-1},{0,-1,-1},{1,-1,-1},{-1,0,-1},{0,0,-1},{1,0,-1},{-1,1,-1},{0,1,-1},{1,1,-1},
    {-1,-1, 0},{0,-1, 0},{1,-1, 0},{-1,0, 0},{              1,0, 0},{-1,1, 0},{0,1, 0},{1,1, 0},
    {-1,-1, 1},{0,-1, 1},{1,-1, 1},{-1,0, 1},{0,0, 1},{1,0, 1},{-1,1, 1},{0,1, 1},{1,1, 1}
  };
};

}  // namespace rl_env
