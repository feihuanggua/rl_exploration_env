#pragma once
// Random map generation for RL training.
// Reference: map_generator/src/random_pilar_map.cpp

#include "rl_env/types.h"
#include <vector>
#include <utility>
#include <ctime>
#include <Eigen/Core>

namespace rl_env {

class VoxelMap;

class MapGenerator {
public:
  MapGenerator();
  explicit MapGenerator(const MapGeneratorParams& params);
  ~MapGenerator();

  // Generate a random map and fill the voxel map.
  // Returns the spawn position (center of safe zone).
  Vec3 generate(VoxelMap& voxel_map);

  // Get computed map bounds.
  void getBounds(Vec3& min_bound, Vec3& max_bound) const;

  void setParams(const MapGeneratorParams& params);
  const MapGeneratorParams& getParams() const { return params_; }

private:
  MapGeneratorParams params_;

  void generatePillarMap(VoxelMap& voxel_map, Vec3& spawn_pos);
  void generateMazeMap(VoxelMap& voxel_map, Vec3& spawn_pos);

  bool checkObstaclePlacement(
      const Vec3& pos, double radius,
      const std::vector<std::pair<Vec3, double>>& existing) const;

  // Simple LCG random number generator (deterministic, no external deps)
  struct RNG {
    uint32_t state = 12345;
    void seed(int s) { state = (s == -1) ? (uint32_t)std::time(nullptr) : (uint32_t)s; }
    double uniform(double lo, double hi) {
      state = state * 1103515245u + 12345u;
      return lo + (hi - lo) * (double)(state & 0x7FFFFFFF) / (double)0x7FFFFFFF;
    }
  } rng_;
};

}  // namespace rl_env
