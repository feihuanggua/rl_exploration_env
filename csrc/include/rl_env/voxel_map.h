#pragma once
// Sparse voxel occupancy map using unordered_map.
// Reference: plan_env/include/plan_env/sdf_map.h, plan_env/src/sdf_map.cpp
// Key difference: sparse hash map instead of pre-allocated vector<double>.

#include "rl_env/types.h"
#include "rl_env/hash_utils.h"
#include <unordered_map>
#include <vector>
#include <queue>

namespace rl_env {
class RayCaster;
class DepthSensor;
class FrontierDetector;
}
#include <Eigen/Core>

namespace rl_env {

class VoxelMap {
public:
  VoxelMap();
  explicit VoxelMap(const VoxelMapParams& params);
  ~VoxelMap();

  // ===== Lifecycle =====
  void reset();

  // ===== Coordinate conversion (same as SDFMap::posToIndex/indexToPos) =====
  // Reference: sdf_map.h:149-155
  VoxelCoord posToIndex(const Vec3& pos) const;
  Vec3 indexToPos(const VoxelCoord& idx) const;

  // ===== Voxel queries =====
  bool hasVoxel(const VoxelCoord& idx) const;
  VoxelData* getVoxel(const VoxelCoord& idx);
  const VoxelData* getVoxel(const VoxelCoord& idx) const;
  VoxelState getOccupancy(const VoxelCoord& idx) const;
  VoxelState getOccupancy(const Vec3& pos) const;
  bool isOccupied(const Vec3& pos) const;
  bool isInflatedOccupied(const Vec3& pos) const;

  // ===== Direct occupancy manipulation (for map generator) =====
  void setOccupied(const Vec3& pos);
  void setOccupied(const VoxelCoord& idx);
  void setFree(const Vec3& pos);
  void setFree(const VoxelCoord& idx);

  // ===== Point cloud update via raycasting =====
  // Reference: sdf_map.cpp:inputPointCloud
  void updateFromDepthScan(
      const Vec3& sensor_pos,
      const std::vector<Vec3>& hit_points);

  // ===== Inflation (for collision detection) =====
  // Reference: sdf_map.cpp:clearAndInflateLocalMap
  void inflateLocalMap(const Vec3& center, double radius);
  void clearInflation(const Vec3& center, double radius);

  // ===== Observation extraction =====
  // Get local 3D grid around center for neural network input.
  // Output: [3, dz, dy, dx] where channels = occupied/free/unknown (one-hot)
  void getLocalGrid(
      const Vec3& center,
      int half_size_xy, int half_size_z,
      std::vector<float>& grid_data) const;

  // ===== Statistics =====
  size_t getVoxelCount() const;
  size_t getFreeCount() const;
  size_t getOccupiedCount() const;
  double getExplorationProgress(const Vec3& map_min, const Vec3& map_max) const;

  // ===== Parameter access =====
  const VoxelMapParams& getParams() const { return params_; }
  void setParams(const VoxelMapParams& params) { params_ = params; }

  // ===== Map iteration (for frontier detection etc.) =====
  using const_iterator = typename std::unordered_map<VoxelCoord, VoxelData, VoxelHash>::const_iterator;
  const_iterator begin() const { return voxel_map_.begin(); }
  const_iterator end()   const { return voxel_map_.end(); }

  // ===== Internal raycasting (friend access) =====
  friend class RayCaster;
  friend class DepthSensor;
  friend class FrontierDetector;

private:
  // Core data: sparse hash map
  std::unordered_map<VoxelCoord, VoxelData, VoxelHash> voxel_map_;

  // Inflation map for fast collision queries
  std::unordered_map<VoxelCoord, bool, VoxelHash> inflation_map_;

  VoxelMapParams params_;

  // Update cache (reference: sdf_map.cpp cache_voxel_, flag_rayend_)
  struct UpdateCache {
    std::queue<VoxelCoord> cache_queue;
    std::vector<VoxelCoord> hit_voxels;
    std::vector<VoxelCoord> miss_voxels;
    uint8_t raycast_num = 0;

    void reset() { raycast_num++; }
  } update_cache_;

  // Internal methods
  void markRayVoxelsFree(const Vec3& start, const Vec3& end);
  void processUpdateCache();
  VoxelData& getOrCreateVoxel(const VoxelCoord& idx);
};

}  // namespace rl_env
