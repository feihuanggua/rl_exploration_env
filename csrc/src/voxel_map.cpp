// Sparse voxel occupancy map implementation.
// Reference: plan_env/src/sdf_map.cpp

#include "rl_env/voxel_map.h"
#include "rl_env/ray_caster.h"
#include "rl_env/depth_sensor.h"
#include <cmath>
#include <ctime>
#include <algorithm>
#include <limits>

namespace rl_env {

VoxelMap::VoxelMap() : params_() {}

VoxelMap::VoxelMap(const VoxelMapParams& params) : params_(params) {}

VoxelMap::~VoxelMap() {}

void VoxelMap::reset() {
  voxel_map_.clear();
  inflation_map_.clear();
  update_cache_.cache_queue = std::queue<VoxelCoord>();
  update_cache_.hit_voxels.clear();
  update_cache_.miss_voxels.clear();
  update_cache_.raycast_num = 0;
}

// Coordinate conversion (reference: sdf_map.h:149-155)
VoxelCoord VoxelMap::posToIndex(const Vec3& pos) const {
  return VoxelCoord(
    static_cast<int>(std::floor(pos.x() / params_.resolution)),
    static_cast<int>(std::floor(pos.y() / params_.resolution)),
    static_cast<int>(std::floor(pos.z() / params_.resolution))
  );
}

Vec3 VoxelMap::indexToPos(const VoxelCoord& idx) const {
  return Vec3(
    (idx[0] + 0.5) * params_.resolution,
    (idx[1] + 0.5) * params_.resolution,
    (idx[2] + 0.5) * params_.resolution
  );
}

// ===== Voxel queries =====

bool VoxelMap::hasVoxel(const VoxelCoord& idx) const {
  return voxel_map_.find(idx) != voxel_map_.end();
}

VoxelData* VoxelMap::getVoxel(const VoxelCoord& idx) {
  auto it = voxel_map_.find(idx);
  return (it != voxel_map_.end()) ? &it->second : nullptr;
}

const VoxelData* VoxelMap::getVoxel(const VoxelCoord& idx) const {
  auto it = voxel_map_.find(idx);
  return (it != voxel_map_.end()) ? &it->second : nullptr;
}

VoxelState VoxelMap::getOccupancy(const VoxelCoord& idx) const {
  auto it = voxel_map_.find(idx);
  if (it == voxel_map_.end()) return VoxelState::UNKNOWN;
  return it->second.state;
}

VoxelState VoxelMap::getOccupancy(const Vec3& pos) const {
  return getOccupancy(posToIndex(pos));
}

bool VoxelMap::isOccupied(const Vec3& pos) const {
  auto it = voxel_map_.find(posToIndex(pos));
  return (it != voxel_map_.end() && it->second.state == VoxelState::OCCUPIED);
}

bool VoxelMap::isInflatedOccupied(const Vec3& pos) const {
  auto it = inflation_map_.find(posToIndex(pos));
  return (it != inflation_map_.end() && it->second);
}

// ===== Direct occupancy manipulation =====

void VoxelMap::setOccupied(const VoxelCoord& idx) {
  auto& voxel = getOrCreateVoxel(idx);
  voxel.log_odds = params_.min_occupancy_log;
  voxel.state = VoxelState::OCCUPIED;
}

void VoxelMap::setOccupied(const Vec3& pos) {
  setOccupied(posToIndex(pos));
}

void VoxelMap::setFree(const VoxelCoord& idx) {
  auto& voxel = getOrCreateVoxel(idx);
  voxel.log_odds = params_.clamp_min_log;
  voxel.state = VoxelState::FREE;
}

void VoxelMap::setFree(const Vec3& pos) {
  setFree(posToIndex(pos));
}

// ===== Point cloud update via raycasting =====
// Reference: sdf_map.cpp:298-389 inputPointCloud

void VoxelMap::updateFromDepthScan(
    const Vec3& sensor_pos,
    const std::vector<Vec3>& hit_points) {

  if (hit_points.empty()) return;
  update_cache_.raycast_num++;

  RayCaster caster;
  caster.setParams(params_.resolution, Vec3::Zero());

  // Track ray endpoints for deduplication
  std::unordered_map<VoxelCoord, uint8_t, VoxelHash> rayend_flags;

  for (const auto& pt_w : hit_points) {
    Vec3 end_pt = pt_w;
    bool is_hit = true;

    double length = (end_pt - sensor_pos).norm();
    if (length > params_.max_ray_length) {
      end_pt = sensor_pos + (end_pt - sensor_pos).normalized() * params_.max_ray_length;
      is_hit = false;
    }

    VoxelCoord end_idx = posToIndex(end_pt);

    // Cache the endpoint (hit=1, miss=0)
    // Reference: sdf_map.cpp:376-386 setCacheOccupancy + processCache logic
    if (is_hit) {
      update_cache_.hit_voxels.push_back(end_idx);
    } else {
      update_cache_.miss_voxels.push_back(end_idx);
    }

    // Raycasting deduplication (reference: sdf_map.cpp:346-349)
    auto [it, inserted] = rayend_flags.try_emplace(end_idx, update_cache_.raycast_num);
    if (!inserted && it->second == update_cache_.raycast_num) {
      continue;  // Already cast a ray to this endpoint this frame
    }
    it->second = update_cache_.raycast_num;

    // Cast ray from sensor to endpoint, mark all intermediate voxels as free
    // Reference: sdf_map.cpp:351-353
    caster.setInput(end_pt, sensor_pos);
    VoxelCoord idx;
    caster.nextId(idx);  // Skip first voxel (the endpoint itself)
    while (caster.nextId(idx)) {
      update_cache_.miss_voxels.push_back(idx);
    }
  }

  // Process the update cache (reference: sdf_map.cpp:372-386)
  processUpdateCache();
}

// ===== Inflation =====
// Reference: sdf_map.cpp:408-516 clearAndInflateLocalMap

void VoxelMap::inflateLocalMap(const Vec3& center, double radius) {
  int inf_step = static_cast<int>(std::ceil(params_.obstacles_inflation / params_.resolution));

  VoxelCoord min_idx = posToIndex(center - Vec3(radius, radius, radius));
  VoxelCoord max_idx = posToIndex(center + Vec3(radius, radius, radius));

  // Clear inflation in local range
  for (int x = min_idx[0]; x <= max_idx[0]; ++x)
    for (int y = min_idx[1]; y <= max_idx[1]; ++y)
      for (int z = min_idx[2]; z <= max_idx[2]; ++z) {
        VoxelCoord idx(x, y, z);
        auto it = inflation_map_.find(idx);
        if (it != inflation_map_.end()) it->second = false;
      }

  // Re-inflate from occupied voxels
  for (int x = min_idx[0]; x <= max_idx[0]; ++x)
    for (int y = min_idx[1]; y <= max_idx[1]; ++y)
      for (int z = min_idx[2]; z <= max_idx[2]; ++z) {
        VoxelCoord idx(x, y, z);
        if (isOccupied(indexToPos(idx))) {
          for (int ix = -inf_step; ix <= inf_step; ++ix)
            for (int iy = -inf_step; iy <= inf_step; ++iy)
              for (int iz = -inf_step; iz <= inf_step; ++iz) {
                VoxelCoord inf_pt(x + ix, y + iy, z + iz);
                inflation_map_[inf_pt] = true;
              }
        }
      }
}

void VoxelMap::clearInflation(const Vec3& center, double radius) {
  VoxelCoord min_idx = posToIndex(center - Vec3(radius, radius, radius));
  VoxelCoord max_idx = posToIndex(center + Vec3(radius, radius, radius));

  for (int x = min_idx[0]; x <= max_idx[0]; ++x)
    for (int y = min_idx[1]; y <= max_idx[1]; ++y)
      for (int z = min_idx[2]; z <= max_idx[2]; ++z) {
        inflation_map_.erase(VoxelCoord(x, y, z));
      }
}

// ===== Local grid extraction for observation =====

void VoxelMap::getLocalGrid(
    const Vec3& center,
    int half_size_xy, int half_size_z,
    std::vector<float>& grid_data) const {

  // Output: [3, dz, dy, dx] channels = occupied(1), free(2), unknown(0)
  int dx_size = 2 * half_size_xy + 1;
  int dy_size = 2 * half_size_xy + 1;
  int dz_size = 2 * half_size_z + 1;
  grid_data.resize(3 * dz_size * dy_size * dx_size, 0.0f);

  VoxelCoord center_idx = posToIndex(center);

  for (int dz = -half_size_z; dz <= half_size_z; ++dz)
    for (int dy = -half_size_xy; dy <= half_size_xy; ++dy)
      for (int dx = -half_size_xy; dx <= half_size_xy; ++dx) {
        VoxelCoord idx = center_idx + VoxelCoord(dx, dy, dz);
        int ix = dx + half_size_xy;
        int iy = dy + half_size_xy;
        int iz = dz + half_size_z;

        VoxelState state = getOccupancy(idx);
        int channel = static_cast<int>(state);  // UNKNOWN=0, FREE=1, OCCUPIED=2
        grid_data[channel * dz_size * dy_size * dx_size + iz * dy_size * dx_size + iy * dx_size + ix] = 1.0f;
      }
}

// ===== Statistics =====

size_t VoxelMap::getVoxelCount() const { return voxel_map_.size(); }

size_t VoxelMap::getFreeCount() const {
  size_t count = 0;
  for (const auto& [idx, data] : voxel_map_) {
    if (data.state == VoxelState::FREE) count++;
  }
  return count;
}

size_t VoxelMap::getOccupiedCount() const {
  size_t count = 0;
  for (const auto& [idx, data] : voxel_map_) {
    if (data.state == VoxelState::OCCUPIED) count++;
  }
  return count;
}

double VoxelMap::getExplorationProgress(const Vec3& map_min, const Vec3& map_max) const {
  // Total explorable voxels = map volume in voxel units
  VoxelCoord min_idx = posToIndex(map_min);
  VoxelCoord max_idx = posToIndex(map_max);
  long long total_voxels = (max_idx[0] - min_idx[0] + 1LL)
                        * (max_idx[1] - min_idx[1] + 1LL)
                        * (max_idx[2] - min_idx[2] + 1LL);

  // Count known (non-unknown) voxels: free + occupied
  long long known = 0;
  for (const auto& [idx, data] : voxel_map_) {
    if (idx[0] >= min_idx[0] && idx[0] <= max_idx[0] &&
        idx[1] >= min_idx[1] && idx[1] <= max_idx[1] &&
        idx[2] >= min_idx[2] && idx[2] <= max_idx[2] &&
        data.state != VoxelState::UNKNOWN) {
      known++;
    }
  }

  if (total_voxels == 0) return 0.0;
  return static_cast<double>(known) / total_voxels;
}

// ===== Private methods =====

VoxelData& VoxelMap::getOrCreateVoxel(const VoxelCoord& idx) {
  return voxel_map_[idx];  // default-constructs if not present
}

void VoxelMap::processUpdateCache() {
  // Process hit voxels (reference: sdf_map.cpp:376-386)
  for (const auto& idx : update_cache_.hit_voxels) {
    auto& voxel = getOrCreateVoxel(idx);
    // If this voxel was previously unknown, set to occupied immediately
    if (voxel.state == VoxelState::UNKNOWN) {
      voxel.log_odds = params_.min_occupancy_log;
      voxel.state = VoxelState::OCCUPIED;
    } else {
      // Update with log-odds
      voxel.log_odds = std::min(voxel.log_odds + params_.prob_hit_log, params_.clamp_max_log);
      voxel.state = (voxel.log_odds > params_.min_occupancy_log) ?
                     VoxelState::OCCUPIED : VoxelState::FREE;
    }
  }

  // Process miss voxels (free along rays)
  for (const auto& idx : update_cache_.miss_voxels) {
    auto& voxel = getOrCreateVoxel(idx);
    // Don't overwrite occupied with miss
    if (voxel.state == VoxelState::OCCUPIED) continue;

    voxel.log_odds = std::max(voxel.log_odds + params_.prob_miss_log, params_.clamp_min_log);
    voxel.state = (voxel.log_odds > params_.min_occupancy_log) ?
                   VoxelState::OCCUPIED : VoxelState::FREE;
  }

  // Clear caches
  update_cache_.hit_voxels.clear();
  update_cache_.miss_voxels.clear();
}

}  // namespace rl_env
