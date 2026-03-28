// Simplified frontier detection for RL reward/observation.
// Reference: active_perception/src/frontier_finder.cpp (BFS search)
// Frontier = FREE voxel with at least one UNKNOWN 6-neighbor.

#include "rl_env/frontier_detector.h"
#include "rl_env/voxel_map.h"
#include <queue>
#include <unordered_set>
#include <cmath>
#include <algorithm>

namespace rl_env {

FrontierDetector::FrontierDetector() {}
FrontierDetector::~FrontierDetector() {}

std::vector<Vec3> FrontierDetector::detectFrontiers(
    const VoxelMap& voxel_map,
    int max_frontiers) const {

  std::vector<Vec3> frontier_centers;
  std::unordered_set<VoxelCoord, VoxelHash> visited;
  std::queue<VoxelCoord> bfs_queue;

  // BFS frontier search (reference: frontier_finder.cpp expandFrontier)
  // Seed: all FREE voxels adjacent to UNKNOWN
  for (auto it = voxel_map.begin(); it != voxel_map.end(); ++it) {
    const auto& idx = it->first;
    if (it->second.state != VoxelState::FREE) continue;
    if (visited.count(idx)) continue;

    // Check 6-neighbors for UNKNOWN
    bool has_unknown = false;
    for (int d = 0; d < 6; ++d) {
      VoxelCoord neighbor = idx + VoxelCoord(SIX_DIRS[d][0], SIX_DIRS[d][1], SIX_DIRS[d][2]);
      if (voxel_map.getOccupancy(neighbor) == VoxelState::UNKNOWN) {
        has_unknown = true;
        break;
      }
    }
    if (!has_unknown) continue;

    // BFS expansion to form frontier cluster
    bfs_queue.push(idx);
    visited.insert(idx);
    Vec3 cluster_center = Vec3::Zero();
    int cluster_size = 0;
    int max_expand = 500;  // limit cluster size

    while (!bfs_queue.empty() && cluster_size < max_expand) {
      VoxelCoord current = bfs_queue.front();
      bfs_queue.pop();
      cluster_center += voxel_map.indexToPos(current);
      cluster_size++;

      // 26-neighbor expansion
      for (int d = 0; d < 26; ++d) {
        VoxelCoord neighbor = current + VoxelCoord(
          TWENTY_SIX_DIRS[d][0], TWENTY_SIX_DIRS[d][1], TWENTY_SIX_DIRS[d][2]);
        if (visited.count(neighbor)) continue;
        if (voxel_map.getOccupancy(neighbor) != VoxelState::FREE) continue;

        // Check if this free voxel is adjacent to unknown
        bool adj_unknown = false;
        for (int dd = 0; dd < 6; ++dd) {
          VoxelCoord nn = neighbor + VoxelCoord(SIX_DIRS[dd][0], SIX_DIRS[dd][1], SIX_DIRS[dd][2]);
          if (voxel_map.getOccupancy(nn) == VoxelState::UNKNOWN) {
            adj_unknown = true;
            break;
          }
        }
        if (!adj_unknown) continue;

        visited.insert(neighbor);
        bfs_queue.push(neighbor);
      }
    }

    if (cluster_size >= 5) {  // minimum cluster size threshold
      cluster_center /= cluster_size;
      frontier_centers.push_back(cluster_center);
      if (static_cast<int>(frontier_centers.size()) >= max_frontiers) break;
    }
  }

  return frontier_centers;
}

std::tuple<bool, Vec3, double> FrontierDetector::getNearestFrontier(
    const VoxelMap& voxel_map,
    const Vec3& pos) const {

  double best_dist = std::numeric_limits<double>::max();
  Vec3 best_pos;

  VoxelCoord center = voxel_map.posToIndex(pos);
  int search_radius = 80;  // 8m at 0.1m resolution

  // Expanding ring search
  for (int r = 1; r <= search_radius && r * 0.1 < best_dist; ++r) {
    // Check the outer shell only (Manhattan distance = r)
    for (int dx = -r; dx <= r; ++dx) {
      for (int dy = -r; dy <= r; ++dy) {
        // Only check voxels on the xy-ring at distance r
        if (std::abs(dx) != r && std::abs(dy) != r &&
            !(std::abs(dx) == r || std::abs(dy) == r)) continue;
        if (std::abs(dx) != r && std::abs(dy) != r) continue;

        // Check a few z levels around flight height
        for (int dz = -2; dz <= 2; ++dz) {
          VoxelCoord idx = center + VoxelCoord(dx, dy, dz);
          VoxelState state = voxel_map.getOccupancy(idx);
          if (state != VoxelState::FREE) continue;

          // Check 6-neighbors for UNKNOWN (frontier condition)
          bool has_unknown = false;
          for (int d = 0; d < 6; ++d) {
            VoxelCoord neighbor = idx + VoxelCoord(SIX_DIRS[d][0], SIX_DIRS[d][1], SIX_DIRS[d][2]);
            if (voxel_map.getOccupancy(neighbor) == VoxelState::UNKNOWN) {
              has_unknown = true;
              break;
            }
          }

          if (has_unknown) {
            Vec3 vox_pos = voxel_map.indexToPos(idx);
            double dist = (vox_pos - pos).norm();
            if (dist < best_dist) {
              best_dist = dist;
              best_pos = vox_pos;
            }
          }
        }
      }
    }
  }

  if (best_dist < std::numeric_limits<double>::max()) {
    return {true, best_pos, best_dist};
  }
  return {false, Vec3::Zero(), 0.0};
}

int FrontierDetector::countFrontierVoxels(const VoxelMap& voxel_map) const {
  int count = 0;
  for (auto it = voxel_map.begin(); it != voxel_map.end(); ++it) {
    if (it->second.state != VoxelState::FREE) continue;

    const auto& idx = it->first;
    for (int d = 0; d < 6; ++d) {
      VoxelCoord neighbor = idx + VoxelCoord(SIX_DIRS[d][0], SIX_DIRS[d][1], SIX_DIRS[d][2]);
      if (voxel_map.getOccupancy(neighbor) == VoxelState::UNKNOWN) {
        count++;
        break;
      }
    }
  }
  return count;
}

}  // namespace rl_env
