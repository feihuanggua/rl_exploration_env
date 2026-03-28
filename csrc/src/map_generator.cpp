// Random map generation for RL training.
// Reference: map_generator/src/random_pilar_map.cpp

#include "rl_env/map_generator.h"
#include "rl_env/voxel_map.h"
#include <cmath>
#include <algorithm>
#include <ctime>

namespace rl_env {

MapGenerator::MapGenerator() : params_() {
  rng_.seed(params_.seed);
}

MapGenerator::MapGenerator(const MapGeneratorParams& params) : params_(params) {
  rng_.seed(params_.seed);
}

MapGenerator::~MapGenerator() {}

void MapGenerator::setParams(const MapGeneratorParams& params) {
  params_ = params;
  rng_.seed(params_.seed);
}

Vec3 MapGenerator::generate(VoxelMap& voxel_map) {
  rng_.seed(params_.seed);

  switch (params_.map_type) {
    case 1: {
      Vec3 spawn;
      generateMazeMap(voxel_map, spawn);
      return spawn;
    }
    default: {
      Vec3 spawn;
      generatePillarMap(voxel_map, spawn);
      return spawn;
    }
  }
}

void MapGenerator::getBounds(Vec3& min_bound, Vec3& max_bound) const {
  double half_x = params_.x_size / 2.0;
  double half_y = params_.y_size / 2.0;
  min_bound = Vec3(-half_x, -half_y, 0.0);
  max_bound = Vec3(half_x, half_y, params_.z_size);
}

// Reference: random_pilar_map.cpp
void MapGenerator::generatePillarMap(VoxelMap& voxel_map, Vec3& spawn_pos) {
  voxel_map.reset();

  // Generate boundary walls
  double half_x = params_.x_size / 2.0;
  double half_y = params_.y_size / 2.0;
  double res = voxel_map.getParams().resolution;

  // Spawn at center
  spawn_pos = Vec3(0.0, 0.0, 1.0);

  // Track placed obstacles for collision checking
  std::vector<std::pair<Vec3, double>> obstacles;

  // Place random pillar obstacles
  for (int i = 0; i < params_.num_obstacles; ++i) {
    for (int retry = 0; retry < 30; ++retry) {
      double radius = rng_.uniform(params_.min_radius, params_.max_radius);
      double x = rng_.uniform(-half_x + radius + 1.0, half_x - radius - 1.0);
      double y = rng_.uniform(-half_y + radius + 1.0, half_y - radius - 1.0);
      Vec3 center(x, y, params_.obstacle_height / 2.0);

      // Check safe zone (spawn area)
      if ((center - spawn_pos).head<2>().norm() < params_.safe_zone_radius + radius) {
        continue;
      }

      // Check collision with existing obstacles
      if (checkObstaclePlacement(center, radius, obstacles)) {
        continue;
      }

      // Place obstacle voxels
      int vox_radius = static_cast<int>(std::ceil(radius / res));
      int vox_height = static_cast<int>(std::ceil(params_.obstacle_height / res));
      VoxelCoord center_idx = voxel_map.posToIndex(center);

      for (int dz = -vox_height / 2; dz <= vox_height / 2; ++dz)
        for (int dx = -vox_radius; dx <= vox_radius; ++dx)
          for (int dy = -vox_radius; dy <= vox_radius; ++dy) {
            // Circular cross-section
            double dist_xy = std::sqrt((double)(dx * dx + dy * dy)) * res;
            if (dist_xy <= radius) {
              VoxelCoord idx = center_idx + VoxelCoord(dx, dy, dz);
              voxel_map.setOccupied(idx);
            }
          }

      obstacles.emplace_back(center, radius);
      break;
    }
  }

  // Inflate the map around spawn area for initial collision safety
  voxel_map.inflateLocalMap(spawn_pos, params_.safe_zone_radius + 2.0);
}

void MapGenerator::generateMazeMap(VoxelMap& voxel_map, Vec3& spawn_pos) {
  voxel_map.reset();

  double half_x = params_.x_size / 2.0;
  double half_y = params_.y_size / 2.0;
  double res = voxel_map.getParams().resolution;
  double wall_thickness = 0.15;  // 15cm walls
  int vox_wall = static_cast<int>(std::ceil(wall_thickness / res));

  spawn_pos = Vec3(0.0, 0.0, 1.0);

  // Generate a simple grid-based maze with random wall removal
  int cell_size_vox = static_cast<int>(4.0 / res);  // 4m cells
  int grid_nx = static_cast<int>(params_.x_size / (cell_size_vox * res));
  int grid_ny = static_cast<int>(params_.y_size / (cell_size_vox * res));
  if (grid_nx % 2 == 0) grid_nx--;
  if (grid_ny % 2 == 0) grid_ny--;

  // Place horizontal walls with random gaps
  for (int gy = 2; gy < grid_ny; gy += 2) {
    for (int gx = 0; gx < grid_nx; ++gx) {
      // Random chance to skip this wall segment (create passage)
      if (rng_.uniform(0.0, 1.0) < 0.3) continue;

      Vec3 wall_center = Vec3(
        -half_x + (gx + 0.5) * cell_size_vox * res,
        -half_y + gy * cell_size_vox * res,
        params_.obstacle_height / 2.0
      );

      // Don't place near spawn
      if ((wall_center - spawn_pos).head<2>().norm() < params_.safe_zone_radius) continue;

      VoxelCoord idx = voxel_map.posToIndex(wall_center);
      for (int dx = -cell_size_vox / 2; dx <= cell_size_vox / 2; ++dx)
        for (int dz = 0; dz < static_cast<int>(params_.obstacle_height / res); ++dz)
          for (int wt = -vox_wall; wt <= vox_wall; ++wt) {
            voxel_map.setOccupied(VoxelCoord(idx[0]+dx, idx[1]+wt, idx[2]+dz));
          }
    }
  }

  // Place vertical walls with random gaps
  for (int gx = 2; gx < grid_nx; gx += 2) {
    for (int gy = 0; gy < grid_ny; ++gy) {
      if (rng_.uniform(0.0, 1.0) < 0.3) continue;

      Vec3 wall_center = Vec3(
        -half_x + gx * cell_size_vox * res,
        -half_y + (gy + 0.5) * cell_size_vox * res,
        params_.obstacle_height / 2.0
      );

      if ((wall_center - spawn_pos).head<2>().norm() < params_.safe_zone_radius) continue;

      VoxelCoord idx = voxel_map.posToIndex(wall_center);
      for (int dy = -cell_size_vox / 2; dy <= cell_size_vox / 2; ++dy)
        for (int dz = 0; dz < static_cast<int>(params_.obstacle_height / res); ++dz)
          for (int wt = -vox_wall; wt <= vox_wall; ++wt) {
            voxel_map.setOccupied(VoxelCoord(idx[0]+wt, idx[1]+dy, idx[2]+dz));
          }
    }
  }

  voxel_map.inflateLocalMap(spawn_pos, params_.safe_zone_radius + 2.0);
}

bool MapGenerator::checkObstaclePlacement(
    const Vec3& pos, double radius,
    const std::vector<std::pair<Vec3, double>>& existing) const {

  for (const auto& [obs_pos, obs_radius] : existing) {
    double min_gap = 2.0;  // minimum gap between obstacles
    if ((pos - obs_pos).head<2>().norm() < radius + obs_radius + min_gap) {
      return true;  // collision detected
    }
  }
  return false;
}

}  // namespace rl_env
