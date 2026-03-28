#pragma once
// Depth sensor simulation via voxel ray marching.
// Key difference from RACER: ray-marches through voxel map instead of
// projecting a global point cloud. Reference: map_ros.cpp:processDepthImage
// for pinhole model, raycast.cpp for DDA traversal.

#include "rl_env/types.h"
#include <vector>
#include <Eigen/Core>

namespace rl_env {

class VoxelMap;

struct DepthScanResult {
  std::vector<float>  depth_image;   // [height * width], meters
  std::vector<Vec3>   hit_points;    // world-frame hit points
  std::vector<bool>   valid_pixels;  // whether pixel hit something
};

class DepthSensor {
public:
  DepthSensor();
  explicit DepthSensor(const DepthSensorParams& params);
  ~DepthSensor();

  // Render depth image from current pose against the voxel map.
  DepthScanResult render(
      const Vec3& position,
      double yaw,
      const VoxelMap& voxel_map) const;

  // Fast version: only return hit points (skip full depth image).
  std::vector<Vec3> castAllRays(
      const Vec3& position,
      double yaw,
      const VoxelMap& voxel_map) const;

  // Single ray visibility check.
  std::pair<bool, double> castSingleRay(
      const Vec3& origin,
      const Eigen::Vector3d& direction,
      const VoxelMap& voxel_map) const;

  // Information gain: count unknown voxels visible from pose.
  int computeInformationGain(
      const Vec3& position,
      double yaw,
      const VoxelMap& voxel_map) const;

  const DepthSensorParams& getParams() const { return params_; }

private:
  DepthSensorParams params_;
  std::vector<Eigen::Vector3d> ray_directions_;  // precomputed per-pixel directions

  void precomputeRayDirections();
  Eigen::Vector3d pixelToRayDirection(int u, int v) const;
};

}  // namespace rl_env
