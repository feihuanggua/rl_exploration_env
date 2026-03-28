// Depth sensor simulation via voxel ray marching.
// Reference: map_ros.cpp:processDepthImage (pinhole model)
//             raycast.cpp (DDA traversal)

#include "rl_env/depth_sensor.h"
#include "rl_env/voxel_map.h"
#include "rl_env/ray_caster.h"
#include <cmath>
#include <algorithm>
#ifdef USE_OPENMP
#include <omp.h>
#endif

namespace rl_env {

DepthSensor::DepthSensor() : params_() {
  precomputeRayDirections();
}

DepthSensor::DepthSensor(const DepthSensorParams& params) : params_(params) {
  precomputeRayDirections();
}

DepthSensor::~DepthSensor() {}

void DepthSensor::precomputeRayDirections() {
  // Precompute ray directions in camera frame for each pixel.
  // Reference: map_ros.cpp processDepthImage inverse projection
  ray_directions_.resize(params_.height * params_.width);

  for (int v = 0; v < params_.height; ++v) {
    for (int u = 0; u < params_.width; ++u) {
      ray_directions_[v * params_.width + u] = pixelToRayDirection(u, v);
    }
  }
}

Eigen::Vector3d DepthSensor::pixelToRayDirection(int u, int v) const {
  // Inverse pinhole projection (camera frame: z=forward, x=right, y=down)
  double x = (u - params_.cx) / params_.fx;
  double y = (v - params_.cy) / params_.fy;
  Eigen::Vector3d dir(x, y, 1.0);
  return dir.normalized();
}

DepthScanResult DepthSensor::render(
    const Vec3& position,
    double yaw,
    const VoxelMap& voxel_map) const {

  DepthScanResult result;
  result.depth_image.resize(params_.height * params_.width, params_.max_range);
  result.hit_points.clear();
  result.valid_pixels.resize(params_.height * params_.width, false);

  // Rotation matrix: body frame to world frame (yaw only)
  double cy = std::cos(yaw), sy = std::sin(yaw);

  // Camera is mounted pointing forward (z in camera = x in body world)
  // cam02body in RACER: [0,0,1,0; -1,0,0,0; 0,-1,0,0]
  // Simplified: camera forward = body forward = (cos(yaw), sin(yaw), 0)
  Eigen::Matrix3d cam2world;
  cam2world << -sy, 0, cy,
                -cy*0, -1, -sy*0,  // simplified: no roll
                sy*0, 0, cy*0;

  // Actually use a simpler rotation: camera looks along body x-axis after yaw
  // Camera frame: x=right, y=down, z=forward
  // Body frame: x=forward, y=left, z=up
  // cam2body: rotate 90deg around z then negate x => x_body = z_cam, y_body = -x_cam, z_body = -y_cam
  // After yaw: world = Ryaw * body

  Eigen::Matrix3d Ryaw;
  Ryaw << cy, -sy, 0,
          sy,  cy, 0,
          0,  0,  1;

  // cam to body: x_b = z_c, y_b = -x_c, z_b = -y_c
  Eigen::Matrix3d cam2body;
  cam2body << 0, 0, 1,
              -1, 0, 0,
              0, -1, 0;

  Eigen::Matrix3d R = Ryaw * cam2body;

  RayCaster caster;
  caster.setParams(voxel_map.getParams().resolution, Vec3::Zero());

  for (int v = 0; v < params_.height; ++v) {
    for (int u = 0; u < params_.width; ++u) {
      int pixel_idx = v * params_.width + u;
      Eigen::Vector3d cam_dir = ray_directions_[pixel_idx];
      Eigen::Vector3d world_dir = R * cam_dir;

      Vec3 ray_end = position + world_dir * params_.max_range;

      // Step through voxels using DDA
      Eigen::Vector3i idx;
      double min_dist = params_.max_range;
      bool found = false;

      if (caster.setInput(position, ray_end)) {
        while (caster.nextId(idx)) {
          Vec3 vox_pos = voxel_map.indexToPos(idx);
          double dist = (vox_pos - position).norm();

          if (dist > params_.max_range) break;

          if (voxel_map.isOccupied(vox_pos)) {
            min_dist = dist;
            found = true;
            break;
          }
        }
      }

      // Add noise
      if (found) {
        double noise = 0.0;
        if (params_.noise_std > 0) {
          // Simple box-muller approximation for normal noise
          double u1 = ((double)rand() + 1.0) / ((double)RAND_MAX + 1.0);
          double u2 = ((double)rand() + 1.0) / ((double)RAND_MAX + 1.0);
          noise = params_.noise_std * std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
        }
        result.depth_image[pixel_idx] = std::max(params_.min_range,
                                                   std::min(min_dist + noise, params_.max_range));
        result.hit_points.push_back(position + world_dir * min_dist);
        result.valid_pixels[pixel_idx] = true;
      } else {
        result.depth_image[pixel_idx] = params_.max_range;
      }
    }
  }

  return result;
}

std::vector<Vec3> DepthSensor::castAllRays(
    const Vec3& position,
    double yaw,
    const VoxelMap& voxel_map) const {

  std::vector<Vec3> hit_points;

  Eigen::Matrix3d Ryaw;
  Ryaw << std::cos(yaw), -std::sin(yaw), 0,
          std::sin(yaw),  std::cos(yaw), 0,
          0,             0,              1;

  Eigen::Matrix3d cam2body;
  cam2body << 0, 0, 1, -1, 0, 0, 0, -1, 0;

  Eigen::Matrix3d R = Ryaw * cam2body;

  RayCaster caster;
  caster.setParams(voxel_map.getParams().resolution, Vec3::Zero());

  for (int v = 0; v < params_.height; ++v) {
    for (int u = 0; u < params_.width; ++u) {
      Eigen::Vector3d cam_dir = ray_directions_[v * params_.width + u];
      Eigen::Vector3d world_dir = R * cam_dir;
      Vec3 ray_end = position + world_dir * params_.max_range;

      if (caster.setInput(position, ray_end)) {
        Eigen::Vector3i idx;
        while (caster.nextId(idx)) {
          Vec3 vox_pos = voxel_map.indexToPos(idx);
          if ((vox_pos - position).norm() > params_.max_range) break;
          if (voxel_map.isOccupied(vox_pos)) {
            hit_points.push_back(vox_pos);
            break;
          }
        }
      }
    }
  }

  return hit_points;
}

std::pair<bool, double> DepthSensor::castSingleRay(
    const Vec3& origin,
    const Eigen::Vector3d& direction,
    const VoxelMap& voxel_map) const {

  Vec3 ray_end = origin + direction.normalized() * params_.max_range;
  RayCaster caster;
  return caster.castRayUntilHit(origin, ray_end, voxel_map);
}

int DepthSensor::computeInformationGain(
    const Vec3& position,
    double yaw,
    const VoxelMap& voxel_map) const {

  int gain = 0;

  Eigen::Matrix3d Ryaw;
  Ryaw << std::cos(yaw), -std::sin(yaw), 0,
          std::sin(yaw),  std::cos(yaw), 0,
          0,             0,              1;

  Eigen::Matrix3d cam2body;
  cam2body << 0, 0, 1, -1, 0, 0, 0, -1, 0;

  Eigen::Matrix3d R = Ryaw * cam2body;

  RayCaster caster;
  caster.setParams(voxel_map.getParams().resolution, Vec3::Zero());

  for (int v = 0; v < params_.height; ++v) {
    for (int u = 0; u < params_.width; ++u) {
      Eigen::Vector3d cam_dir = ray_directions_[v * params_.width + u];
      Eigen::Vector3d world_dir = R * cam_dir;
      Vec3 ray_end = position + world_dir * params_.max_range;

      if (caster.setInput(position, ray_end)) {
        Eigen::Vector3i idx;
        bool hit_occupied = false;
        while (caster.nextId(idx)) {
          Vec3 vox_pos = voxel_map.indexToPos(idx);
          if ((vox_pos - position).norm() > params_.max_range) break;
          if (voxel_map.isOccupied(vox_pos)) {
            hit_occupied = true;
            break;
          }
        }
        // If we can see to max range without hitting occupied, gain potential
        if (!hit_occupied) gain++;
      }
    }
  }

  return gain;
}

}  // namespace rl_env
