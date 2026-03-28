// Simplified UAV dynamics for RL training.
// Reference: so3_quadrotor_simulator Quadrotor (full 6DOF rigid body)
// Simplified to position + velocity + yaw with acceleration limits.

#include "rl_env/uav_dynamics.h"
#include "rl_env/voxel_map.h"
#include <cmath>
#include <algorithm>

namespace rl_env {

UAVDynamics::UAVDynamics() : state_(), params_() {}

UAVDynamics::UAVDynamics(const UAVParams& params) : state_(), params_(params) {}

UAVDynamics::~UAVDynamics() {}

void UAVDynamics::reset(const Vec3& position, double yaw) {
  state_.position = position;
  state_.velocity = Vec3::Zero();
  state_.yaw = yaw;
  state_.yaw_rate = 0.0;
}

void UAVDynamics::step(const Eigen::Vector4d& action_normalized, double dt) {
  Eigen::Vector4d action = action_normalized;
  clampAction(action);

  // Map normalized action [-1, 1] to actual velocity commands
  Vec3 target_vel(
    action[0] * params_.max_vel_xy,
    action[1] * params_.max_vel_xy,
    action[2] > 0 ? action[2] * params_.max_vel_z_up : action[2] * params_.max_vel_z_down
  );
  double target_yaw_rate = action[3] * params_.max_yaw_rate;

  updateVelocity(Eigen::Vector4d(target_vel[0], target_vel[1], target_vel[2], target_yaw_rate), dt);
  updatePosition(dt);
  enforceConstraints();
}

void UAVDynamics::updateVelocity(const Eigen::Vector4d& target, double dt) {
  // Velocity with acceleration limit and drag
  // Reference: RACER max_acc=0.8-1.0 m/s^2
  Vec3 target_vel(target[0], target[1], target[2]);

  Vec3 vel_error = target_vel - state_.velocity;
  double max_acc = params_.max_acc_xy;
  // Limit vertical acceleration separately
  vel_error[2] = std::clamp(vel_error[2], -params_.max_acc_z * dt, params_.max_acc_z * dt);

  double error_norm = vel_error.head<2>().norm();
  if (error_norm > max_acc * dt) {
    vel_error.head<2>() = vel_error.head<2>().normalized() * max_acc * dt;
  }

  // Apply acceleration with drag
  state_.velocity += vel_error;

  // Apply drag
  state_.velocity[0] *= (1.0 - params_.drag_xy * dt);
  state_.velocity[1] *= (1.0 - params_.drag_xy * dt);
  state_.velocity[2] *= (1.0 - params_.drag_z * dt);

  // Clamp velocity
  state_.velocity[0] = std::clamp(state_.velocity[0], -params_.max_vel_xy, params_.max_vel_xy);
  state_.velocity[1] = std::clamp(state_.velocity[1], -params_.max_vel_xy, params_.max_vel_xy);
  state_.velocity[2] = std::clamp(state_.velocity[2], -params_.max_vel_z_down, params_.max_vel_z_up);

  // Yaw rate with limit
  double yaw_error = target[3] - state_.yaw_rate;
  double max_yaw_acc = 3.0;  // rad/s^2
  yaw_error = std::clamp(yaw_error, -max_yaw_acc * dt, max_yaw_acc * dt);
  state_.yaw_rate += yaw_error;
  state_.yaw_rate = std::clamp(state_.yaw_rate, -params_.max_yaw_rate, params_.max_yaw_rate);
}

void UAVDynamics::updatePosition(double dt) {
  // Simple Euler integration
  state_.position += state_.velocity * dt;
  state_.yaw += state_.yaw_rate * dt;

  // Normalize yaw to [-pi, pi]
  while (state_.yaw > M_PI) state_.yaw -= 2.0 * M_PI;
  while (state_.yaw < -M_PI) state_.yaw += 2.0 * M_PI;
}

void UAVDynamics::enforceConstraints() {
  // Ground constraint
  if (state_.position[2] < params_.ground_height) {
    state_.position[2] = params_.ground_height;
    state_.velocity[2] = std::max(0.0, state_.velocity[2]);
  }
}

bool UAVDynamics::checkCollision(const VoxelMap& voxel_map) const {
  return voxel_map.isInflatedOccupied(state_.position);
}

double UAVDynamics::getMinObstacleDistance(const VoxelMap& voxel_map) const {
  // Check surrounding voxels in a small radius
  double min_dist = 100.0;
  int check_radius = 5;  // 5 voxels = 0.5m at 0.1m resolution

  VoxelCoord center = voxel_map.posToIndex(state_.position);
  for (int dx = -check_radius; dx <= check_radius; ++dx)
    for (int dy = -check_radius; dy <= check_radius; ++dy)
      for (int dz = -check_radius; dz <= check_radius; ++dz) {
        VoxelCoord idx = center + VoxelCoord(dx, dy, dz);
        if (voxel_map.isOccupied(voxel_map.indexToPos(idx))) {
          double dist = (voxel_map.indexToPos(idx) - state_.position).norm();
          min_dist = std::min(min_dist, dist);
        }
      }
  return min_dist;
}

void UAVDynamics::clampAction(Eigen::Vector4d& action) const {
  action[0] = std::clamp(action[0], -1.0, 1.0);
  action[1] = std::clamp(action[1], -1.0, 1.0);
  action[2] = std::clamp(action[2], -1.0, 1.0);
  action[3] = std::clamp(action[3], -1.0, 1.0);
}

}  // namespace rl_env
