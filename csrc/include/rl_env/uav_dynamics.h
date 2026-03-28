#pragma once
// Simplified UAV dynamics for RL training.
// Reference: so3_quadrotor_simulator Quadrotor (full 6DOF)
// Simplified to position + velocity + yaw only.

#include "rl_env/types.h"
#include <Eigen/Core>

namespace rl_env {

class VoxelMap;

class UAVDynamics {
public:
  UAVDynamics();
  explicit UAVDynamics(const UAVParams& params);
  ~UAVDynamics();

  // ===== State management =====
  void reset(const Vec3& position, double yaw = 0.0);
  const UAVState& getState() const { return state_; }
  void setState(const UAVState& state) { state_ = state; }

  // ===== Action interface =====
  // Action: [vx, vy, vz, yaw_rate] normalized to [-1, 1]
  // Internally maps to actual velocity limits.
  void step(const Eigen::Vector4d& action_normalized, double dt);

  // ===== Collision detection =====
  bool checkCollision(const VoxelMap& voxel_map) const;
  double getMinObstacleDistance(const VoxelMap& voxel_map) const;

  // ===== Parameter access =====
  const UAVParams& getParams() const { return params_; }
  void setParams(const UAVParams& params) { params_ = params; }

private:
  UAVState state_;
  UAVParams params_;

  // Internal step functions
  void updateVelocity(const Eigen::Vector4d& target_vel, double dt);
  void updatePosition(double dt);
  void enforceConstraints();
  void clampAction(Eigen::Vector4d& action) const;
};

}  // namespace rl_env
