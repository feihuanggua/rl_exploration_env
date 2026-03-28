#pragma once
// Core type definitions for RL exploration environment.
// Reference: plan_env/include/plan_env/sdf_map.h (MapParam, MapData)

#include <Eigen/Core>
#include <cstdint>
#include <cmath>

namespace rl_env {

// 3D vector types
using Vec3 = Eigen::Vector3d;
using VoxelCoord = Eigen::Vector3i;

// Voxel occupancy state (mirrors SDFMap::OCCUPANCY)
enum class VoxelState : uint8_t {
  UNKNOWN  = 0,
  FREE     = 1,
  OCCUPIED = 2
};

// Single voxel data stored in the sparse hash map
// Reference: sdf_map.h occupancy_buffer_ (log-odds), flag_rayend_ (raycast dedup)
struct VoxelData {
  float  log_odds;       // Log-odds probability, initialized to clamp_min_log
  VoxelState state;      // Current occupancy state
  uint8_t raycast_flag;  // Raycast deduplication (prevents double-counting per frame)

  VoxelData()
    : log_odds(0.0f),
      state(VoxelState::UNKNOWN),
      raycast_flag(0xFF) {}
};

// Voxel map configuration parameters
// Reference: sdf_map.h:92-123 MapParam
struct VoxelMapParams {
  double resolution        = 0.1;    // meters (same as RACER)
  double p_hit             = 0.70;   // occupancy probability update on hit
  double p_miss            = 0.35;   // occupancy probability update on miss
  double p_min             = 0.12;   // minimum occupancy probability
  double p_max             = 0.97;   // maximum occupancy probability
  double p_occ             = 0.80;   // occupancy threshold
  double obstacles_inflation = 0.3;  // inflation radius for collision avoidance
  double max_ray_length    = 5.0;    // maximum raycasting range

  // Derived log-odds values (computed at construction)
  double prob_hit_log;
  double prob_miss_log;
  double clamp_min_log;
  double clamp_max_log;
  double min_occupancy_log;

  VoxelMapParams() { computeLogOdds(); }

  void computeLogOdds() {
    // logit(x) = log(x / (1 - x))
    prob_hit_log     = std::log(p_hit  / (1.0 - p_hit));    // ~0.847
    prob_miss_log    = std::log(p_miss / (1.0 - p_miss));   // ~-0.619
    clamp_min_log    = std::log(p_min  / (1.0 - p_min));    // ~-1.992
    clamp_max_log    = std::log(p_max  / (1.0 - p_max));    // ~3.466
    min_occupancy_log = std::log(p_occ  / (1.0 - p_occ));   // ~1.386
  }
};

// UAV state (simplified from RACER Quadrotor's 22-dim state)
// Reference: so3_quadrotor_simulator Quadrotor::State
struct UAVState {
  Vec3   position;   // [x, y, z] in meters
  Vec3   velocity;   // [vx, vy, vz] in m/s
  double yaw;        // heading angle in radians
  double yaw_rate;   // heading rate in rad/s

  UAVState()
    : position(Vec3::Zero()),
      velocity(Vec3::Zero()),
      yaw(0.0),
      yaw_rate(0.0) {}
};

// UAV dynamics parameters
// Reference: RACER max_vel=1.0-1.5, max_acc=0.8-1.0
struct UAVParams {
  double max_vel_xy      = 1.5;   // max horizontal velocity (m/s)
  double max_vel_z_up    = 1.0;   // max ascent velocity (m/s)
  double max_vel_z_down  = 0.5;   // max descent velocity (m/s)
  double max_yaw_rate    = 1.5;   // max yaw rate (rad/s)
  double max_acc_xy      = 1.0;   // max horizontal acceleration (m/s^2)
  double max_acc_z       = 1.0;   // max vertical acceleration (m/s^2)
  double drag_xy         = 0.5;   // horizontal drag coefficient
  double drag_z          = 0.1;   // vertical drag coefficient
  double radius          = 0.2;   // collision radius (m)
  double ground_height   = 1.0;   // minimum flight height (m)
};

// Depth sensor parameters
// Reference: local_sensing/params/camera.yaml (640x480, fx=fy=387)
struct DepthSensorParams {
  int    width       = 64;       // reduced from 640 for RL speed
  int    height      = 64;       // reduced from 480
  double fov_h       = 87.0;     // horizontal FOV (degrees)
  double fov_v       = 58.6;     // vertical FOV (degrees)
  double min_range   = 0.2;      // minimum sensing range (m)
  double max_range   = 5.0;      // maximum sensing range (m), RACER uses 2.5
  double noise_std   = 0.02;     // depth noise standard deviation (m)

  // Pinhole intrinsics (computed from FOV)
  double fx, fy, cx, cy;

  DepthSensorParams() { computeIntrinsics(); }

  void computeIntrinsics() {
    fx = (width  / 2.0) / std::tan(fov_h / 2.0 * M_PI / 180.0);
    fy = (height / 2.0) / std::tan(fov_v / 2.0 * M_PI / 180.0);
    cx = width  / 2.0;
    cy = height / 2.0;
  }
};

// Map generator parameters
// Reference: map_generator/src/random_pilar_map.cpp
struct MapGeneratorParams {
  int    map_type       = 0;      // 0=pillar, 1=maze, 2=mixed
  double x_size         = 30.0;   // map x dimension (m)
  double y_size         = 30.0;   // map y dimension (m)
  double z_size         = 3.0;    // map z dimension (m), RACER uses ground to 3m
  int    num_obstacles  = 25;     // number of obstacles, RACER default=30
  double min_radius     = 0.3;    // min obstacle radius (m)
  double max_radius     = 0.8;    // max obstacle radius (m)
  double obstacle_height = 3.0;   // obstacle height (m)
  double safe_zone_radius = 1.5;  // spawn safe zone radius (m)
  int    seed           = -1;     // random seed, -1=random
};

// Result from a single simulation step
struct StepResult {
  bool   done;
  double reward;
  std::vector<float>  observation;  // flattened observation data
  std::vector<double> info;         // [explored_ratio, frontier_dist, collision, step, vx, vy, vz, yaw_change]
};

}  // namespace rl_env
