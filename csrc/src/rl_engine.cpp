// Top-level RL simulation engine + pybind11 bindings.

#include "rl_env/rl_engine.h"
#include <cmath>
#include <algorithm>
#include <numeric>
#include <iostream>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

namespace py = pybind11;

namespace rl_env {

// ===== RLEngine Implementation =====

RLEngine::RLEngine() : config_() {
  voxel_map_        = std::make_unique<VoxelMap>(config_.map_params);
  depth_sensor_     = std::make_unique<DepthSensor>(config_.sensor_params);
  map_generator_    = std::make_unique<MapGenerator>(config_.map_gen_params);
  frontier_detector_= std::make_unique<FrontierDetector>();
  step_count_       = 0;
  prev_explored_ratio_ = 0.0;
  prev_frontier_dist_  = std::numeric_limits<double>::max();
  episode_done_     = false;
  current_seed_     = -1;
}

RLEngine::RLEngine(const RLEngineConfig& config) : config_(config) {
  voxel_map_        = std::make_unique<VoxelMap>(config_.map_params);
  depth_sensor_     = std::make_unique<DepthSensor>(config_.sensor_params);
  map_generator_    = std::make_unique<MapGenerator>(config_.map_gen_params);
  frontier_detector_= std::make_unique<FrontierDetector>();
  step_count_       = 0;
  prev_explored_ratio_ = 0.0;
  prev_frontier_dist_  = std::numeric_limits<double>::max();
  episode_done_     = false;
  current_seed_     = -1;
}

RLEngine::~RLEngine() {}

void RLEngine::setConfig(const RLEngineConfig& config) {
  config_ = config;
  voxel_map_        = std::make_unique<VoxelMap>(config_.map_params);
  depth_sensor_     = std::make_unique<DepthSensor>(config_.sensor_params);
  map_generator_    = std::make_unique<MapGenerator>(config_.map_gen_params);
}

void RLEngine::reset() {
  resetWithSeed(-1);
}

void RLEngine::resetWithSeed(int seed) {
  current_seed_ = seed;
  config_.map_gen_params.seed = seed;

  step_count_ = 0;
  prev_frontier_dist_  = std::numeric_limits<double>::max();
  episode_done_ = false;

  initializeNewMap();
  resetAgents();

  // Initialize tracking AFTER map generation (obstacle voxels are "known")
  prev_explored_ratio_ = getExplorationProgress();
}

void RLEngine::initializeNewMap() {
  map_generator_->setParams(config_.map_gen_params);
  Vec3 spawn_pos = map_generator_->generate(*voxel_map_);
  map_generator_->getBounds(map_min_, map_max_);

  // Re-inflate map around spawn
  voxel_map_->inflateLocalMap(spawn_pos, 3.0);
}

void RLEngine::resetAgents() {
  agents_.clear();
  Vec3 spawn_pos = Vec3(0.0, 0.0, 1.0);

  for (int i = 0; i < config_.num_agents; ++i) {
    auto agent = std::make_unique<UAVDynamics>(config_.uav_params);
    // Offset agents slightly for multi-agent
    Vec3 offset;
    if (config_.num_agents > 1) {
      double angle = 2.0 * M_PI * i / config_.num_agents;
      offset = Vec3(std::cos(angle) * 1.5, std::sin(angle) * 1.5, 0.0);
    }
    agent->reset(spawn_pos + offset, 0.0);
    agents_.push_back(std::move(agent));
  }
}

StepResult RLEngine::step(const std::vector<double>& action) {
  if (episode_done_) {
    return {true, 0.0, {}, {}};
  }

  auto& agent = agents_[0];

  // Save previous yaw for reward computation
  double prev_yaw = agent->getState().yaw;

  // Step dynamics
  Eigen::Vector4d action_vec(action[0], action[1], action[2], action[3]);
  agent->step(action_vec, config_.sim_dt);

  // Render depth scan and update map
  DepthScanResult scan = depth_sensor_->render(
    agent->getState().position, agent->getState().yaw, *voxel_map_);
  if (!scan.hit_points.empty()) {
    voxel_map_->updateFromDepthScan(agent->getState().position, scan.hit_points);
    voxel_map_->inflateLocalMap(agent->getState().position, 3.0);
  }

  // Check collision
  bool collision = agent->checkCollision(*voxel_map_);

  // Compute exploration progress
  double explored = getExplorationProgress();

  // Get frontier distance
  auto [found_frontier, frontier_pos, frontier_dist] =
    frontier_detector_->getNearestFrontier(*voxel_map_, agent->getState().position);

  // Compute reward
  double reward = computeReward(0, scan, collision);

  // Build observation
  std::vector<float> obs = buildObservation(0);

  // Build info
  double yaw_change = agent->getState().yaw - prev_yaw;
  std::vector<double> info = {
    explored,
    found_frontier ? frontier_dist : 0.0,
    collision ? 1.0 : 0.0,
    (double)step_count_,
    agent->getState().velocity[0],
    agent->getState().velocity[1],
    agent->getState().velocity[2],
    yaw_change
  };

  // Update tracking
  prev_explored_ratio_ = explored;
  prev_frontier_dist_ = found_frontier ? frontier_dist : std::numeric_limits<double>::max();

  // Check termination
  bool done = false;
  if (collision && config_.collision_terminates) done = true;
  if (explored >= config_.exploration_threshold) done = true;
  if (step_count_ >= config_.max_steps) done = true;
  episode_done_ = done;

  step_count_++;

  return {done, reward, obs, info};
}

std::vector<StepResult> RLEngine::stepMultiAgent(
    const std::vector<std::vector<double>>& actions) {

  std::vector<StepResult> results(config_.num_agents);

  // Step all agents
  for (int i = 0; i < config_.num_agents; ++i) {
    auto& agent = agents_[i];
    double prev_yaw = agent->getState().yaw;

    Eigen::Vector4d action_vec(
      actions[i][0], actions[i][1], actions[i][2], actions[i][3]);
    agent->step(action_vec, config_.sim_dt);

    // Each agent scans and updates the shared map
    DepthScanResult scan = depth_sensor_->render(
      agent->getState().position, agent->getState().yaw, *voxel_map_);
    if (!scan.hit_points.empty()) {
      voxel_map_->updateFromDepthScan(agent->getState().position, scan.hit_points);
    }

    bool collision = agent->checkCollision(*voxel_map_);
    double reward = computeReward(i, scan, collision);
    std::vector<float> obs = buildObservation(i);

    double explored = getExplorationProgress();
    auto [found_frontier, frontier_pos, frontier_dist] =
      frontier_detector_->getNearestFrontier(*voxel_map_, agent->getState().position);

    double yaw_change = agent->getState().yaw - prev_yaw;
    std::vector<double> info = {
      explored, found_frontier ? frontier_dist : 0.0,
      collision ? 1.0 : 0.0, (double)step_count_,
      agent->getState().velocity[0], agent->getState().velocity[1],
      agent->getState().velocity[2], yaw_change
    };

    results[i] = {false, reward, obs, info};

    if (collision && config_.collision_terminates) episode_done_ = true;
  }

  // Re-inflate after all updates
  for (int i = 0; i < config_.num_agents; ++i) {
    voxel_map_->inflateLocalMap(agents_[i]->getState().position, 3.0);
  }

  double explored = getExplorationProgress();
  bool done = episode_done_ || explored >= config_.exploration_threshold ||
              step_count_ >= config_.max_steps;

  for (auto& r : results) r.done = done;
  step_count_++;

  return results;
}

double RLEngine::computeReward(int agent_id, const DepthScanResult& scan, bool collision) {
  double reward = 0.0;
  const auto& state = agents_[agent_id]->getState();

  // 1. New area discovered (primary reward signal)
  double delta_explored = getExplorationProgress() - prev_explored_ratio_;
  reward += delta_explored * config_.w_new_area;

  // 2. Approaching frontier (direction guidance)
  // Skip if prev_frontier_dist_ was never set (initialized to max)
  auto [found, pos, dist] = frontier_detector_->getNearestFrontier(
    *voxel_map_, state.position);
  if (found && prev_frontier_dist_ < 1e100 && dist < prev_frontier_dist_) {
    reward += (prev_frontier_dist_ - dist) * config_.w_frontier_dist;
  }

  // 3. Time penalty (encourage fast exploration)
  reward += config_.w_time;

  // 4. Velocity smoothness (encourage smooth flight)
  double vel_norm = state.velocity.norm();
  reward += config_.w_vel_smooth * vel_norm;

  // 5. Yaw change penalty
  reward += config_.w_yaw_change * std::abs(state.yaw_rate);

  // 6. Collision penalty
  if (collision) reward += config_.w_collision;

  // 7. Completion bonus
  if (getExplorationProgress() >= config_.exploration_threshold) {
    reward += config_.w_completion;
  }

  return reward;
}

double RLEngine::getExplorationProgress() const {
  return voxel_map_->getExplorationProgress(map_min_, map_max_);
}

std::vector<float> RLEngine::buildObservation(int agent_id) const {
  const auto& state = agents_[agent_id]->getState();
  std::vector<float> obs;

  // 1. Local voxel grid: [3, dz, dy, dx]
  int half_xy = 5;  // 11x11 horizontal
  int half_z = 2;   // 5 vertical
  std::vector<float> grid;
  voxel_map_->getLocalGrid(state.position, half_xy, half_z, grid);
  obs.insert(obs.end(), grid.begin(), grid.end());

  // 2. UAV state: [pos(3), vel(3), yaw, yaw_rate] = 8
  double map_extent = std::max({config_.map_gen_params.x_size,
                                 config_.map_gen_params.y_size}) / 2.0;
  obs.push_back(static_cast<float>(state.position[0] / map_extent));
  obs.push_back(static_cast<float>(state.position[1] / map_extent));
  obs.push_back(static_cast<float>(state.position[2] / config_.map_gen_params.z_size));
  obs.push_back(static_cast<float>(state.velocity[0] / config_.uav_params.max_vel_xy));
  obs.push_back(static_cast<float>(state.velocity[1] / config_.uav_params.max_vel_xy));
  obs.push_back(static_cast<float>(state.velocity[2] / config_.uav_params.max_vel_z_up));
  obs.push_back(static_cast<float>(state.yaw / M_PI));
  obs.push_back(static_cast<float>(state.yaw_rate / config_.uav_params.max_yaw_rate));

  // 3. Nearest frontier direction: [dx, dy, dz, dist] = 4
  auto [found, frontier_pos, frontier_dist] =
    frontier_detector_->getNearestFrontier(*voxel_map_, state.position);
  if (found) {
    Vec3 dir = (frontier_pos - state.position).normalized();
    obs.push_back(static_cast<float>(dir[0]));
    obs.push_back(static_cast<float>(dir[1]));
    obs.push_back(static_cast<float>(dir[2]));
    obs.push_back(static_cast<float>(frontier_dist / map_extent));
  } else {
    obs.push_back(0.0f);
    obs.push_back(0.0f);
    obs.push_back(0.0f);
    obs.push_back(1.0f);  // max dist = not found
  }

  // 4. Exploration progress: 1
  obs.push_back(static_cast<float>(getExplorationProgress()));

  return obs;
}

std::vector<float> RLEngine::getObservation(int agent_id) const {
  return buildObservation(agent_id);
}

std::vector<int64_t> RLEngine::getObsShape() const {
  int half_xy = 5, half_z = 2;
  int dx = 2 * half_xy + 1, dz = 2 * half_z + 1;
  int grid_size = 3 * dz * dx * dx;  // 3 * 5 * 11 * 11 = 1815
  return {grid_size + 8 + 4 + 1};   // 1828
}

std::vector<float> RLEngine::getFullMapSlice(double height) const {
  // Return a 2D occupancy slice at given height for visualization
  double res = config_.map_params.resolution;
  int nx = static_cast<int>(config_.map_gen_params.x_size / res);
  int ny = static_cast<int>(config_.map_gen_params.y_size / res);

  std::vector<float> slice(nx * ny, 0.0f);
  VoxelCoord center = voxel_map_->posToIndex(Vec3(0, 0, height));

  for (int dx = -nx/2; dx < nx/2; ++dx) {
    for (int dy = -ny/2; dy < ny/2; ++dy) {
      VoxelCoord idx = center + VoxelCoord(dx, dy, 0);
      VoxelState state = voxel_map_->getOccupancy(idx);
      int px = dx + nx/2;
      int py = dy + ny/2;
      if (px >= 0 && px < nx && py >= 0 && py < ny) {
        slice[py * nx + px] = static_cast<float>(state);
      }
    }
  }
  return slice;
}

std::vector<Vec3> RLEngine::getAgentPositions() const {
  std::vector<Vec3> positions;
  for (const auto& agent : agents_) {
    positions.push_back(agent->getState().position);
  }
  return positions;
}

std::vector<Vec3> RLEngine::getOccupiedPositions() const {
  std::vector<Vec3> positions;
  for (auto it = voxel_map_->begin(); it != voxel_map_->end(); ++it) {
    if (it->second.state == VoxelState::OCCUPIED) {
      positions.push_back(voxel_map_->indexToPos(it->first));
    }
  }
  return positions;
}

}  // namespace rl_env

// ===== pybind11 Module =====

PYBIND11_MODULE(rl_env_core, m) {
  m.doc() = "RACER RL Exploration Environment - C++ Core Engine";

  // Enums
  py::enum_<rl_env::VoxelState>(m, "VoxelState")
    .value("UNKNOWN",  rl_env::VoxelState::UNKNOWN)
    .value("FREE",     rl_env::VoxelState::FREE)
    .value("OCCUPIED", rl_env::VoxelState::OCCUPIED);

  // StepResult
  py::class_<rl_env::StepResult>(m, "StepResult")
    .def_readonly("done",        &rl_env::StepResult::done)
    .def_readonly("reward",      &rl_env::StepResult::reward)
    .def_readonly("observation", &rl_env::StepResult::observation)
    .def_readonly("info",        &rl_env::StepResult::info);

  // VoxelMapParams
  py::class_<rl_env::VoxelMapParams>(m, "VoxelMapParams")
    .def(py::init<>())
    .def_readwrite("resolution",          &rl_env::VoxelMapParams::resolution)
    .def_readwrite("p_hit",               &rl_env::VoxelMapParams::p_hit)
    .def_readwrite("p_miss",              &rl_env::VoxelMapParams::p_miss)
    .def_readwrite("p_min",               &rl_env::VoxelMapParams::p_min)
    .def_readwrite("p_max",               &rl_env::VoxelMapParams::p_max)
    .def_readwrite("p_occ",               &rl_env::VoxelMapParams::p_occ)
    .def_readwrite("obstacles_inflation",  &rl_env::VoxelMapParams::obstacles_inflation)
    .def_readwrite("max_ray_length",       &rl_env::VoxelMapParams::max_ray_length);

  // DepthSensorParams
  py::class_<rl_env::DepthSensorParams>(m, "DepthSensorParams")
    .def(py::init<>())
    .def_readwrite("width",     &rl_env::DepthSensorParams::width)
    .def_readwrite("height",    &rl_env::DepthSensorParams::height)
    .def_readwrite("fov_h",     &rl_env::DepthSensorParams::fov_h)
    .def_readwrite("fov_v",     &rl_env::DepthSensorParams::fov_v)
    .def_readwrite("min_range", &rl_env::DepthSensorParams::min_range)
    .def_readwrite("max_range", &rl_env::DepthSensorParams::max_range)
    .def_readwrite("noise_std", &rl_env::DepthSensorParams::noise_std);

  // UAVParams
  py::class_<rl_env::UAVParams>(m, "UAVParams")
    .def(py::init<>())
    .def_readwrite("max_vel_xy",    &rl_env::UAVParams::max_vel_xy)
    .def_readwrite("max_vel_z_up",  &rl_env::UAVParams::max_vel_z_up)
    .def_readwrite("max_vel_z_down",&rl_env::UAVParams::max_vel_z_down)
    .def_readwrite("max_yaw_rate",  &rl_env::UAVParams::max_yaw_rate)
    .def_readwrite("max_acc_xy",    &rl_env::UAVParams::max_acc_xy)
    .def_readwrite("max_acc_z",     &rl_env::UAVParams::max_acc_z)
    .def_readwrite("drag_xy",       &rl_env::UAVParams::drag_xy)
    .def_readwrite("drag_z",        &rl_env::UAVParams::drag_z)
    .def_readwrite("ground_height", &rl_env::UAVParams::ground_height);

  // MapGeneratorParams
  py::class_<rl_env::MapGeneratorParams>(m, "MapGeneratorParams")
    .def(py::init<>())
    .def_readwrite("map_type",        &rl_env::MapGeneratorParams::map_type)
    .def_readwrite("x_size",          &rl_env::MapGeneratorParams::x_size)
    .def_readwrite("y_size",          &rl_env::MapGeneratorParams::y_size)
    .def_readwrite("z_size",          &rl_env::MapGeneratorParams::z_size)
    .def_readwrite("num_obstacles",   &rl_env::MapGeneratorParams::num_obstacles)
    .def_readwrite("min_radius",      &rl_env::MapGeneratorParams::min_radius)
    .def_readwrite("max_radius",      &rl_env::MapGeneratorParams::max_radius)
    .def_readwrite("obstacle_height", &rl_env::MapGeneratorParams::obstacle_height)
    .def_readwrite("safe_zone_radius",&rl_env::MapGeneratorParams::safe_zone_radius)
    .def_readwrite("seed",            &rl_env::MapGeneratorParams::seed);

  // RLEngineConfig
  py::class_<rl_env::RLEngineConfig>(m, "RLEngineConfig")
    .def(py::init<>())
    .def_readwrite("sim_dt",               &rl_env::RLEngineConfig::sim_dt)
    .def_readwrite("max_steps",            &rl_env::RLEngineConfig::max_steps)
    .def_readwrite("num_agents",           &rl_env::RLEngineConfig::num_agents)
    .def_readwrite("w_new_area",           &rl_env::RLEngineConfig::w_new_area)
    .def_readwrite("w_frontier_dist",      &rl_env::RLEngineConfig::w_frontier_dist)
    .def_readwrite("w_collision",          &rl_env::RLEngineConfig::w_collision)
    .def_readwrite("w_time",               &rl_env::RLEngineConfig::w_time)
    .def_readwrite("w_completion",         &rl_env::RLEngineConfig::w_completion)
    .def_readwrite("w_vel_smooth",         &rl_env::RLEngineConfig::w_vel_smooth)
    .def_readwrite("w_yaw_change",         &rl_env::RLEngineConfig::w_yaw_change)
    .def_readwrite("exploration_threshold",&rl_env::RLEngineConfig::exploration_threshold)
    .def_readwrite("collision_terminates", &rl_env::RLEngineConfig::collision_terminates)
    .def_readwrite("map_params",           &rl_env::RLEngineConfig::map_params)
    .def_readwrite("sensor_params",        &rl_env::RLEngineConfig::sensor_params)
    .def_readwrite("uav_params",           &rl_env::RLEngineConfig::uav_params)
    .def_readwrite("map_gen_params",       &rl_env::RLEngineConfig::map_gen_params);

  // RLEngine (main interface)
  py::class_<rl_env::RLEngine>(m, "RLEngine")
    .def(py::init<>())
    .def(py::init<const rl_env::RLEngineConfig&>())
    .def("reset",               &rl_env::RLEngine::reset)
    .def("reset_with_seed",     &rl_env::RLEngine::resetWithSeed)
    .def("step",                &rl_env::RLEngine::step)
    .def("step_multi_agent",    &rl_env::RLEngine::stepMultiAgent)
    .def("get_observation",     &rl_env::RLEngine::getObservation)
    .def("get_obs_shape",       &rl_env::RLEngine::getObsShape)
    .def("get_action_dim",      &rl_env::RLEngine::getActionDim)
    .def("get_step_count",      &rl_env::RLEngine::getStepCount)
    .def("get_exploration_progress", &rl_env::RLEngine::getExplorationProgress)
    .def("is_episode_done",     &rl_env::RLEngine::isEpisodeDone)
    .def("get_full_map_slice",  &rl_env::RLEngine::getFullMapSlice)
    .def("get_agent_positions", &rl_env::RLEngine::getAgentPositions)
    .def("get_occupied_positions", &rl_env::RLEngine::getOccupiedPositions)
    .def("set_config",          &rl_env::RLEngine::setConfig);
}
