#pragma once
// Top-level simulation engine exposed to Python via pybind11.
// Orchestrates VoxelMap, DepthSensor, UAVDynamics, MapGenerator, FrontierDetector.

#include "rl_env/types.h"
#include "rl_env/voxel_map.h"
#include "rl_env/depth_sensor.h"
#include "rl_env/uav_dynamics.h"
#include "rl_env/map_generator.h"
#include "rl_env/frontier_detector.h"
#include <memory>
#include <vector>
#include <Eigen/Core>

namespace rl_env {

struct RLEngineConfig {
  double sim_dt              = 0.1;     // simulation timestep (seconds)
  int    max_steps            = 500;     // max steps per episode
  int    num_agents           = 1;       // number of UAVs

  // Reward weights
  double w_new_area           = 100.0;   // new explored area reward scale
  double w_frontier_dist      = 0.05;    // approaching frontier reward
  double w_collision          = -10.0;   // collision penalty
  double w_time               = -0.01;   // time penalty per step
  double w_completion         = 50.0;    // episode completion bonus
  double w_vel_smooth         = -0.001;  // velocity smoothness penalty
  double w_yaw_change         = -0.001;  // yaw change penalty

  // Termination
  double exploration_threshold = 0.95;   // exploration ratio to consider done
  bool   collision_terminates  = true;   // whether collision ends episode

  // Sub-module parameters
  VoxelMapParams      map_params;
  DepthSensorParams  sensor_params;
  UAVParams          uav_params;
  MapGeneratorParams map_gen_params;
};

class RLEngine {
public:
  RLEngine();
  explicit RLEngine(const RLEngineConfig& config);
  ~RLEngine();

  // ===== Episode lifecycle =====
  void reset();
  void resetWithSeed(int seed);

  // ===== Simulation step =====
  StepResult step(const std::vector<double>& action);  // single agent
  std::vector<StepResult> stepMultiAgent(
      const std::vector<std::vector<double>>& actions);  // multi agent

  // ===== Observation =====
  std::vector<float> getObservation(int agent_id = 0) const;
  std::vector<int64_t> getObsShape() const;  // [channels, z, y, x, state_dim, frontier_dim, progress_dim]
  int getActionDim() const { return 4; }

  // ===== Status =====
  int    getStepCount() const { return step_count_; }
  double getExplorationProgress() const;
  bool   isEpisodeDone() const { return episode_done_; }

  // ===== Configuration =====
  void setConfig(const RLEngineConfig& config);
  const RLEngineConfig& getConfig() const { return config_; }

  // ===== Debug / Visualization =====
  std::vector<float> getFullMapSlice(double height) const;
  std::vector<Vec3> getAgentPositions() const;
  std::vector<Vec3> getOccupiedPositions() const;

private:
  RLEngineConfig config_;

  // Simulation components
  std::unique_ptr<VoxelMap>        voxel_map_;
  std::unique_ptr<DepthSensor>     depth_sensor_;
  std::unique_ptr<MapGenerator>    map_generator_;
  std::unique_ptr<FrontierDetector> frontier_detector_;

  // Per-agent state
  std::vector<std::unique_ptr<UAVDynamics>> agents_;

  // Tracking
  int    step_count_;
  double prev_explored_ratio_;
  double prev_frontier_dist_;
  bool   episode_done_;
  Vec3   map_min_, map_max_;
  int    current_seed_;

  // Internal methods
  void initializeNewMap();
  void resetAgents();
  double computeReward(int agent_id, const DepthScanResult& scan, bool collision);
  void updateExplorationProgress(const DepthScanResult& scan);
  std::vector<float> buildObservation(int agent_id) const;
};

}  // namespace rl_env
