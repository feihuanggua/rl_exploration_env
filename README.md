# rl_exploration_env

RL training environment for UAV exploration tasks, extracted from [RACER](https://github.com/SYSU-STAR/RACER) (RApid Collaborative EXploration with a Decentralized Multi-UAV System).

## Architecture

Hybrid **pybind11 C++ core + Python RL interface** design:

- **C++ Core** (`csrc/`): High-performance simulation engine (voxel map, ray casting, depth sensor, dynamics)
- **Python** (`python/`): Gymnasium/PettingZoo environment wrappers, reward shaping, training scripts

No ROS dependency — standalone build.

## Features

- Sparse voxel occupancy map with log-odds probabilistic updates
- DDA ray casting for depth rendering and map updates
- Simplified UAV velocity-control dynamics (4-DOF: vx, vy, vz, yaw_rate)
- Random map generation (pillar / maze types)
- BFS frontier detection for exploration guidance
- Dense reward shaping (new area, frontier approach, time penalty, collision, completion)
- Curriculum learning support (easy / medium / hard)
- PPO and MAPPO training pipelines

## Observation & Action Spaces

| Space | Shape | Description |
|-------|-------|-------------|
| Observation | `(1828,)` float32 | 3x5x11x11 voxel grid (1815) + UAV state (8) + frontier direction (4) + exploration progress (1) |
| Action | `(4,)` float32 in [-1, 1] | `[vx, vy, vz, yaw_rate]` normalized velocity commands |

## Reward Function

```
reward = w_new_area * delta_explored * 100      # primary exploration signal
       + w_frontier_dist * delta(frontier_dist)  # direction guidance
       + w_time * 1                              # time penalty
       + w_vel_smooth * |vel|                    # smoothness
       + w_yaw_change * |yaw_rate|               # yaw stability
       + w_collision * collision                  # collision penalty
       + w_completion * done                      # completion bonus
```

## Installation

### Prerequisites

- C++17 compiler (g++ 9+)
- Eigen3 (`libeigen3-dev`)
- pybind11 (`pip install pybind11`)
- OpenMP (optional, for parallel depth rendering)

### Build

```bash
cd rl_exploration_env
mkdir build && cd build
cmake .. -DPYTHON_EXECUTABLE=$(which python3) \
         -Dpybind11_DIR=$(python3 -c "import pybind11; print(pybind11.get_cmake_dir())")
make -j$(nproc)
```

### Python Dependencies

```bash
pip install stable-baselines3 gymnasium numpy pyyaml
```

### Verify

```bash
export PYTHONPATH=$(pwd)/build:$(pwd)/python
python -c "
from rl_env_core import RLEngine, RLEngineConfig
cfg = RLEngineConfig()
engine = RLEngine(cfg)
engine.reset_with_seed(42)
result = engine.step([0.5, 0.0, 0.0, 0.0])
print(f'Obs shape: {len(result.observation)}, Reward: {result.reward:.4f}')
"
```

## Quick Start

### Single-Agent PPO Training

```python
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''  # or remove to use GPU

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from rl_exploration_env.envs.single_uav_exploration import SingleUAVExploration

vec_env = make_vec_env(SingleUAVExploration, n_envs=4, seed=42)
model = PPO('MlpPolicy', vec_env, verbose=1,
            learning_rate=3e-4, n_steps=128, batch_size=64, n_epochs=4,
            policy_kwargs=dict(net_arch=[256, 256]))
model.learn(total_timesteps=100_000)
model.save('ppo_exploration')
```

### Curriculum Learning

```python
from rl_exploration_env.utils.curriculum import CurriculumScheduler

scheduler = CurriculumScheduler()
for level, config in scheduler:
    env = SingleUAVExploration(config=config)
    model.learn(total_timesteps=config['total_timesteps'], reset_num_timesteps=False)
```

## Project Structure

```
rl_exploration_env/
├── CMakeLists.txt
├── setup.py
├── csrc/                          # C++ core (no ROS)
│   ├── include/rl_env/
│   │   ├── types.h                # VoxelState, VoxelData, UAVState, configs
│   │   ├── hash_utils.h           # Vector3i hash for unordered_map
│   │   ├── voxel_map.h            # Sparse voxel occupancy map
│   │   ├── ray_caster.h           # DDA ray casting (Amanatides & Woo 1987)
│   │   ├── depth_sensor.h         # Voxel ray marching depth sensor
│   │   ├── uav_dynamics.h         # Simplified velocity-control dynamics
│   │   ├── map_generator.h        # Random pillar / maze map generation
│   │   ├── frontier_detector.h    # BFS frontier detection
│   │   └── rl_engine.h            # Simulation orchestrator
│   └── src/                       # Implementations + pybind11 bindings
├── python/rl_exploration_env/
│   ├── envs/
│   │   ├── single_uav_exploration.py   # Gymnasium single-agent
│   │   └── multi_uav_exploration.py    # PettingZoo multi-agent
│   ├── reward/exploration_reward.py
│   ├── observation/obs_builder.py
│   └── utils/config.py, curriculum.py
├── scripts/
│   ├── train_ppo.py
│   └── train_mappo.py
└── configs/env_config.yaml
```

## C++ Core Classes

| Class | Description | RACER Reference |
|-------|-------------|-----------------|
| `VoxelMap` | Sparse hash map occupancy with log-odds update & inflation | `plan_env/sdf_map.cpp` |
| `RayCaster` | 3D DDA voxel traversal | `plan_env/raycast.cpp` |
| `DepthSensor` | 64x64 voxel ray marching depth rendering | `local_sensing/pointcloud_render_node.cpp` |
| `UAVDynamics` | Position + velocity + yaw control model | `so3_quadrotor_simulator` |
| `MapGenerator` | Random pillar / maze maps | `map_generator/random_pilar_map.cpp` |
| `FrontierDetector` | BFS frontier cell detection | `active_perception/frontier_finder.cpp` |
| `RLEngine` | Top-level orchestrator + pybind11 bindings | — |

## GPU Support

For NVIDIA Blackwell GPUs (RTX 5070/5080/5090):

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

## Reference

- RACER: [SYSU-STAR/RACER](https://github.com/SYSU-STAR/RACER) — IEEE T-RO 2023 Best Paper
- DDA Ray Casting: Amanatides & Woo, "A Fast Voxel Traversal Algorithm", 1987
- PPO: Schulman et al., "Proximal Policy Optimization Algorithms", 2017
