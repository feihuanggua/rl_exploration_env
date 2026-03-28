"""Environment configuration management."""

import yaml
from pathlib import Path


DEFAULT_CONFIG = {
    "sim_dt": 0.1,
    "max_steps": 500,
    "num_agents": 1,
    "map_x": 30.0,
    "map_y": 30.0,
    "map_z": 3.0,
    "num_obstacles": 25,
    "exploration_threshold": 0.95,
    "collision_terminates": True,
    "w_new_area": 100.0,
    "w_frontier_dist": 0.05,
    "w_collision": -10.0,
    "w_time": -0.01,
    "w_completion": 50.0,
    "w_vel_smooth": -0.001,
    "w_yaw_change": -0.001,
    "grid_size_xy": 11,
    "grid_size_z": 5,
}


class EnvConfig:
    """Environment configuration with YAML support."""

    def __init__(self, config=None):
        self._config = DEFAULT_CONFIG.copy()
        if config:
            self._config.update(config)
        if isinstance(config, str):
            self.load_yaml(config)

    def load_yaml(self, path):
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        if data:
            self._config.update(data)

    def __getitem__(self, key):
        return self._config.get(key)

    def get(self, key, default=None):
        return self._config.get(key, default)

    def update(self, other):
        if isinstance(other, dict):
            self._config.update(other)

    def as_dict(self):
        return dict(self._config)
