"""Observation space builder for RL environments."""

import numpy as np
from gymnasium import spaces


class ObservationBuilder:
    """
    Builds observations from C++ engine data.

    Observation layout:
    - Local voxel grid: [3, grid_z, grid_xy, grid_xy] one-hot (occupied/free/unknown)
    - UAV state: [pos_x, pos_y, pos_z, vel_x, vel_y, vel_z, yaw, yaw_rate] normalized
    - Nearest frontier: [dx, dy, dz, distance] normalized
    - Exploration progress: [ratio]
    """

    def __init__(self, config=None):
        config = config or {}
        self.grid_size_xy = config.get("grid_size_xy", 11)  # half_size=5
        self.grid_size_z = config.get("grid_size_z", 5)      # half_size=2
        self.normalize = config.get("normalize", True)

    def get_observation_space(self):
        grid_size = 3 * self.grid_size_z * self.grid_size_xy * self.grid_size_xy
        total_dim = grid_size + 8 + 4 + 1  # 1815 + 8 + 4 + 1 = 1828

        if self.normalize:
            return spaces.Box(low=-1.0, high=1.0, shape=(total_dim,), dtype=np.float32)
        return spaces.Box(low=-np.inf, high=np.inf, shape=(total_dim,), dtype=np.float32)

    def build_observation(self, engine, agent_id=0):
        """Get raw observation from C++ engine and wrap as numpy."""
        raw_obs = engine.get_observation(agent_id)
        return np.array(raw_obs, dtype=np.float32)
