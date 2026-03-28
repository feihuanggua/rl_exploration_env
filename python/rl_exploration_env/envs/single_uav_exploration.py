"""Single UAV exploration environment (Gymnasium compatible)."""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

try:
    from rl_env_core import RLEngine, RLEngineConfig
except ImportError:
    raise ImportError(
        "C++ core not found. Run: cd rl_exploration_env && pip install -e ."
    )

from ..observation.obs_builder import ObservationBuilder
from ..reward.exploration_reward import ExplorationReward


class SingleUAVExploration(gym.Env):
    """
    Single UAV exploration environment.

    Observation: [local_voxel_grid(1815), uav_state(8), frontier_dir(4), progress(1)] = 1828
    Action: [vx, vy, vz, yaw_rate] in [-1, 1]
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(self, config=None, render_mode=None):
        super().__init__()
        self.config = config or {}
        self.render_mode = render_mode

        # Initialize C++ engine
        self.engine = RLEngine()
        self._engine_cfg = RLEngineConfig()
        self._apply_config()

        # Observation and action spaces
        obs_shape = self.engine.get_obs_shape()
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(obs_shape[0],), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.engine.get_action_dim(),), dtype=np.float32
        )

        # Observation builder and reward function
        self.obs_builder = ObservationBuilder(self.config)
        self.reward_fn = ExplorationReward(self.config)

    def _apply_config(self):
        cfg = self._engine_cfg
        cfg.sim_dt = self.config.get("sim_dt", 0.1)
        cfg.max_steps = self.config.get("max_steps", 500)
        cfg.num_agents = 1

        # Reward weights
        cfg.w_new_area = self.config.get("w_new_area", 100.0)
        cfg.w_frontier_dist = self.config.get("w_frontier_dist", 0.05)
        cfg.w_collision = self.config.get("w_collision", -10.0)
        cfg.w_time = self.config.get("w_time", -0.01)
        cfg.w_completion = self.config.get("w_completion", 50.0)
        cfg.w_vel_smooth = self.config.get("w_vel_smooth", -0.001)
        cfg.w_yaw_change = self.config.get("w_yaw_change", -0.001)
        cfg.exploration_threshold = self.config.get("exploration_threshold", 0.95)
        cfg.collision_terminates = self.config.get("collision_terminates", True)

        # Map params
        cfg.map_gen_params.x_size = self.config.get("map_x", 30.0)
        cfg.map_gen_params.y_size = self.config.get("map_y", 30.0)
        cfg.map_gen_params.z_size = self.config.get("map_z", 3.0)
        cfg.map_gen_params.num_obstacles = self.config.get("num_obstacles", 25)

        self.engine.set_config(cfg)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.engine.reset_with_seed(seed)
        else:
            self.engine.reset()

        self.reward_fn.reset()
        obs = np.array(self.engine.get_observation(0), dtype=np.float32)
        info = self._get_info()

        return obs, info

    def step(self, action):
        action = np.asarray(action, dtype=np.float64).flatten().tolist()
        result = self.engine.step(action)

        obs = np.array(result.observation, dtype=np.float32)
        info = self._parse_info(result.info)

        # Use C++ reward by default, can override with custom reward
        reward = result.reward

        terminated = result.done
        truncated = self.engine.get_step_count() >= self._engine_cfg.max_steps

        return obs, reward, terminated, truncated, info

    def _get_info(self):
        return {
            "explored_ratio": self.engine.get_exploration_progress(),
            "step_count": self.engine.get_step_count(),
        }

    def _parse_info(self, info_list):
        keys = [
            "explored_ratio", "frontier_dist", "collision",
            "step_count", "vx", "vy", "vz", "yaw_change",
        ]
        return {k: v for k, v in zip(keys, info_list)}

    def close(self):
        pass

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_array()
        return None

    def _render_array(self):
        """Return a simple visualization as RGB array."""
        slice_data = self.engine.get_full_map_slice(1.0)
        if not slice_data:
            return np.zeros((100, 100, 3), dtype=np.uint8)

        nx = int(self._engine_cfg.map_gen_params.x_size / 0.1)
        ny = int(self._engine_cfg.map_gen_params.y_size / 0.1)
        img = np.zeros((ny, nx, 3), dtype=np.uint8)

        for i, val in enumerate(slice_data):
            y, x = divmod(i, nx)
            if 0 <= y < ny and 0 <= x < nx:
                if val == 2.0:  # OCCUPIED
                    img[y, x] = [128, 128, 128]
                elif val == 1.0:  # FREE
                    img[y, x] = [220, 220, 220]
                else:  # UNKNOWN
                    img[y, x] = [40, 40, 40]

        # Draw agent position
        positions = self.engine.get_agent_positions()
        for pos in positions:
            px = int((pos[0] + self._engine_cfg.map_gen_params.x_size / 2) / 0.1)
            py = int((pos[1] + self._engine_cfg.map_gen_params.y_size / 2) / 0.1)
            if 0 <= py < ny and 0 <= px < nx:
                for dy in range(-2, 3):
                    for dx in range(-2, 3):
                        if 0 <= py + dy < ny and 0 <= px + dx < nx:
                            img[py + dy, px + dx] = [255, 0, 0]

        return img
