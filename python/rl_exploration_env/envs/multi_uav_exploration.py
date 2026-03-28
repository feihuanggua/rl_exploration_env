"""Multi-UAV exploration environment (PettingZoo Parallel API)."""

import numpy as np
from pettingzoo.utils import parallel_to_aec_wrapper
from pettingzoo.parallel_env import ParallelEnv
from gymnasium import spaces

try:
    from rl_env_core import RLEngine, RLEngineConfig
except ImportError:
    raise ImportError(
        "C++ core not found. Run: cd rl_exploration_env && pip install -e ."
    )


class MultiUAVExploration(ParallelEnv):
    """
    Multi-UAV collaborative exploration environment.

    Multiple UAVDynamics instances share a single VoxelMap.
    Communication is implicit through shared map updates.
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self, config=None, render_mode=None):
        super().__init__()
        self.config = config or {}
        self.render_mode = render_mode
        self.num_agents = self.config.get("num_agents", 3)

        # Initialize C++ engine
        self.engine = RLEngine()
        self._apply_config()

        # Agent IDs
        self.agents = [f"uav_{i}" for i in range(self.num_agents)]
        self.possible_agents = list(self.agents)

        # Spaces
        obs_shape = self.engine.get_obs_shape()
        obs_space = spaces.Box(
            low=-1.0, high=1.0, shape=(obs_shape[0],), dtype=np.float32
        )
        action_space = spaces.Box(
            low=-1.0, high=1.0,
            shape=(self.engine.get_action_dim(),),
            dtype=np.float32,
        )

        self.observation_spaces = {agent: obs_space for agent in self.agents}
        self.action_spaces = {agent: action_space for agent in self.agents}

    def _apply_config(self):
        cfg = RLEngineConfig()
        cfg.sim_dt = self.config.get("sim_dt", 0.1)
        cfg.max_steps = self.config.get("max_steps", 500)
        cfg.num_agents = self.num_agents

        cfg.w_new_area = self.config.get("w_new_area", 100.0)
        cfg.w_collision = self.config.get("w_collision", -10.0)
        cfg.w_time = self.config.get("w_time", -0.01)
        cfg.w_completion = self.config.get("w_completion", 50.0)
        cfg.exploration_threshold = self.config.get("exploration_threshold", 0.95)
        cfg.collision_terminates = self.config.get("collision_terminates", True)

        cfg.map_gen_params.x_size = self.config.get("map_x", 30.0)
        cfg.map_gen_params.y_size = self.config.get("map_y", 30.0)
        cfg.map_gen_params.z_size = self.config.get("map_z", 3.0)
        cfg.map_gen_params.num_obstacles = self.config.get("num_obstacles", 25)

        self.engine.set_config(cfg)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.engine.reset_with_seed(seed)
        else:
            self.engine.reset()

        self.agents = list(self.possible_agents)
        observations = {}
        infos = {}

        for agent in self.agents:
            agent_id = int(agent.split("_")[1])
            observations[agent] = np.array(
                self.engine.get_observation(agent_id), dtype=np.float32
            )
            infos[agent] = {
                "explored_ratio": self.engine.get_exploration_progress(),
                "step_count": self.engine.get_step_count(),
            }

        return observations, infos

    def step(self, actions):
        action_list = [
            actions[agent].tolist() for agent in self.agents
        ]

        results = self.engine.step_multi_agent(action_list)

        observations = {}
        rewards = {}
        terminateds = {}
        truncateds = {}
        infos = {}

        for i, agent in enumerate(self.agents):
            agent_id = int(agent.split("_")[1])
            observations[agent] = np.array(
                results[i].observation, dtype=np.float32
            )
            rewards[agent] = results[i].reward
            terminateds[agent] = results[i].done
            truncateds[agent] = (
                self.engine.get_step_count()
                >= self.engine.get_config().max_steps
            )
            infos[agent] = self._parse_info(results[i].info)

        terminations = {agent: terminateds[agent] for agent in self.agents}
        truncations = {agent: truncateds[agent] for agent in self.agents}

        if all(terminateds.values()):
            self.agents = []

        return observations, rewards, terminations, truncations, infos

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
        slice_data = self.engine.get_full_map_slice(1.0)
        nx = int(self.engine.get_config().map_gen_params.x_size / 0.1)
        ny = int(self.engine.get_config().map_gen_params.y_size / 0.1)
        img = np.zeros((ny, nx, 3), dtype=np.uint8)

        for i, val in enumerate(slice_data):
            y, x = divmod(i, nx)
            if 0 <= y < ny and 0 <= x < nx:
                if val == 2.0:
                    img[y, x] = [128, 128, 128]
                elif val == 1.0:
                    img[y, x] = [220, 220, 220]

        positions = self.engine.get_agent_positions()
        colors = [[255, 0, 0], [0, 255, 0], [0, 0, 255],
                  [255, 255, 0], [255, 0, 255], [0, 255, 255]]
        for i, pos in enumerate(positions):
            px = int((pos[0] + self.engine.get_config().map_gen_params.x_size / 2) / 0.1)
            py = int((pos[1] + self.engine.get_config().map_gen_params.y_size / 2) / 0.1)
            color = colors[i % len(colors)]
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    if 0 <= py + dy < ny and 0 <= px + dx < nx:
                        img[py + dy, px + dx] = color

        return img
