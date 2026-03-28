"""RACER RL Exploration Environment for UAV swarms."""

__version__ = "0.1.0"

from gymnasium import register

register(
    id="RACER-UAV-Exploration-v0",
    entry_point="rl_exploration_env.envs.single_uav_exploration:SingleUAVExploration",
    max_episode_steps=500,
)
