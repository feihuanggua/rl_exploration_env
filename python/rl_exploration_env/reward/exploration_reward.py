"""Exploration reward function for UAV tasks."""

import numpy as np


class ExplorationReward:
    """
    Dense reward function for exploration tasks.

    Components:
    - New area discovered (primary signal)
    - Approaching frontier (direction guidance)
    - Time penalty (efficiency)
    - Collision penalty (safety)
    - Completion bonus (sparse final goal)
    - Velocity smoothness (flight quality)
    """

    def __init__(self, config=None):
        config = config or {}

        self.w_new_area = config.get("w_new_area", 100.0)
        self.w_frontier_dist = config.get("w_frontier_dist", 0.05)
        self.w_collision = config.get("w_collision", -10.0)
        self.w_time = config.get("w_time", -0.01)
        self.w_completion = config.get("w_completion", 50.0)
        self.w_vel_smooth = config.get("w_vel_smooth", -0.001)
        self.w_yaw_change = config.get("w_yaw_change", -0.001)

        self.prev_explored_ratio = 0.0
        self.prev_frontier_dist = float("inf")

    def compute_reward(self, info_dict, done, truncated):
        reward = 0.0

        # 1. New discovered area (primary reward)
        delta_explored = info_dict.get("explored_ratio", 0.0) - self.prev_explored_ratio
        reward += delta_explored * self.w_new_area

        # 2. Approaching frontier
        frontier_dist = info_dict.get("frontier_dist", float("inf"))
        if frontier_dist < self.prev_frontier_dist:
            reward += (self.prev_frontier_dist - frontier_dist) * self.w_frontier_dist

        # 3. Time penalty
        reward += self.w_time

        # 4. Velocity smoothness
        velocity = info_dict.get("velocity", [0, 0, 0])
        vel_norm = np.linalg.norm(velocity) if isinstance(velocity, (list, np.ndarray)) else 0
        reward += self.w_vel_smooth * vel_norm

        # 5. Yaw change penalty
        yaw_change = info_dict.get("yaw_change", 0)
        reward += self.w_yaw_change * abs(yaw_change)

        # 6. Collision penalty
        if info_dict.get("collision", False):
            reward += self.w_collision

        # 7. Completion bonus
        if done and info_dict.get("explored_ratio", 0) >= 0.95:
            reward += self.w_completion

        # Update tracking
        self.prev_explored_ratio = info_dict.get("explored_ratio", 0.0)
        self.prev_frontier_dist = frontier_dist

        return reward

    def reset(self):
        self.prev_explored_ratio = 0.0
        self.prev_frontier_dist = float("inf")
