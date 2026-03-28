"""Curriculum learning scheduler for progressive difficulty."""

import numpy as np


class CurriculumScheduler:
    """
    Curriculum learning: progressively increase environment difficulty.

    Stage 1 (Easy):   Small map, few obstacles, generous time
    Stage 2 (Medium): Medium map, more obstacles
    Stage 3 (Hard):   Large map, many obstacles, mixed types
    """

    STAGES = [
        {
            "map_x": 20.0, "map_y": 20.0, "map_z": 3.0,
            "num_obstacles": 10,
            "max_steps": 300,
            "exploration_threshold": 0.90,
            "num_agents": 1,
        },
        {
            "map_x": 30.0, "map_y": 30.0, "map_z": 3.0,
            "num_obstacles": 25,
            "max_steps": 500,
            "exploration_threshold": 0.92,
            "num_agents": 1,
        },
        {
            "map_x": 50.0, "map_y": 50.0, "map_z": 3.0,
            "num_obstacles": 40,
            "max_steps": 800,
            "exploration_threshold": 0.95,
            "num_agents": 1,
        },
    ]

    def __init__(self, num_stages=None):
        if num_stages is not None:
            self.stages = self.STAGES[:num_stages]
        else:
            self.stages = self.STAGES

    def get_stage(self, current_performance):
        """Select curriculum stage based on current exploration ratio."""
        if current_performance < 0.80:
            return self.stages[0]
        elif current_performance < 0.90:
            return self.stages[min(1, len(self.stages) - 1)]
        else:
            return self.stages[min(2, len(self.stages) - 1)]

    def get_stage_by_index(self, index):
        """Get stage by explicit index."""
        return self.stages[min(index, len(self.stages) - 1)]

    @property
    def num_stages(self):
        return len(self.stages)
