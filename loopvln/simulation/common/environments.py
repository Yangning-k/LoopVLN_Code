"""Habitat environment driven by the LoopVLN harness."""
from typing import Any, Dict, Optional

import habitat
from habitat import Config, Dataset
from habitat.core.simulator import Observations
from habitat_baselines.common.baseline_registry import baseline_registry

from loopvln.simulation.extensions.sensors import PoseChangeSensor


@baseline_registry.register_env(name="LoopVLNEnv")
class LoopVLNEnv(habitat.RLEnv):
    """No reward; ``info`` carries the task metrics."""

    def __init__(self, config: Config, dataset: Optional[Dataset] = None) -> None:
        super().__init__(config.TASK_CONFIG, dataset)
        self._pose_change = self.habitat_env.task.sensor_suite.get(PoseChangeSensor.cls_uuid)

    def reset(self) -> Observations:
        self._pose_change.start_episode()
        return super().reset()

    def get_reward_range(self):
        return (0.0, 0.0)

    def get_reward(self, observations: Observations) -> float:
        return 0.0

    def get_done(self, observations: Observations) -> bool:
        return self._env.episode_over

    def get_info(self, observations: Observations) -> Dict[Any, Any]:
        return self.habitat_env.get_metrics()
