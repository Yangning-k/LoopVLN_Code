"""Odometry observation for the LoopVLN Habitat environment.

The floor-plane pose convention (x = -z, y = -x of the Habitat position, yaw from
the rotation's Euler angles) follows Object-Goal-Navigation (Chaplot et al.,
MIT License); see THIRD_PARTY_NOTICES.md.
"""
from typing import Any, Sequence, Tuple

import numpy as np
import quaternion
from gym import spaces
from habitat.core.registry import registry
from habitat.core.simulator import Sensor, SensorTypes


def planar_pose(position: Sequence[float], rotation: Any) -> Tuple[Any, Any, Any]:
    """Pose (x, y, yaw) of a Habitat position and rotation on the floor plane."""
    x = -position[2]
    y = -position[0]
    euler = quaternion.as_euler_angles(rotation)
    if (euler[0] % (2 * np.pi)) < 0.1 or (euler[0] % (2 * np.pi)) > 2 * np.pi - 0.1:
        yaw = euler[1]
    else:
        yaw = 2 * np.pi - euler[1]
    if yaw > np.pi:
        yaw -= 2 * np.pi
    return x, y, yaw


def relative_pose_change(current: Sequence[float], previous: Sequence[float]) -> Tuple[Any, Any, Any]:
    """Motion from previous to current, expressed in the previous pose's frame."""
    x1, y1, o1 = previous
    x2, y2, o2 = current
    bearing = np.arctan2(y2 - y1, x2 - x1) - o1
    distance = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5
    return distance * np.cos(bearing), distance * np.sin(bearing), o2 - o1


@registry.register_sensor
class PoseChangeSensor(Sensor):
    """[dx, dy, dyaw] since the previous observation; an episode's first
    observation is measured from the episode's start pose."""

    cls_uuid: str = "pose_change"

    def __init__(self, sim: Any, config: Any, *args: Any, **kwargs: Any) -> None:
        self._sim = sim
        self._previous = None
        super().__init__(config=config)

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def _get_sensor_type(self, *args: Any, **kwargs: Any):
        return SensorTypes.TACTILE

    def _get_observation_space(self, *args: Any, **kwargs: Any):
        return spaces.Box(low=-100.0, high=100.0, shape=(3,), dtype=np.float64)

    def start_episode(self) -> None:
        self._previous = None

    def get_observation(self, observations: Any, *args: Any, episode: Any, **kwargs: Any):
        if self._previous is None:
            x, y, z, w = episode.start_rotation
            self._previous = planar_pose(episode.start_position, np.quaternion(w, x, y, z))
        state = self._sim.get_agent_state(0)
        current = planar_pose(state.position, state.rotation)
        change = relative_pose_change(current, self._previous)
        self._previous = current
        return list(change)
