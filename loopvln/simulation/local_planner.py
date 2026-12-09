"""One-step local planner of the FMM controller.

The fast-marching distance field and the one-step ring around the agent follow
the short-term-goal planner of Object-Goal-Navigation (Chaplot et al., MIT
License; ``get_mask`` and the masked scikit-fmm call come from it); see
THIRD_PARTY_NOTICES.md.
"""
from typing import Any, Optional, Sequence

import numpy as np
import skfmm
from numpy import ma
from scipy.spatial.distance import cdist

FORWARD, TURN_LEFT, TURN_RIGHT = 1, 2, 3
STEP_CELLS = 5  # radius of the ring of candidate next cells


def get_mask(sx, sy, scale, step_size):
    size = int(step_size // scale) * 2 + 1
    mask = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            if ((i + 0.5) - (size // 2 + sx)) ** 2 + \
               ((j + 0.5) - (size // 2 + sy)) ** 2 <= \
                    step_size ** 2 \
               and ((i + 0.5) - (size // 2 + sx)) ** 2 + \
               ((j + 0.5) - (size // 2 + sy)) ** 2 > \
                    (step_size - 1) ** 2:
                mask[i, j] = 1

    mask[size // 2, size // 2] = 1
    return mask


def geodesic_distance_field(free: np.ndarray, goal: Sequence[int]) -> np.ndarray:
    """Fast-marching distance in cells from every free cell to goal; blocked and
    unreachable cells get the largest distance plus one."""
    speed = ma.masked_values(free * 1, 0)
    speed[goal[0], goal[1]] = 0
    distance = skfmm.distance(speed, dx=1)
    return ma.filled(distance, np.max(distance) + 1)


def nearest_free_cell(free: np.ndarray, cell: Sequence[int]) -> np.ndarray:
    candidates = np.argwhere(free != 0)
    if len(candidates) == 0:
        return np.array([int(cell[0]), int(cell[1])])
    return np.array(candidates[np.argmin(cdist([cell], candidates))])


def turn_toward(facing: np.ndarray, offset: np.ndarray, turn_angle_deg: float) -> int:
    """FORWARD while offset is within half a turn of facing, else the turn toward
    it. Vectors are (row, column); a positive cross product means turn right."""
    a = facing / (np.linalg.norm(facing) + 1e-5)
    b = offset / (np.linalg.norm(offset) + 1e-5)
    cross = a[0] * b[1] - a[1] * b[0]
    angle = np.degrees(np.arccos(np.dot(a, b)))
    if cross > 0 and angle >= turn_angle_deg / 2 + 0.01:
        return TURN_RIGHT
    if cross < 0 and angle >= turn_angle_deg / 2:
        return TURN_LEFT
    return FORWARD


class LocalFMMPlanner:
    """Next discrete action toward a goal cell of the controller's occupancy map."""

    def __init__(self, resolution_cm: float, turn_angle_deg: float) -> None:
        self.cells_per_m = 100 / resolution_cm
        self.turn_angle_deg = turn_angle_deg
        self.distance_field: Optional[np.ndarray] = None

    def next_action(self, map_pose: Sequence[Any], goal_cell: Sequence[int],
                    traversible: np.ndarray, collision_map: np.ndarray) -> int:
        """map_pose is (x, y, yaw in degrees) with x, y in metres; the map row is
        y and the column x. Marks collisions as blocked in traversible (pass a
        copy). Returns FORWARD, TURN_LEFT or TURN_RIGHT."""
        traversible[collision_map == 1] = 0
        if traversible[goal_cell[0], goal_cell[1]] == 0:
            goal_cell = nearest_free_cell(traversible, goal_cell)
        self.distance_field = geodesic_distance_field(traversible, goal_cell)
        x, y, yaw = map_pose
        position = np.array([y * self.cells_per_m, x * self.cells_per_m])
        target = self._step_target(position)
        if target is None:
            return TURN_LEFT
        theta = np.radians(-1 * yaw)
        facing = np.array([-np.sin(theta), np.cos(theta)])
        return turn_toward(facing, target - position, self.turn_angle_deg)

    def _step_target(self, position: np.ndarray) -> Optional[np.ndarray]:
        """Cell of the step ring (or the agent's own cell) closest to the goal;
        None when the ring window leaves the map."""
        field = self.distance_field
        row, col = int(position[0]), int(position[1])
        ring = get_mask(position[0] - row, position[1] - col, 1, STEP_CELLS)
        padded = np.pad(field, STEP_CELLS, "constant", constant_values=np.max(field))
        window = padded[row:row + 2 * STEP_CELLS + 1, col:col + 2 * STEP_CELLS + 1].copy()
        if window.shape != ring.shape:
            return None
        window *= ring
        window += (1 - ring) * 1e5
        best_row, best_col = np.unravel_index(np.argmin(window), window.shape)
        return np.array([row + best_row - STEP_CELLS, col + best_col - STEP_CELLS])
