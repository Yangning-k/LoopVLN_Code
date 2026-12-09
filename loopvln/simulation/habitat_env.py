"""Habitat environment and segment executor of the harness.

Only this module imports Habitat, so the harness stays independent of Habitat objects. Poses come from the
integrated odometry of the ``pose_change`` sensor, never from the simulator state. The executor runs primitives,
four-view panoramas, and the harness's geometric moves (BACKTRACK hops and the fallback move), which a local
fast-marching planner drives over a map built from depth and collisions.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from loopvln.geometry import (
    depth_to_meters, floor_clearances, integrate_relative_pose, map_frame_pose,
)
from loopvln.harness.types import ActionCall, EpisodeState, ExecutionSegment, ExecutionStep, Observation, Pose2D

_PRIMITIVES = ("STEP_FORWARD", "TURN_LEFT", "TURN_RIGHT", "STOP")
# Panorama: twelve 30-degree left turns; views kept before the first turn and after turns 3, 6 and 9.
_SCAN_VIEWS = {3: ("left", 90), 6: ("back", 180), 9: ("right", -90)}


def _displacement(before: Optional[Pose2D], after: Optional[Pose2D]) -> Optional[float]:
    if before is None or after is None:
        return None
    return math.sqrt((after.x - before.x) ** 2 + (after.z - before.z) ** 2)


class HabitatEnvironment:
    def __init__(self, config: Any) -> None:
        try:
            from habitat_baselines.common.environments import get_env_class
            from loopvln.simulation.common.env_utils import construct_envs
            from loopvln.simulation.common import environments  # noqa: F401  (registers LoopVLNEnv)
        except ImportError as exc:
            raise RuntimeError("the Habitat environment requires the LoopVLN simulation environment") from exc
        self.config = config
        self._envs = construct_envs(
            config,
            get_env_class(config.ENV_NAME),
            auto_reset_done=False,
            episodes_allowed=getattr(config.TASK_CONFIG.DATASET, "EPISODES_ALLOWED", None),
        )
        self.current_episode_id = "unknown"
        self.instruction = ""
        self._obs = None
        self._dones = [False]
        self._infos = [{}]
        self._last_metrics: Dict[str, Any] = {}
        self.view_observations: Dict[str, Observation] = {}
        self._scan_counter = 0
        self._has_panorama = False
        self._pose = Pose2D()
        self._step_index = 0
        self._visits: Dict[Any, int] = {}
        self._last_cell: Any = None

    def reset(self, episode_id: Optional[str] = None, instruction: Optional[str] = None) -> Observation:
        raw = self._envs.reset()
        self._obs = raw[0]
        try:
            self.current_episode_id = str(self._envs.current_episodes()[0].episode_id)
        except Exception:
            self.current_episode_id = str(episode_id or "unknown")
        raw_instruction = self._obs.get("instruction", "")
        if isinstance(raw_instruction, dict):
            raw_instruction = raw_instruction.get("text", "")
        self.instruction = str(instruction or raw_instruction)
        self._dones = [False]
        self._infos = [{}]
        self.view_observations = {}
        self._scan_counter = 0
        self._has_panorama = False
        self._pose = Pose2D()
        self._step_index = 0
        self._visits = {}
        self._last_cell = None
        self._integrate_pose_change()
        return self.observe()

    def _integrate_pose_change(self) -> None:
        delta = (self._obs or {}).get("pose_change")
        if delta is not None and len(delta) >= 3:
            self._pose = integrate_relative_pose(self._pose, delta)
        key = self._visit_key(self._pose)
        if key != self._last_cell:
            self._visits[key] = self._visits.get(key, 0) + 1
            self._last_cell = key

    @staticmethod
    def _visit_key(pose: Pose2D) -> Any:
        return (round(pose.x / 0.5), round(pose.z / 0.5))

    def observe(self) -> Observation:
        raw = self._obs or {}
        visits = self._visits.get(self._visit_key(self._pose), 1)
        metadata: Dict[str, Any] = {
            "has_panorama": bool(self._has_panorama or raw.get("harness_has_panorama", False)),
            "revisit_score": min(1.0, max(0.0, (visits - 1) / 4.0)),
        }
        clearance = floor_clearances(raw.get("depth"), self.config)
        if clearance is not None:
            metadata["floor_clearance_m"] = clearance
        return Observation(
            step=self._step_index,
            rgb=raw.get("rgb"),
            depth=raw.get("depth"),
            pose=Pose2D(self._pose.x, self._pose.z, self._pose.yaw),
            view_observations=dict(self.view_observations),
            metadata=metadata,
        )

    @staticmethod
    def _action_id(name: str) -> int:
        from habitat.sims.habitat_simulator.actions import HabitatSimActions

        return int({
            "STOP": HabitatSimActions.STOP,
            "STEP_FORWARD": HabitatSimActions.MOVE_FORWARD,
            "TURN_LEFT": HabitatSimActions.TURN_LEFT,
            "TURN_RIGHT": HabitatSimActions.TURN_RIGHT,
        }[name])

    def step(self, action: ActionCall) -> Observation:
        had_panorama = self._has_panorama
        had_views = bool(self.view_observations)
        outputs = self._envs.step([{"action": self._action_id(action.name)}])
        self._obs, _, self._dones, self._infos = [list(item) for item in zip(*outputs)]
        self._obs = self._obs[0]
        self._step_index += 1
        self._integrate_pose_change()
        is_turn = action.name in ("TURN_LEFT", "TURN_RIGHT")
        # A panorama stays attached while the robot only turns in place.
        preserve_panorama = had_panorama and is_turn
        if preserve_panorama:
            self._obs["harness_has_panorama"] = True
        if had_views and not is_turn:
            self.view_observations = {}
        self._has_panorama = bool(preserve_panorama)
        self._last_metrics = dict(self._infos[0] or {})
        return self.observe()

    def _retain_view(self, observation: Observation, role: str, relative_heading_deg: int) -> str:
        view_id = "scan-%03d-view-%02d" % (self._scan_counter, len(self.view_observations))
        metadata = dict(observation.metadata)
        metadata.update({
            "view_role": role,
            "relative_heading_deg": int(relative_heading_deg),
            "world_heading_deg": None if observation.pose is None else round(math.degrees(observation.pose.yaw) % 360.0, 1),
            "capture_pose": None if observation.pose is None else {
                "x": round(observation.pose.x, 3),
                "z": round(observation.pose.z, 3),
            },
        })
        self.view_observations[view_id] = Observation(
            step=observation.step, rgb=observation.rgb, depth=observation.depth, pose=observation.pose, metadata=metadata,
        )
        return view_id

    def bootstrap(self) -> ExecutionSegment:
        """Four-view panorama (front, left, back, right) by twelve 30-degree turns, ending at the start heading."""
        steps = []
        action = ActionCall("SCAN_PANORAMA", {})
        self._scan_counter += 1
        self.view_observations = {}
        view_ids = [self._retain_view(self.observe(), "front", 0)]
        for index in range(12):
            before = self.observe()
            after = self.step(ActionCall("TURN_LEFT", {}))
            metadata = {}
            if index + 1 in _SCAN_VIEWS:
                role, relative = _SCAN_VIEWS[index + 1]
                metadata["view_id"] = self._retain_view(after, role, relative)
                view_ids.append(metadata["view_id"])
            steps.append(ExecutionStep(index, action, before, after, metadata=metadata))
            if self.is_done():
                break
        if self._obs is not None:
            self._obs["harness_has_panorama"] = True
        self._has_panorama = True
        return ExecutionSegment(
            "bootstrap-000001", action, steps,
            "bootstrap_complete" if not self.is_done() else "environment_step_limit",
            not self.is_done(), {"has_panorama": True, "view_count": len(view_ids), "view_ids": view_ids},
        )

    def restore_panorama(self, views: Dict[str, Observation]) -> None:
        """Re-attach views captured nearby; each keeps its own capture pose, so projections stay valid."""
        self.view_observations = dict(views)
        if self._obs is not None:
            self._obs["harness_has_panorama"] = True
        self._has_panorama = True

    def is_done(self) -> bool:
        return bool(self._dones[0])

    def get_metrics(self) -> Dict[str, Any]:
        return dict(self._last_metrics)

    def close(self) -> None:
        self._envs.close()


class HabitatExecutor:
    """Runs primitives, panoramas, and geometric moves (``GO_TO_POINT``) with the local FMM controller."""

    def __init__(self, config: Any, max_segment_steps: int = 30, max_local_goal_m: float = 2.0) -> None:
        self.controller = FMMController(config, max_local_goal_m=max_local_goal_m)
        self.max_segment_steps = max_segment_steps
        self._counter = 0

    def reset(self) -> None:
        self._counter = 0
        self.controller.reset()

    def execute(self, action: ActionCall, environment: HabitatEnvironment, episode: EpisodeState) -> ExecutionSegment:
        self._counter += 1
        segment_id = "segment-%06d" % self._counter
        if environment.is_done():
            return ExecutionSegment(segment_id, action, [], "environment_step_limit", False, {"reason": "environment_done"})
        if action.name in _PRIMITIVES:
            before = environment.observe()
            after = environment.step(action)
            displacement = _displacement(before.pose, after.pose)
            collided = action.name == "STEP_FORWARD" and (displacement is None or displacement < 0.01)
            return ExecutionSegment(
                segment_id, action, [ExecutionStep(0, action, before, after, collided=collided)],
                "stop" if action.name == "STOP" else "action_success", True,
                {
                    "collision_count": int(collided),
                    "displacement": displacement,
                    "yaw_change": None if before.pose is None or after.pose is None else after.pose.yaw - before.pose.yaw,
                },
            )
        if action.name == "SCAN_PANORAMA":
            segment = environment.bootstrap()
            segment.segment_id = segment_id
            return segment
        if action.name == "GO_TO_POINT":
            max_steps = min(self.max_segment_steps, max(1, int(action.arguments.get("_max_steps", self.max_segment_steps))))
            return self.controller.execute(action, environment, max_steps, segment_id)
        raise ValueError("Unsupported Habitat action: %s" % action.name)


class FMMController:
    """Local FMM controller with an estimated map frame and accumulated collision/depth observations."""

    _FRAME_MARGIN_CELLS = 12
    _FLOOR_OFFSET_LIMIT_M = 0.4
    _FLOOR_OFFSET_WINDOW = 9

    def __init__(self, config: Any, max_local_goal_m: Optional[float] = None) -> None:
        import numpy as np
        from loopvln.simulation.local_planner import LocalFMMPlanner

        self.np = np
        self.config = config
        self.resolution = float(config.MAP.MAP_RESOLUTION)
        self.map_size = int(config.MAP.MAP_SIZE_CM // config.MAP.MAP_RESOLUTION)
        self.max_local_goal_m = float(max_local_goal_m) if max_local_goal_m is not None else None
        self.origin: Optional[Pose2D] = None
        self.planner = LocalFMMPlanner(self.resolution, config.TASK_CONFIG.SIMULATOR.TURN_ANGLE)
        self.observed_free = np.zeros((self.map_size, self.map_size), dtype=bool)
        self.depth_obstacles = np.zeros_like(self.observed_free)
        self.collision_map = np.zeros_like(self.observed_free)
        self.floor_offsets: List[float] = []
        self.frame_reset_count = 0

    def _map_pose(self, pose: Pose2D) -> Any:
        if self.origin is None:
            self.origin = Pose2D(pose.x, pose.z, pose.yaw)
        relative = map_frame_pose(pose, Pose2D(self.origin.x, self.origin.z, 0.0))
        return self.np.array([
            self.map_size * self.resolution / 200.0 + relative[0],
            self.map_size * self.resolution / 200.0 + relative[1],
            relative[2],
        ], dtype=float)

    def reset(self) -> None:
        self.origin = None
        self.floor_offsets = []
        self.observed_free.fill(0)
        self.depth_obstacles.fill(0)
        self.collision_map.fill(0)
        self.frame_reset_count = 0

    def _outside_frame(self, cell: Any) -> bool:
        margin = self._FRAME_MARGIN_CELLS
        return any(float(value) < margin or float(value) >= self.map_size - margin for value in cell)

    def _recenter(self, pose: Pose2D) -> None:
        """Move the local frame onto ``pose`` and translate the retained maps with it."""
        if self.origin is None:
            self._map_pose(pose)
            return
        step = self.resolution / 100.0
        dc = int(round((pose.x - self.origin.x) / step))
        dr = int(round((pose.z - self.origin.z) / step))
        for name in ("observed_free", "depth_obstacles", "collision_map"):
            old = getattr(self, name)
            new = self.np.zeros_like(old)
            rows, cols = old.shape
            r0, r1 = max(0, -dr), min(rows, rows - dr)
            c0, c1 = max(0, -dc), min(cols, cols - dc)
            if r0 < r1 and c0 < c1:
                new[r0:r1, c0:c1] = old[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
            setattr(self, name, new)
        self.origin = Pose2D(self.origin.x + dc * step, self.origin.z + dr * step, self.origin.yaw)
        self.frame_reset_count += 1

    def _ensure_local_frame(self, pose: Pose2D) -> None:
        if self.origin is None:
            self._map_pose(pose)
        if self._outside_frame(self._map_cell(pose)):
            self._recenter(pose)

    def _floor_offset(self, depth: Any, fy: float, cy: float, agent_height: float) -> float:
        """Visible-floor height relative to the navmesh-based camera height.

        MP3D meshes and the recomputed navmesh can disagree by tens of centimetres, which
        otherwise turns flat floor into obstacles. Only frames whose bottom rows form one
        plane (depth * (y - cy) constant) update the estimate; others keep the running median.
        """
        np = self.np
        height, width = depth.shape[:2]
        rows = np.arange(int(height * 0.80), int(height * 0.98), 4)
        band = depth[:, int(width * 0.40):int(width * 0.60)]
        medians = np.array([np.nanmedian(band[y]) if np.isfinite(band[y]).any() else np.nan for y in rows])
        history = self.floor_offsets
        if np.all(np.isfinite(medians)) and np.all(medians > 0.2):
            products = medians * (rows - cy)
            if np.std(products) / np.mean(products) < 0.03:
                offset = float(agent_height - np.mean(products) / fy)
                if abs(offset) <= self._FLOOR_OFFSET_LIMIT_M:
                    history.append(offset)
                    del history[:-self._FLOOR_OFFSET_WINDOW]
        return float(np.median(history)) if history else 0.0

    def _accumulate_depth_obstacles(self, observation: Observation) -> None:
        """Project a sparse depth obstacle mask into the estimated map using 3D physical height."""
        if observation.pose is None or observation.depth is None:
            return
        try:
            depth = depth_to_meters(observation.depth, self.config)
            height, width = depth.shape[:2]
            hfov = float(self.config.TASK_CONFIG.SIMULATOR.RGB_SENSOR.HFOV)
            fx = width / (2.0 * math.tan(math.radians(hfov) / 2.0))
            fy = fx
            cx = width / 2.0
            cy = height / 2.0
            agent_cfg = getattr(getattr(getattr(self.config, "TASK_CONFIG", None), "SIMULATOR", None), "AGENT_0", None)
            agent_height = float(getattr(agent_cfg, "HEIGHT", 0.88)) if agent_cfg is not None else 0.88
            if not (0.5 <= agent_height <= 2.2):
                agent_height = 0.88
            y0, y1 = int(height * 0.15), int(height * 0.88)
            stride = 8
            sampled = depth[y0:y1:stride, ::stride]
            valid = self.np.isfinite(sampled) & (sampled > 0.25) & (sampled < 3.8)
            if not valid.any():
                return
            rows, cols = self.np.nonzero(valid)
            distances = sampled[rows, cols].astype(float)
            pixel_y = y0 + rows.astype(float) * float(stride)
            pixel_x = cols.astype(float) * float(stride)
            floor_offset = self._floor_offset(depth, fy, cy, agent_height)
            h_ground = agent_height - (pixel_y - cy) * distances / fy - floor_offset
            is_obstacle = (h_ground >= 0.15) & (h_ground <= 1.10) & (distances <= 3.5)
            is_ground = (h_ground < 0.15) & (distances <= 3.8)
            local_x = (pixel_x - cx) * distances / fx
            local_z = distances
            yaw = observation.pose.yaw
            world_x = observation.pose.x + local_z * math.cos(yaw) + local_x * math.sin(yaw)
            world_z = observation.pose.z + local_z * math.sin(yaw) - local_x * math.cos(yaw)
            self._map_pose(observation.pose)
            map_x = self.map_size * self.resolution / 200.0 + (world_x - self.origin.x)
            map_z = self.map_size * self.resolution / 200.0 + (world_z - self.origin.z)
            map_cols = self.np.rint(map_x * 100.0 / self.resolution).astype(int)
            map_rows = self.np.rint(map_z * 100.0 / self.resolution).astype(int)
            agent_row, agent_col = (int(round(value)) for value in self._map_cell(observation.pose).tolist())
            obs_indices = self.np.nonzero(is_obstacle)[0]
            for idx in obs_indices.tolist():
                row, col = map_rows[idx], map_cols[idx]
                length = max(abs(row - agent_row), abs(col - agent_col))
                if length > 1:
                    ray_rows = self.np.rint(self.np.linspace(agent_row, row, length, endpoint=False)).astype(int)
                    ray_cols = self.np.rint(self.np.linspace(agent_col, col, length, endpoint=False)).astype(int)
                    inside = (ray_rows >= 0) & (ray_rows < self.map_size) & (ray_cols >= 0) & (ray_cols < self.map_size)
                    self.observed_free[ray_rows[inside], ray_cols[inside]] = True
                if 1 <= row < self.map_size - 1 and 1 <= col < self.map_size - 1:
                    self.depth_obstacles[row - 1:row + 2, col - 1:col + 2] = True
            ground_indices = self.np.nonzero(is_ground)[0]
            for idx in ground_indices.tolist():
                row, col = map_rows[idx], map_cols[idx]
                length = max(abs(row - agent_row), abs(col - agent_col))
                if length > 1:
                    ray_rows = self.np.rint(self.np.linspace(agent_row, row, length, endpoint=True)).astype(int)
                    ray_cols = self.np.rint(self.np.linspace(agent_col, col, length, endpoint=True)).astype(int)
                    inside = (ray_rows >= 0) & (ray_rows < self.map_size) & (ray_cols >= 0) & (ray_cols < self.map_size)
                    self.observed_free[ray_rows[inside], ray_cols[inside]] = True
            row, col = agent_row, agent_col
            if 1 <= row < self.map_size - 1 and 1 <= col < self.map_size - 1:
                self.observed_free[row - 2:row + 3, col - 2:col + 3] = True
                self.depth_obstacles[row - 1:row + 2, col - 1:col + 2] = False
                self.collision_map[row - 1:row + 2, col - 1:col + 2] = False
        except (AttributeError, TypeError, ValueError, IndexError, ZeroDivisionError):
            return

    def _traversible_for(self, environment: HabitatEnvironment) -> Any:
        """Free everywhere except depth obstacles and collisions (dilated by one cell); the agent's cell stays free."""
        traversible = self.np.ones_like(self.observed_free)
        obstacles = self.depth_obstacles | self.collision_map
        if obstacles.any():
            try:
                from scipy.ndimage import binary_dilation
                dilated_obstacles = binary_dilation(obstacles, iterations=1)
            except Exception:
                dilated_obstacles = obstacles
        else:
            dilated_obstacles = obstacles
        traversible[dilated_obstacles] = False
        obs = environment.observe()
        if obs.pose is not None:
            ar, ac = (int(round(v)) for v in self._map_cell(obs.pose).tolist())
            if 0 <= ar < self.map_size and 0 <= ac < self.map_size:
                traversible[ar, ac] = True
        return traversible

    def _map_cell(self, pose: Pose2D) -> Any:
        map_pose = self._map_pose(pose)
        return self.np.array([
            map_pose[1] * 100.0 / self.resolution,
            map_pose[0] * 100.0 / self.resolution,
        ])

    def _mark_collision(self, pose: Optional[Pose2D]) -> None:
        """Block the cell the agent failed to enter so FMM re-routes."""
        if pose is None:
            return
        blocked = Pose2D(pose.x + 0.25 * math.cos(pose.yaw), pose.z + 0.25 * math.sin(pose.yaw), pose.yaw)
        row, col = (int(round(value)) for value in self._map_cell(blocked).tolist())
        if 2 <= row < self.map_size - 2 and 2 <= col < self.map_size - 2:
            self.collision_map[row - 2:row + 3, col - 2:col + 3] = True
        elif 1 <= row < self.map_size - 1 and 1 <= col < self.map_size - 1:
            self.collision_map[row - 1:row + 2, col - 1:col + 2] = True

    def _snap_to_traversible(self, cell: Any, traversible: Any, radius: int = 20) -> Optional[Any]:
        row, col = (int(round(float(value))) for value in cell)
        r0, r1 = max(0, row - radius), min(self.map_size, row + radius + 1)
        c0, c1 = max(0, col - radius), min(self.map_size, col + radius + 1)
        points = self.np.argwhere(traversible[r0:r1, c0:c1])
        if not len(points):
            return None
        points = points + self.np.array([r0, c0])
        index = int(self.np.argmin(self.np.sum((points - self.np.array([row, col])) ** 2, axis=1)))
        return points[index].astype(int)

    def _limit_target(self, pose: Pose2D, target: Any) -> Any:
        dx, dz = float(target[0]) - pose.x, float(target[1]) - pose.z
        distance = math.hypot(dx, dz)
        if self.max_local_goal_m is None or distance <= self.max_local_goal_m:
            return float(target[0]), float(target[1]), False
        scale = self.max_local_goal_m / distance
        return pose.x + dx * scale, pose.z + dz * scale, True

    def execute(self, action: ActionCall, environment: HabitatEnvironment, max_steps: int, segment_id: str) -> ExecutionSegment:
        observation = environment.observe()
        if observation.pose is not None:
            self._ensure_local_frame(observation.pose)
        self._accumulate_depth_obstacles(observation)
        target = action.arguments.get("_target_world")
        if not isinstance(target, (list, tuple)) or len(target) != 2:
            return ExecutionSegment(segment_id, action, [], "unexpected_event", False, {"controller": "fmm", "reason": "invalid target"})
        if observation.pose is None:
            return ExecutionSegment(segment_id, action, [], "unexpected_event", False, {"reason": "missing pose"})
        requested_target_world = (float(target[0]), float(target[1]))
        local_x, local_z, target_clipped = self._limit_target(observation.pose, requested_target_world)
        target_world = (local_x, local_z)
        requested_initial_distance = math.hypot(target_world[0] - observation.pose.x, target_world[1] - observation.pose.z)
        if requested_initial_distance <= 3.0 * self.resolution / 100.0:
            return ExecutionSegment(segment_id, action, [], "target_too_close", False, {
                "controller": "fmm", "requested_target_world": list(requested_target_world),
                "local_target_world": list(target_world), "local_goal_clipped": bool(target_clipped),
                "target_distance_before": requested_initial_distance,
                "target_distance_after": requested_initial_distance,
                "collision_count": 0, "displacement": 0.0,
            })
        current_map_pose = self._map_pose(observation.pose)
        requested_target_cell = self._map_cell(Pose2D(target_world[0], target_world[1], observation.pose.yaw))
        if self._outside_frame(requested_target_cell):
            self._recenter(observation.pose)
            current_map_pose = self._map_pose(observation.pose)
            requested_target_cell = self._map_cell(Pose2D(target_world[0], target_world[1], observation.pose.yaw))
        traversible = self._traversible_for(environment)
        waypoint = self._snap_to_traversible(requested_target_cell, traversible)
        if waypoint is None:
            return ExecutionSegment(segment_id, action, [], "unexpected_event", False, {
                "controller": "fmm", "reason": "no observed traversible cell near target",
            })
        snap_distance = float(self.np.linalg.norm(waypoint - requested_target_cell))
        if snap_distance * self.resolution / 100.0 > 0.5:
            return ExecutionSegment(segment_id, action, [], "unexpected_event", False, {
                "controller": "fmm", "reason": "target too far from observed traversible space",
                "target_snap_distance_cells": snap_distance,
            })
        start_cell = self._map_cell(observation.pose)
        plan_metadata = {
            "requested_target_world": list(requested_target_world),
            "local_target_world": [float(target_world[0]), float(target_world[1])],
            "local_goal_clipped": bool(target_clipped),
            "requested_target_cell": [float(value) for value in requested_target_cell],
            "target_cell": [int(value) for value in waypoint],
            "target_snap_distance_cells": snap_distance,
            "planned_path": {"planner": "FMM", "start_cell": [float(value) for value in start_cell], "target_cell": [int(value) for value in waypoint]},
            "executed_map_path": [],
            "frame_reset_count": self.frame_reset_count,
        }
        initial_distance = float(self.np.linalg.norm(waypoint - self._map_cell(observation.pose))) * self.resolution / 100.0
        if initial_distance <= 3.0 * self.resolution / 100.0:
            return ExecutionSegment(segment_id, action, [], "target_too_close", False, {
                "controller": "fmm",
                "target_distance_before": initial_distance,
                "target_distance_after": initial_distance,
                "collision_count": 0,
                "displacement": 0.0,
                **plan_metadata,
            })
        steps: List[ExecutionStep] = []
        collisions = 0
        consecutive_collisions = 0
        start = observation.pose
        for index in range(max_steps):
            before = environment.observe()
            if before.pose is None:
                break
            self._accumulate_depth_obstacles(before)
            current_map_pose = self._map_pose(before.pose)
            current_cell = self._map_cell(before.pose)
            plan_metadata["executed_map_path"].append([round(float(value), 2) for value in current_cell])
            distance = float(self.np.linalg.norm(waypoint - self._map_cell(before.pose)))
            if distance <= 3.0:
                return ExecutionSegment(segment_id, action, steps, "target_reached", True, {
                    "controller": "fmm",
                    "target_distance_before": initial_distance,
                    "target_distance_after": distance * self.resolution / 100.0,
                    "collision_count": collisions,
                    "displacement": _displacement(start, before.pose),
                    **plan_metadata,
                })
            try:
                traversible = self._traversible_for(environment)
                numeric = int(self.planner.next_action(
                    current_map_pose, waypoint, traversible.copy(), self.collision_map.copy(),
                ))
                if "initial_fmm_distance" not in plan_metadata:
                    row, col = (int(round(float(value))) for value in current_cell)
                    if 0 <= row < self.map_size and 0 <= col < self.map_size:
                        plan_metadata["initial_fmm_distance"] = float(self.planner.distance_field[row, col])
            except Exception as exc:
                return ExecutionSegment(segment_id, action, steps, "unexpected_event", False, {"controller": "fmm", "error": repr(exc)})
            primitive_name = {0: "STOP", 1: "STEP_FORWARD", 2: "TURN_LEFT", 3: "TURN_RIGHT"}.get(numeric, "STOP")
            if primitive_name == "STOP":
                return ExecutionSegment(segment_id, action, steps, "target_reached", True, {
                    "controller": "fmm",
                    "collision_count": collisions,
                    "target_distance_before": initial_distance,
                    "target_distance_after": distance * self.resolution / 100.0,
                    "displacement": _displacement(start, before.pose),
                    **plan_metadata,
                })
            primitive = ActionCall(primitive_name, {})
            after = environment.step(primitive)
            displacement = _displacement(before.pose, after.pose)
            collided = primitive_name == "STEP_FORWARD" and (displacement is None or displacement < 0.01)
            if collided:
                self._mark_collision(before.pose)
                consecutive_collisions += 1
            else:
                if displacement is not None and displacement >= 0.05:
                    consecutive_collisions = 0
            collisions += int(collided)
            steps.append(ExecutionStep(index, primitive, before, after, collided=collided))
            chunk_limit = float(action.arguments.get("_max_translation_m", 0.0) or 0.0)
            chunk_displacement = _displacement(start, after.pose) or 0.0
            if chunk_limit > 0.0 and chunk_displacement >= chunk_limit:
                after_cell = self._map_cell(after.pose) if after.pose is not None else current_cell
                remaining = float(self.np.linalg.norm(waypoint - after_cell)) * self.resolution / 100.0
                return ExecutionSegment(segment_id, action, steps, "yielded", False, {
                    "controller": "fmm",
                    "collision_count": collisions,
                    "target_distance_before": initial_distance,
                    "target_distance_after": remaining,
                    "displacement": chunk_displacement,
                    **plan_metadata,
                })
            if consecutive_collisions >= 3 or collisions >= 6:
                after_cell = self._map_cell(after.pose) if after.pose is not None else self._map_cell(before.pose)
                remaining = float(self.np.linalg.norm(waypoint - after_cell)) * self.resolution / 100.0
                return ExecutionSegment(segment_id, action, steps, "stuck", False, {
                    "controller": "fmm",
                    "collision_count": collisions,
                    "target_distance_before": initial_distance,
                    "target_distance_after": remaining,
                    "displacement": _displacement(start, after.pose),
                    **plan_metadata,
                })
            if environment.is_done():
                return ExecutionSegment(segment_id, action, steps, "environment_step_limit", False, {
                    "controller": "fmm", "collision_count": collisions, "target_distance_before": initial_distance,
                    "target_distance_after": distance * self.resolution / 100.0,
                    "displacement": _displacement(start, after.pose), **plan_metadata,
                })
        final = environment.observe()
        remaining = None if final.pose is None else float(self.np.linalg.norm(waypoint - self._map_cell(final.pose))) * self.resolution / 100.0
        termination = "yielded" if len(steps) >= max_steps else "timeout"
        return ExecutionSegment(segment_id, action, steps, termination, False, {
            "controller": "fmm", "collision_count": collisions, "target_distance_before": initial_distance,
            "target_distance_after": remaining, "displacement": _displacement(start, final.pose), **plan_metadata,
        })
