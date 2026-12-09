"""RGB-D and pose geometry shared by the simulation environment and the harness.

``config`` is the Habitat configuration.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from loopvln.harness.types import Pose2D


def integrate_relative_pose(pose: Pose2D, delta: Any) -> Pose2D:
    """Integrate an agent-frame odometry delta (dx, dz, dyaw in radians)."""
    dx, dz, dyaw = (float(delta[0]), float(delta[1]), float(delta[2]))
    return Pose2D(
        pose.x + dx * math.cos(pose.yaw) - dz * math.sin(pose.yaw),
        pose.z + dx * math.sin(pose.yaw) + dz * math.cos(pose.yaw),
        (pose.yaw + dyaw + math.pi) % (2.0 * math.pi) - math.pi,
    )


def map_frame_pose(pose: Pose2D, origin: Optional[Pose2D] = None) -> List[float]:
    """(x, z, heading in degrees) of an episode-frame pose relative to ``origin``, as the map projection expects."""
    base = origin or Pose2D()
    return [pose.x - base.x, pose.z - base.z, math.degrees(pose.yaw - base.yaw)]


def pixel_bearing_rad(x: Optional[float], width: int, hfov_deg: float = 79.0) -> float:
    """Bearing of an image column relative to the optical axis (left positive)."""
    if not isinstance(x, (int, float)) or isinstance(x, bool) or width <= 0:
        return 0.0
    return math.atan((0.5 - float(x) / float(width)) * 2.0 * math.tan(math.radians(hfov_deg) / 2.0))


def depth_to_meters(depth: Any, config: Any) -> Any:
    """Metric depth image with invalid pixels marked as NaN.

    Habitat normalises the depth sensor to [0, 1] between ``MIN_DEPTH`` and ``MAX_DEPTH``; every geometric consumer
    needs metres.
    """
    import numpy as np

    array = np.asarray(depth, dtype=np.float32)
    if array.ndim == 3:
        array = array[..., 0]
    sensor = config.TASK_CONFIG.SIMULATOR.DEPTH_SENSOR
    minimum = float(getattr(sensor, "MIN_DEPTH", 0.0))
    maximum = float(getattr(sensor, "MAX_DEPTH", 10.0))
    if not bool(getattr(sensor, "NORMALIZE_DEPTH", True)):
        metric = array.copy()
        invalid = ~np.isfinite(metric) | (metric <= 0.0)
    else:
        invalid = ~np.isfinite(array) | (array <= 0.0) | (array >= 0.99)
        metric = minimum + array * (maximum - minimum)
    metric[invalid] = np.nan
    return metric


def forward_range_m(depth: Any, config: Any) -> Optional[float]:
    """Median metric depth of the lower-center window, or None if unusable."""
    if depth is None or config is None:
        return None
    try:
        import numpy as np

        metric = depth_to_meters(depth, config)
        height, width = metric.shape[:2]
        if height < 4 or width < 4:
            return None
        window = metric[int(height * 0.35):int(height * 0.85), int(width * 0.30):int(width * 0.70)]
        valid = window[np.isfinite(window)]
        if valid.size == 0:
            return None
        return float(np.median(valid))
    except Exception:
        return None


def floor_clearances(depth: Any, config: Any) -> Optional[Dict[str, float]]:
    """Median floor-band depth in the left, centre and right image columns."""
    if depth is None or config is None:
        return None
    try:
        import numpy as np

        metric = depth_to_meters(depth, config)
        height, width = metric.shape[:2]
        if height < 8 or width < 8:
            return None
        band = metric[int(height * 0.62):int(height * 0.90)]
        result: Dict[str, float] = {}
        for name, x0, x1 in (("left", 0.08, 0.35), ("center", 0.38, 0.62), ("right", 0.65, 0.92)):
            window = band[:, int(width * x0):int(width * x1)]
            valid = window[np.isfinite(window)]
            result[name] = float(np.median(valid)) if valid.size else 0.0
        return result
    except Exception:
        return None


def pixel_to_world_xz(
    pixel: Tuple[int, int],
    depth: Any,
    pose: Sequence[float],
    intrinsics: Any,
    windows: Sequence[int] = (3, 5, 7, 9),
) -> Optional[Any]:
    """World (x, z) of the surface seen at pixel (u, v), or None without depth.

    depth is (H, W) in metres; pose is the camera's (x, z, heading in degrees) on the floor plane, heading measured
    from +x toward +z. The pixel's depth is the median of the valid readings (finite, 0-1000 m) in the smallest square
    window around it that has any.
    """
    import numpy as np

    u, v = pixel
    height, width = depth.shape
    distance = None
    for size in windows:
        half = size // 2
        patch = depth[max(0, v - half):min(height, v + half + 1), max(0, u - half):min(width, u + half + 1)]
        valid = patch[(patch > 0) & np.isfinite(patch) & (patch < 1000.0)]
        if len(valid):
            distance = np.median(valid)
            break
    if distance is None:
        return None
    ray = np.linalg.inv(intrinsics) @ np.array([u, v, 1])
    right, forward = distance * ray[0], distance * ray[2]
    x, z, heading = pose
    theta = np.deg2rad(heading)
    return np.array([
        x + forward * np.cos(theta) + right * np.sin(theta),
        z + forward * np.sin(theta) - right * np.cos(theta),
    ])


def pixel_measurement(observation: Any, config: Any, x: Any, y: Any, strict: bool = False) -> Optional[Dict[str, Any]]:
    """Floor point seen at pixel (x, y) of an RGB-D observation: the median depth of a 9x9 window projected through
    the pinhole camera into the episode frame.  ``strict`` rejects out-of-image pixels instead of clamping them."""
    if observation.depth is None or observation.pose is None:
        return None
    try:
        import numpy as np

        depth = depth_to_meters(observation.depth, config)
        height, width = depth.shape[:2]
        raw_x, raw_y = int(x), int(y)
        if strict and not (0 <= raw_x < width and 0 <= raw_y < height):
            return None
        x = max(0, min(raw_x, width - 1))
        y = max(0, min(raw_y, height - 1))
        window = depth[max(0, y - 4):min(height, y + 5), max(0, x - 4):min(width, x + 5)]
        max_depth = float(getattr(config.TASK_CONFIG.SIMULATOR.DEPTH_SENSOR, "MAX_DEPTH", 10.0))
        valid_mask = np.isfinite(window) & (window > 0.0) & (window < max_depth - 1e-3)
        if not np.any(valid_mask):
            return None
        valid = window[valid_mask]
        median_depth = float(np.median(valid))
        depth_mad = float(np.median(np.abs(valid - median_depth)))
        projection_depth = depth.copy()
        projection_depth[y, x] = median_depth
        hfov = float(config.TASK_CONFIG.SIMULATOR.RGB_SENSOR.HFOV)
        fx = width / (2.0 * math.tan(math.radians(hfov) / 2.0))
        fy = fx
        intrinsics = np.array([[fx, 0, width / 2.0], [0, fy, height / 2.0], [0, 0, 1]])
        pose = np.array(map_frame_pose(observation.pose))
        target = pixel_to_world_xz((x, y), projection_depth, pose, intrinsics)
        if target is None or len(target) < 2:
            return None
        target_x, target_z = float(target[0]), float(target[1])
        reach = max_depth + 1.0
        if math.hypot(target_x - observation.pose.x, target_z - observation.pose.z) > reach:
            return None
        return {
            "target_world": [target_x, target_z],
            "valid_depth_fraction": float(valid.size) / float(window.size),
            "depth_mad_m": depth_mad,
        }
    except Exception:
        return None
