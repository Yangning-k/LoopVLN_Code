"""Habitat replay for the pipeline viewer: per-step RGB, a top-down map and world geometry.

Runs as a separate process (``python -m loopvln.viewer_replay RUN --cache DIR --episode ID ...``) so the
simulator, its GPU context and the working-directory change stay out of the HTTP server. The run directory is only
read; everything is written below the cache directory:

    <cache>/<episode>/<attempt>/frames/NNNN.jpg   observation after environment step NNNN (0000 = the start)
    <cache>/<episode>/<attempt>/map.png           navigable area of the visited floors, cropped to the episode
    <cache>/<episode>/<attempt>/geometry.json     path, reference path, goal and headings in map pixels
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
_ACTION_IDS = {"STEP_FORWARD": 1, "TURN_LEFT": 2, "TURN_RIGHT": 3, "SCAN_PANORAMA": 2}
METERS_PER_PIXEL = 0.05
MARGIN_M = 2.0
GEOMETRY_VERSION = 3


def default_cache_dir(run_root: Path) -> Path:
    """``data/loopvln/_viewer_cache/<run>`` next to the studies; the run itself stays untouched."""
    configured = os.environ.get("LOOPVLN_VIEWER_CACHE", "").strip()
    if configured:
        return Path(configured).expanduser() / run_root.name
    for parent in run_root.parents:
        if parent.name == "loopvln" and parent.parent.name == "data":
            return parent / "_viewer_cache" / run_root.name
    return run_root.parent / "_viewer_cache" / run_root.name


def attempt_cache(cache_dir: Path, episode_id: str, attempt_id: str) -> Path:
    return cache_dir / str(episode_id) / str(attempt_id)


def source_stamp(attempt: Path) -> str:
    """Identifies the trajectory a cache entry was rendered from (a resumed attempt invalidates it)."""
    path = attempt / "trajectory.csv"
    try:
        stat = path.stat()
        return "%d:%d:%d" % (stat.st_size, int(stat.st_mtime), GEOMETRY_VERSION)
    except OSError:
        return ""


def cached_geometry(cache_dir: Path, attempt: Path, episode_id: str) -> Optional[Dict[str, Any]]:
    out = attempt_cache(cache_dir, episode_id, attempt.name)
    try:
        geometry = json.loads((out / "geometry.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if geometry.get("source_stamp") != source_stamp(attempt):
        return None
    return geometry


def _read_rows(attempt: Path) -> List[Dict[str, str]]:
    with (attempt / "trajectory.csv").open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _heading(rotation: Any) -> Tuple[float, float]:
    """World xz direction the agent faces (Habitat's camera looks along -z)."""
    import numpy as np
    import quaternion  # noqa: F401  (registers np.quaternion)

    q = rotation if hasattr(rotation, "w") else np.quaternion(rotation[3], rotation[0], rotation[1], rotation[2])
    vec = (q * np.quaternion(0.0, 0.0, 0.0, -1.0) * q.conjugate()).vec
    norm = math.hypot(float(vec[0]), float(vec[2])) or 1.0
    return float(vec[0]) / norm, float(vec[2]) / norm


def _rotate_left(direction: Tuple[float, float], angle: float) -> Tuple[float, float]:
    """Turn an xz heading left (counter-clockwise seen from above) by ``angle`` radians."""
    dx, dz = direction
    return (dx * math.cos(angle) + dz * math.sin(angle), -dx * math.sin(angle) + dz * math.cos(angle))


def _floor_heights(heights: Sequence[float], gap: float = 1.0) -> List[float]:
    levels: List[float] = []
    for value in sorted(heights):
        if not levels or value - levels[-1] > gap:
            levels.append(value)
    return levels


def _build_env(run_root: Path, episode_id: str) -> Any:
    import habitat
    from loopvln.simulation.config.default import get_config
    from loopvln.simulation.common.environments import LoopVLNEnv

    resolved = json.loads((run_root / "config" / "resolved.json").read_text(encoding="utf-8"))
    environment = resolved.get("environment", {}) or {}
    config = get_config(str(environment.get("base_config") or "loopvln/simulation/config/r2r.yaml"))
    config.defrost()
    split = str(environment.get("split") or "val_unseen")
    config.TASK_CONFIG.DATASET.SPLIT = split
    data_path = environment.get("data_path")
    if data_path:

        config.TASK_CONFIG.DATASET.DATA_PATH = str(data_path)
        gt_path = str(data_path)[: -len(".json.gz")] + "_gt.json.gz" if str(data_path).endswith(".json.gz") else None
        for measure in ("NDTW", "SDTW"):
            node = getattr(config.TASK_CONFIG.TASK, measure, None)
            if gt_path and node is not None and hasattr(node, "GT_PATH"):
                node.GT_PATH = gt_path
    from loopvln.runner import apply_physics
    apply_physics(config, environment.get("allow_sliding"), environment.get("agent_radius"))
    config.TASK_CONFIG.DATASET.EPISODES_ALLOWED = [str(episode_id)]
    config.freeze()
    dataset = habitat.make_dataset(config.TASK_CONFIG.DATASET.TYPE, config=config.TASK_CONFIG.DATASET)
    return LoopVLNEnv(config, dataset)


def replay_attempt(run_root: Path, attempt: Path, episode_id: str, cache_dir: Path) -> Dict[str, Any]:
    import numpy as np
    import cv2

    rows = _read_rows(attempt)
    out = attempt_cache(cache_dir, episode_id, attempt.name)
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    env = _build_env(run_root, episode_id)
    try:
        env.reset()
        sim = env._env.sim
        episode = env._env.current_episode

        def grab(index: int) -> None:
            rgb = np.asarray(sim.get_sensor_observations()["rgb"])[..., :3].astype(np.uint8)
            ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                (frames_dir / ("%04d.jpg" % index)).write_bytes(encoded.tobytes())

        state = sim.get_agent_state()
        positions = [[float(v) for v in state.position]]
        headings = [_heading(state.rotation)]
        grab(0)
        for index, row in enumerate(rows, start=1):
            action = _ACTION_IDS.get(str(row.get("action") or ""))

            if action is not None:
                sim.step(action)
            state = sim.get_agent_state()
            positions.append([float(v) for v in state.position])
            headings.append(_heading(state.rotation))
            grab(index)

        goal = [float(v) for v in episode.goals[0].position] if getattr(episode, "goals", None) else None
        reference = [[float(v) for v in p] for p in (getattr(episode, "reference_path", None) or [])]
        geodesic: List[Optional[float]] = []
        for position in positions:
            try:
                value = float(sim.geodesic_distance(position, [goal])) if goal else None
            except Exception:
                value = None
            geodesic.append(round(value, 3) if value is not None and math.isfinite(value) else None)


        pathfinder = sim.pathfinder
        lower, upper = pathfinder.get_bounds()
        heights = [p[1] for p in positions] + [p[1] for p in reference] + ([goal[1]] if goal else [])
        navigable = None
        for level in _floor_heights(heights):
            view = np.asarray(pathfinder.get_topdown_view(METERS_PER_PIXEL, float(level)), dtype=bool)
            navigable = view if navigable is None else (navigable | view if navigable.shape == view.shape else navigable)
        points = positions + reference + ([goal] if goal else [])
        xs = [p[0] for p in points]
        zs = [p[2] for p in points]
        x0 = max(float(lower[0]), min(xs) - MARGIN_M - 3.0)
        z0 = max(float(lower[2]), min(zs) - MARGIN_M - 3.0)
        x1 = min(float(upper[0]), max(xs) + MARGIN_M + 3.0)
        z1 = min(float(upper[2]), max(zs) + MARGIN_M + 3.0)
        c0 = max(0, int((x0 - float(lower[0])) / METERS_PER_PIXEL))
        r0 = max(0, int((z0 - float(lower[2])) / METERS_PER_PIXEL))
        c1 = int(math.ceil((x1 - float(lower[0])) / METERS_PER_PIXEL))
        r1 = int(math.ceil((z1 - float(lower[2])) / METERS_PER_PIXEL))
        crop = navigable[r0:r1, c0:c1] if navigable is not None else np.zeros((10, 10), dtype=bool)
        image = np.full(crop.shape + (4,), (0, 0, 0, 0), dtype=np.uint8)
        image[crop] = (255, 255, 255, 255)

        edges = crop & ~cv2.erode(crop.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        image[edges] = (120, 120, 120, 255)
        cv2.imwrite(str(out / "map.png"), cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA))

        origin_x = float(lower[0]) + c0 * METERS_PER_PIXEL
        origin_z = float(lower[2]) + r0 * METERS_PER_PIXEL

        def px(point: Sequence[float]) -> List[float]:
            return [round((float(point[0]) - origin_x) / METERS_PER_PIXEL, 2), round((float(point[2]) - origin_z) / METERS_PER_PIXEL, 2)]


        drift = 0.0
        start = positions[0]
        forward = headings[0]
        left = _rotate_left(forward, math.pi / 2)
        for index, row in enumerate(rows, start=1):
            try:
                pose = json.loads(row.get("pose_after") or "{}")
                wx = start[0] + forward[0] * float(pose["x"]) + left[0] * float(pose["z"])
                wz = start[2] + forward[1] * float(pose["x"]) + left[1] * float(pose["z"])
                drift = max(drift, math.hypot(wx - positions[index][0], wz - positions[index][2]))
            except (KeyError, TypeError, ValueError):
                continue

        geometry = {
            "version": GEOMETRY_VERSION,
            "source_stamp": source_stamp(attempt),
            "episode_id": str(episode_id),
            "attempt_id": attempt.name,
            "frames": len(rows) + 1,
            "meters_per_pixel": METERS_PER_PIXEL,
            "map_size": [int(crop.shape[1]), int(crop.shape[0])],
            "floors": len(_floor_heights(heights)),
            "path": [px(p) for p in positions],
            "height": [round(p[1], 3) for p in positions],
            "heading": [[round(h[0], 4), round(h[1], 4)] for h in headings],
            "start_heading": [round(forward[0], 4), round(forward[1], 4)],
            "reference_path": [px(p) for p in reference],
            "goal": px(goal) if goal else None,
            "geodesic_to_goal": geodesic,
            "success_radius_px": 3.0 / METERS_PER_PIXEL,
            "replay_drift_m": round(drift, 3),
        }
        (out / "geometry.json").write_text(json.dumps(geometry), encoding="utf-8")
        return geometry
    finally:
        env.close()


def _prepare_process() -> None:
    os.chdir(str(REPO_ROOT))
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))


WORKER_PREFIX = "@@loopvln-replay"


def _replay_one(run_root: Path, cache_dir: Path, episode_id: str, force: bool = False) -> Tuple[bool, str]:
    attempts = sorted(p for p in (run_root / "episodes" / episode_id).glob("attempt-*") if p.is_dir())
    if not attempts or not (attempts[-1] / "trajectory.csv").is_file():
        return False, "no trajectory.csv"
    attempt = attempts[-1]
    if not force and cached_geometry(cache_dir, attempt, episode_id) is not None:
        return True, "cached"
    started = time.time()
    try:
        geometry = replay_attempt(run_root, attempt, episode_id, cache_dir)
    except Exception as exc:
        return False, repr(exc)
    return True, "%d frames, drift %.2f m, %.1fs" % (geometry["frames"], geometry["replay_drift_m"], time.time() - started)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Replay LoopVLN episodes in Habitat for the pipeline viewer")
    parser.add_argument("run_dir")
    parser.add_argument("--cache", default=None, help="cache directory (default: data/loopvln/_viewer_cache/<run>)")
    parser.add_argument("--episode", action="append", default=[], help="episode id; repeat; omit for all")
    parser.add_argument("--force", action="store_true", help="re-render episodes that are already cached")
    parser.add_argument("--worker", action="store_true", help="read episode ids from stdin (used by the viewer)")
    args = parser.parse_args(argv)
    run_root = Path(args.run_dir).expanduser().resolve()
    cache_dir = Path(args.cache).expanduser().resolve() if args.cache else default_cache_dir(run_root)
    _prepare_process()
    if args.worker:
        print("%s ready" % WORKER_PREFIX, flush=True)
        for line in sys.stdin:
            episode_id = line.strip()
            if not episode_id:
                continue
            ok, message = _replay_one(run_root, cache_dir, episode_id, args.force)
            print("%s %s %s %s" % (WORKER_PREFIX, "done" if ok else "failed", episode_id, message.replace("\n", " ")), flush=True)
        return 0
    episodes = args.episode or sorted(p.name for p in (run_root / "episodes").iterdir() if p.is_dir())
    failures = 0
    for episode_id in episodes:
        ok, message = _replay_one(run_root, cache_dir, episode_id, args.force)
        failures += not ok
        print("%s %s: %s" % ("replayed" if ok else "replay failed for", episode_id, message), file=sys.stdout if ok else sys.stderr, flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
