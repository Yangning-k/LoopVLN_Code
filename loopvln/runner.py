"""Builds the harness for Habitat episodes and runs or resumes an evaluation, one attempt directory per episode."""

from __future__ import annotations

import gzip
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from loopvln.artifacts import EventLogger, RunArtifacts, sha256_file
from loopvln.config import ExperimentConfig, config_dict, config_hash
from loopvln.evaluation import episode_metrics
from loopvln.harness import LoopVLNHarness
from loopvln.harness.types import Event
from loopvln.system2.client import PROMPT_PATH, build_system2

_CONTROL_METRIC_KEYS = (
    "s1_calls", "s2_retry_calls", "forced_recoveries", "backtrack_count", "opening_returns", "climb_count",
    "survey_cache_hits",
)


def build_system1(config: Any) -> Any:
    """The S1 client; a ``{port}`` (8000 + GPU) or ``{gpu}`` field in the URL selects the worker's own service."""
    from loopvln.system1 import System1

    base_url = os.environ.get(config.base_url_env or "") or config.base_url
    api_key = os.environ.get(config.api_key_env or "") or "EMPTY"
    worker_gpu = os.environ.get("LOOPVLN_WORKER_GPU")
    if base_url and worker_gpu is not None and str(worker_gpu).isdigit():
        if "{port}" in base_url:
            base_url = base_url.format(port=8000 + int(worker_gpu))
        elif "{gpu" in base_url:
            base_url = base_url.format(gpu=int(worker_gpu))
    return System1(model=config.model, base_url=base_url, api_key=api_key)


def apply_data_path(habitat_config: Any, data_path: str) -> None:
    """Point the task at another episode file and at the ground-truth paths next to it ({split}_gt.json.gz)."""
    habitat_config.TASK_CONFIG.DATASET.DATA_PATH = data_path
    gt_path = data_path[: -len(".json.gz")] + "_gt.json.gz" if data_path.endswith(".json.gz") else None
    for measure in ("NDTW", "SDTW"):
        node = getattr(habitat_config.TASK_CONFIG.TASK, measure, None)
        if gt_path and node is not None and hasattr(node, "GT_PATH"):
            node.GT_PATH = gt_path


def apply_physics(habitat_config: Any, allow_sliding: Optional[bool], agent_radius: Optional[float]) -> None:
    """Sliding along obstacles and the chassis radius; None keeps the task config's."""
    if allow_sliding is not None:
        habitat_config.TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.ALLOW_SLIDING = bool(allow_sliding)
    if agent_radius is not None:
        habitat_config.TASK_CONFIG.SIMULATOR.AGENT_0.RADIUS = float(agent_radius)


def habitat_task_config(config: ExperimentConfig, episode_id: Optional[str] = None) -> Any:
    """The Habitat configuration of one evaluation episode."""
    from loopvln.simulation.config.default import get_config

    habitat_config = get_config(config.environment.base_config)
    habitat_config.defrost()
    habitat_config.SEED = int(config.runtime.seed)
    habitat_config.TASK_CONFIG.SEED = int(config.runtime.seed)
    habitat_config.TASK_CONFIG.DATASET.SPLIT = config.environment.split
    if config.environment.data_path:
        apply_data_path(habitat_config, config.environment.data_path)
    habitat_config.TASK_CONFIG.ENVIRONMENT.MAX_EPISODE_STEPS = int(config.environment.max_episode_steps)
    apply_physics(habitat_config, config.environment.allow_sliding, config.environment.agent_radius)
    if episode_id is not None:
        habitat_config.TASK_CONFIG.DATASET.EPISODES_ALLOWED = [str(episode_id)]
    habitat_config.freeze()
    return habitat_config


def build_simulation_harness(config: ExperimentConfig, event_logger: Optional[EventLogger] = None,
                             episode_id: Optional[str] = None) -> Tuple[LoopVLNHarness, Any]:
    """The harness with the Habitat environment and executor for one episode."""
    try:
        from loopvln.simulation.habitat_env import HabitatEnvironment, HabitatExecutor
    except ImportError as exc:
        raise RuntimeError("The Habitat import failed in the LoopVLN simulation environment: %r" % exc) from exc
    habitat_config = habitat_task_config(config, episode_id)
    environment = HabitatEnvironment(habitat_config)
    system2 = build_system2(config.system2)
    if event_logger is not None and hasattr(event_logger, "path"):
        system2.asset_root = Path(event_logger.path).parent
    harness = LoopVLNHarness(
        environment=environment,
        executor=HabitatExecutor(habitat_config),
        system2=system2,
        system1=build_system1(config.system1),
        config=config.harness,
        event_logger=event_logger,
        max_episode_steps=int(habitat_config.TASK_CONFIG.ENVIRONMENT.MAX_EPISODE_STEPS),
    )
    return harness, environment


def load_episode_ids(path: str, limit: Optional[int] = None) -> List[str]:
    file_path = Path(path)
    if file_path.suffix == ".gz":
        handle = gzip.open(str(file_path), "rt", encoding="utf-8")
    else:
        handle = file_path.open("r", encoding="utf-8")
    with handle:
        if file_path.suffix in (".json", ".gz"):
            data = json.load(handle)
            records = data if isinstance(data, list) else data.get("episodes", [])
            ids = [str(item.get("episode_id", item) if isinstance(item, dict) else item) for item in records]
        else:
            ids = [line.strip() for line in handle if line.strip() and not line.lstrip().startswith("#")]
    _check_episode_ids(ids)
    return ids[:limit] if limit else ids


def _check_episode_ids(ids: List[str]) -> None:
    for episode_id in ids:
        if not episode_id or episode_id in {".", ".."} or "/" in episode_id or "\\" in episode_id:
            raise ValueError("unsafe episode id: %s" % episode_id)
    if len(set(ids)) != len(ids):
        raise ValueError("episode ids must be unique within a run")


def _seed_process(seed: int) -> None:
    """Seed the worker itself, not only the Habitat config."""
    import random

    random.seed(int(seed))
    for module_name in ("numpy", "torch"):
        try:
            module = __import__(module_name)
        except ImportError:
            continue
        try:
            module.random.seed(int(seed)) if module_name == "numpy" else module.manual_seed(int(seed))
        except Exception:
            pass


def _run_one_episode(config: ExperimentConfig, run_path: str, run_id: str, episode_id: str, attempt: int) -> Dict[str, Any]:
    """Worker-safe episode function; each worker owns one attempt directory."""
    from loopvln.artifacts import EpisodeArtifacts

    episode_artifacts = EpisodeArtifacts(
        Path(run_path) / "episodes" / str(episode_id) / ("attempt-%03d" % attempt), run_id, str(episode_id), attempt,
    )
    episode_artifacts.write_status({"state": "running", "status": "incomplete", "episode_id": str(episode_id), "attempt_id": episode_artifacts.attempt_id})
    environment = None
    try:
        harness, environment = build_simulation_harness(config, episode_artifacts.events, episode_id=episode_id)
        _seed_process(config.runtime.seed)
        episode = harness.run_episode(episode_id, "")
        metrics = episode_metrics(episode.metadata.get("metrics", {}))
        control_metrics = {key: episode.metadata.get(key) for key in _CONTROL_METRIC_KEYS if episode.metadata.get(key) is not None}
        if episode.metadata.get("budget_stop"):
            control_metrics["budget_stops"] = 1
        summary = {
            "episode_id": str(episode_id),
            "attempt_id": episode_artifacts.attempt_id,
            "status": "completed",
            "decisions": episode.decision_count,
            "total_system2_calls": int(episode.metadata.get("total_system2_calls", episode.decision_count) or 0),
            "segments": episode.segment_count,
            "environment_steps": episode.environment_step,
            "metrics": metrics,
            "control_metrics": control_metrics,
        }
        episode_artifacts.write_status(dict(summary, state="completed"))
        episode_artifacts.write_json("summary.json", summary)
        return summary
    except Exception as exc:
        try:
            episode_artifacts.events.emit(Event(event_type="episode_failed", component="runner", payload={"error": repr(exc)}))
        except Exception:
            pass
        summary = {"episode_id": str(episode_id), "attempt_id": episode_artifacts.attempt_id, "status": "failed", "state": "failed", "error": repr(exc), "metrics": {}}
        episode_artifacts.write_status(summary)
        episode_artifacts.write_json("summary.json", summary)
        return summary
    finally:
        try:
            episode_artifacts.events.flush_trajectory()
        except Exception:
            pass
        if environment is not None:
            try:
                environment.close()
            except Exception:
                pass


def run_experiment(config: ExperimentConfig, episode_ids: Iterable[str]) -> Path:
    """Run the episodes, keeping one attempt directory per episode."""
    config.validate()
    episode_ids = [str(item) for item in episode_ids]
    _check_episode_ids(episode_ids)
    cfg_hash = config_hash(config)
    artifacts = RunArtifacts.create(config.logging.output_root, config.dataset, config.environment.split, cfg_hash)
    artifacts.initialize({
        "schema_version": 1,
        "run_id": artifacts.run_id,
        "config_hash": cfg_hash,
        "episodes": episode_ids,
        "prompt": {"path": "system2/prompt.txt", "sha256": sha256_file(str(PROMPT_PATH))},
    }, config_dict(config))
    _set_run_state(artifacts, "running")
    artifacts.run_events.emit(Event(event_type="run_started", component="runner", payload={"episodes": episode_ids, "config_hash": cfg_hash}))
    attempts = {episode_id: 1 for episode_id in episode_ids}
    summaries = _run_attempts(config, artifacts, episode_ids, attempts)
    aggregate = _aggregate_summary(artifacts.run_id, summaries)
    artifacts.run_events.emit(Event(event_type="run_finished", component="runner", payload={"count": aggregate["count"], "completed": aggregate["completed"], "failed": aggregate["failed"]}))
    artifacts.finish(aggregate)
    return artifacts.path


def _set_run_state(artifacts: RunArtifacts, state: str) -> None:
    from loopvln.artifacts import _atomic_json

    config_hash_value = None
    try:
        config_hash_value = json.loads((artifacts.path / "manifest.json").read_text(encoding="utf-8")).get("config_hash")
    except Exception:
        pass
    _atomic_json(artifacts.path / "status.json", {"state": state, "run_id": artifacts.run_id, "config_hash": config_hash_value})


_SUCCESS_LIKE_METRICS = ("SR", "SPL", "oracle_success", "NDTW", "SDTW")


def _aggregate_summary(run_id: str, summaries: List[Dict[str, Any]]) -> Dict[str, Any]:
    numeric: Dict[str, List[float]] = {}
    control_numeric: Dict[str, List[float]] = {}
    for item in summaries:
        for key, value in (item.get("metrics", {}) or {}).items():
            if isinstance(value, (int, float, bool)):
                numeric.setdefault(key, []).append(float(value))
        for key, value in (item.get("control_metrics", {}) or {}).items():
            if isinstance(value, (int, float, bool)):
                control_numeric.setdefault(key, []).append(float(value))
    count = len(summaries)
    return {
        "run_id": run_id,
        "episodes": summaries,
        "count": count,
        "completed": sum(item.get("status") == "completed" for item in summaries),
        "failed": sum(item.get("status") == "failed" for item in summaries),
        "metrics_mean": {key: (sum(values) / len(values)) for key, values in numeric.items() if values},
        "metrics_count": {key: len(values) for key, values in numeric.items()},
        "control_metrics_mean": {key: sum(values) / len(values) for key, values in control_numeric.items() if values},
        "control_metrics_count": {key: len(values) for key, values in control_numeric.items()},
        "metrics_mean_all_episodes": {
            key: (sum(numeric[key]) / float(count)) for key in _SUCCESS_LIKE_METRICS if key in numeric and count
        },
        "episodes_without_metrics": [
            str(item.get("episode_id"))
            for item in summaries
            if not any(isinstance(value, (int, float, bool)) for value in (item.get("metrics") or {}).values())
        ],
    }


def _claim_worker_gpu(counter: Any, lock: Any, gpu_ids: List[int]) -> None:
    """Pin one worker process to one simulator GPU, once, before Habitat loads.

    The pool reuses processes across episodes, so the device is claimed at
    worker startup rather than per job; re-pointing CUDA after a context
    exists would not take effect.
    """
    if not gpu_ids:
        return
    with lock:
        index = int(counter.value)
        counter.value = index + 1
    gpu_id = gpu_ids[index % len(gpu_ids)]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["LOOPVLN_WORKER_GPU"] = str(gpu_id)


def _run_attempts(config: ExperimentConfig, artifacts: RunArtifacts, episode_ids: List[str], attempts: Dict[str, int]) -> List[Dict[str, Any]]:
    jobs = [(config, str(artifacts.path), artifacts.run_id, episode_id, attempts[episode_id]) for episode_id in episode_ids]
    gpu_ids = [int(item) for item in config.runtime.simulator_gpu_ids]
    if config.runtime.workers > 1 and len(jobs) > 1:
        context = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(
            max_workers=min(config.runtime.workers, len(jobs)),
            mp_context=context,
            initializer=_claim_worker_gpu,
            initargs=(context.Value("i", 0), context.Lock(), gpu_ids),
        ) as pool:
            values = list(pool.map(_run_one_episode_star, jobs))
    else:
        if gpu_ids:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[0])
            os.environ["LOOPVLN_WORKER_GPU"] = str(gpu_ids[0])
        values = [_run_one_episode(*job) for job in jobs]
    by_id = {item["episode_id"]: item for item in values}
    return [by_id[item] for item in episode_ids]


def _run_one_episode_star(job: Tuple[Any, ...]) -> Dict[str, Any]:
    return _run_one_episode(*job)


def resume_experiment(config: ExperimentConfig, run_path: str, episode_ids: Optional[Iterable[str]] = None) -> Path:
    """Resume only failed/incomplete attempts with an identical config hash."""
    config.validate()
    artifacts = RunArtifacts.open_existing(run_path)
    manifest = json.loads((artifacts.path / "manifest.json").read_text(encoding="utf-8"))
    expected_hash = str(manifest.get("config_hash", ""))
    actual_hash = config_hash(config)
    if expected_hash != actual_hash:
        raise ValueError("resume config hash mismatch: run=%s current=%s" % (expected_hash, actual_hash))
    all_ids = [str(item) for item in manifest.get("episodes", [])]
    ids = [str(item) for item in (episode_ids if episode_ids is not None else all_ids)]
    _check_episode_ids(all_ids)
    _check_episode_ids(ids)
    pending: List[str] = []
    latest: Dict[str, Dict[str, Any]] = {}
    attempts: Dict[str, int] = {}
    for episode_id in all_ids:
        attempt_dirs = sorted((artifacts.path / "episodes" / episode_id).glob("attempt-*"))
        attempts[episode_id] = (int(attempt_dirs[-1].name.rsplit("-", 1)[-1]) + 1) if attempt_dirs else 1
        status = {}
        if attempt_dirs and (attempt_dirs[-1] / "status.json").exists():
            status = json.loads((attempt_dirs[-1] / "status.json").read_text(encoding="utf-8"))
        latest[episode_id] = status
        if episode_id in ids and status.get("status") != "completed" and status.get("state") != "completed":
            pending.append(episode_id)
    if pending:
        latest.update({item["episode_id"]: item for item in _run_attempts(config, artifacts, pending, {key: attempts[key] for key in pending})})
    summaries = [latest[item] for item in all_ids if item in latest]
    aggregate = _aggregate_summary(artifacts.run_id, summaries)
    artifacts.run_events.emit(Event(event_type="run_resumed", component="runner", payload={"episodes": ids, "pending": pending}))
    artifacts.run_events.emit(Event(event_type="run_finished", component="runner", payload={"count": aggregate["count"], "completed": aggregate["completed"], "failed": aggregate["failed"]}))
    artifacts.finish(aggregate)
    return artifacts.path
