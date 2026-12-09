"""Append-only events and self-contained experiment artifacts."""

from __future__ import annotations

import csv
import dataclasses
import datetime as _dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, Optional
from enum import Enum

from loopvln.harness.types import Event


def jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {key: jsonable(item) for key, item in dataclasses.asdict(value).items()}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value


    if hasattr(value, "shape"):
        return {"__array__": True, "shape": list(value.shape), "dtype": str(getattr(value, "dtype", "unknown"))}
    return repr(value)


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(jsonable(payload), handle, indent=2, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, str(path))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class EventLogger:
    def __init__(self, path: Path, run_id: str, episode_id: Optional[str] = None, attempt_id: Optional[str] = None, decision_dir: Optional[Path] = None, asset_dir: Optional[Path] = None) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.episode_id = episode_id
        self.attempt_id = attempt_id
        self.sequence = 0
        self.decision_dir = decision_dir
        self.asset_dir = asset_dir
        self.started_monotonic = time.monotonic()
        self.elapsed_offset = 0.0
        self.trajectory_rows = []
        self.last_asset_records = {}
        if self.path.exists() and self.path.stat().st_size:
            try:
                last = self.path.read_text(encoding="utf-8").splitlines()[-1]
                previous = json.loads(last)
                self.sequence = int(previous.get("sequence", 0))
                self.elapsed_offset = float(previous.get("elapsed_seconds", 0.0))
            except Exception:
                self.sequence = 0

    def emit(self, event: Event) -> Dict[str, Any]:
        self.sequence += 1
        now = _dt.datetime.now(_dt.timezone.utc)
        # Continue elapsed session time across restarts without counting the paused interval.
        elapsed = round(self.elapsed_offset + time.monotonic() - self.started_monotonic, 6)
        payload = {
            "schema_version": 1,
            "event_id": "%s:%s:%06d" % (self.episode_id or self.run_id, self.attempt_id or "run", self.sequence),
            "run_id": event.run_id or self.run_id,
            "episode_id": event.episode_id or self.episode_id,
            "attempt_id": event.attempt_id or self.attempt_id,
            "decision_id": event.decision_id,
            "segment_id": event.segment_id,
            "step_id": event.step_id,
            "sequence": self.sequence,
            "timestamp_utc": now.isoformat(),
            "elapsed_seconds": elapsed,
            "monotonic_elapsed_seconds": elapsed,
            "event_type": event.event_type,
            "component": event.component,
            "payload": jsonable(event.payload),
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
        return payload

    def record_trajectory(self, row: Dict[str, Any]) -> None:
        """Record one low-level row for the episode trajectory table."""
        self.trajectory_rows.append(dict(row))

    def flush_trajectory(self) -> None:
        """Atomically-ish flush the collected rows beside ``events.jsonl``."""
        path = self.path.parent / "trajectory.csv"
        rows = list(self.trajectory_rows)
        if not rows:
            path.write_text("\n", encoding="utf-8")
            return
        keys = sorted({key for row in rows for key in row})
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: json.dumps(jsonable(row.get(key)), ensure_ascii=False) if isinstance(row.get(key), (dict, list, tuple)) else row.get(key, "") for key in keys})

    def write_decision(self, decision_id: str, payload: Dict[str, Any]) -> None:
        if self.decision_dir is None:
            return
        _atomic_json(self.decision_dir / (decision_id + ".json"), payload)

    def save_observation(self, name: str, observation: Any, force: bool = False) -> Dict[str, str]:
        """Save an observation's RGB (PNG) and depth (.npy) under ``assets/<name>`` and return relative references.

        ``force`` rewrites an existing asset of the same name (a re-used panorama view)."""
        if self.asset_dir is None:
            return {}
        target = self.asset_dir / name
        target.mkdir(parents=True, exist_ok=True)
        refs: Dict[str, str] = {}
        self.last_asset_records = {}
        rgb = getattr(observation, "rgb", None)
        if rgb is not None:
            try:
                from PIL import Image
                image = rgb if isinstance(rgb, Image.Image) else Image.fromarray(rgb)
                path = target / "rgb.png"
                image.save(str(path))
                refs["rgb"] = str(path.relative_to(self.path.parent))
                refs["rgb_sha256"] = sha256_file(str(path))
                rgb_shape = list(getattr(rgb, "shape", ())) if hasattr(rgb, "shape") else [int(getattr(rgb, "height", 0)), int(getattr(rgb, "width", 0)), len(getattr(rgb, "getbands", lambda: ())())]
                self.last_asset_records["rgb"] = {"path": refs["rgb"], "sha256": refs["rgb_sha256"], "kind": "rgb", "shape": rgb_shape, "dtype": str(getattr(rgb, "dtype", "uint8"))}
            except Exception:
                pass
        depth = getattr(observation, "depth", None)
        if depth is not None:
            try:
                import numpy as np
                path = target / "depth.npy"
                np.save(str(path), np.asarray(depth))
                refs["depth"] = str(path.relative_to(self.path.parent))
                refs["depth_sha256"] = sha256_file(str(path))
                self.last_asset_records["depth"] = {"path": refs["depth"], "sha256": refs["depth_sha256"], "kind": "depth", "shape": list(getattr(depth, "shape", ())), "dtype": str(getattr(depth, "dtype", "unknown"))}
            except Exception:
                pass
        return refs


class EpisodeArtifacts:
    def __init__(self, path: Path, run_id: str, episode_id: str, attempt: int) -> None:
        self.path = path
        self.path.mkdir(parents=True, exist_ok=True)
        (self.path / "decisions").mkdir(parents=True, exist_ok=True)
        (self.path / "assets").mkdir(parents=True, exist_ok=True)
        self.episode_id = str(episode_id)
        self.attempt_id = "attempt-%03d" % attempt
        self.events = EventLogger(self.path / "events.jsonl", run_id, self.episode_id, self.attempt_id, self.path / "decisions", self.path / "assets")

    def write_json(self, relative: str, payload: Any) -> None:
        _atomic_json(self.path / relative, payload)

    def write_decision(self, decision_id: str, payload: Dict[str, Any]) -> None:
        self.write_json(os.path.join("decisions", decision_id + ".json"), payload)

    def write_status(self, payload: Dict[str, Any]) -> None:
        self.write_json("status.json", payload)

    def flush_trajectory(self) -> None:
        self.write_trajectory(self.events.trajectory_rows)

    def write_trajectory(self, rows: Iterable[Dict[str, Any]]) -> None:
        rows = list(rows)
        path = self.path / "trajectory.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not rows:
            path.write_text("\n", encoding="utf-8")
            return
        keys = sorted({key for row in rows for key in row})
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: json.dumps(jsonable(row.get(key)), ensure_ascii=False) if isinstance(row.get(key), (dict, list, tuple)) else row.get(key, "") for key in keys})


class RunArtifacts:
    def __init__(self, path: Path, run_id: str) -> None:
        self.path = path
        self.run_id = run_id
        self.path.mkdir(parents=True, exist_ok=True)
        self._episode_attempts: Dict[str, int] = {}

    @classmethod
    def create(cls, output_root: str, dataset: str, split: str, cfg_hash: str) -> "RunArtifacts":
        """A new run directory ``<output_root>/<dataset>/<split>/<UTC time>__cfg-<hash>__src-<hash>``."""
        for label, value in (("dataset", dataset), ("split", split)):
            if not value or value in (".", "..") or "/" in str(value) or "\\" in str(value):
                raise ValueError("unsafe artifact path component %s: %s" % (label, value))
        root = Path(output_root) / dataset / split
        timestamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        base_id = "%s__cfg-%s__src-%s" % (timestamp, cfg_hash[:8], source_hash()[:8])
        run_id = base_id
        nonce = 1
        while (root / run_id / "manifest.json").exists():
            run_id = "%s-r%02d" % (base_id, nonce)
            nonce += 1
        return cls(root / run_id, run_id)

    def initialize(self, manifest: Dict[str, Any], resolved_config: Dict[str, Any]) -> None:
        if (self.path / "manifest.json").exists():
            raise FileExistsError("run manifest already exists: %s" % (self.path / "manifest.json"))
        _atomic_json(self.path / "manifest.json", manifest)
        _atomic_json(self.path / "status.json", {"state": "created", "run_id": self.run_id, "config_hash": manifest.get("config_hash")})
        _atomic_json(self.path / "config" / "resolved.json", resolved_config)
        _atomic_json(self.path / "provenance" / "episodes.json", {"episodes": list(manifest.get("episodes", [])), "count": len(manifest.get("episodes", []))})
        _atomic_json(self.path / "provenance" / "seed.json", {"seed": resolved_config.get("runtime", {}).get("seed") if isinstance(resolved_config, dict) else None})
        prompt_source = Path(__file__).resolve().parent / "system2" / "prompt.txt"
        prompt_target = self.path / "prompts" / "system2.txt"
        prompt_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(str(prompt_source), str(prompt_target))
        _atomic_json(self.path / "provenance" / "prompt.json", {"path": "prompts/system2.txt", "sha256": sha256_file(str(prompt_target))})
        self._snapshot_sources()
        system2 = resolved_config.get("system2", {}) if isinstance(resolved_config, dict) else {}
        _atomic_json(self.path / "provenance" / "model_service.json", {
            "model": system2.get("model"),
            "base_url_env": system2.get("base_url_env"),
            "api_key_env": system2.get("api_key_env"),
            "credentials": "not recorded",
        })
        _atomic_json(self.path / "provenance" / "environment.json", environment_metadata())
        self.run_events = EventLogger(self.path / "run_events.jsonl", self.run_id)

    @classmethod
    def open_existing(cls, path: str) -> "RunArtifacts":
        """Open a run for resume without replacing its manifest or attempts."""
        root = Path(path)
        manifest_path = root / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError("not a LoopVLN run: %s" % root)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        instance = cls(root, str(manifest.get("run_id") or root.name))
        instance.run_events = EventLogger(root / "run_events.jsonl", instance.run_id)
        episodes_root = root / "episodes"
        if episodes_root.exists():
            for episode_dir in episodes_root.iterdir():
                if not episode_dir.is_dir():
                    continue
                attempts = []
                for attempt_dir in episode_dir.glob("attempt-*"):
                    try:
                        attempts.append(int(attempt_dir.name.rsplit("-", 1)[-1]))
                    except ValueError:
                        continue
                if attempts:
                    instance._episode_attempts[episode_dir.name] = max(attempts)
        return instance

    def episode(self, episode_id: str, attempt: Optional[int] = None) -> EpisodeArtifacts:
        key = str(episode_id)
        if attempt is None:
            attempt = self._episode_attempts.get(key, 0) + 1
        self._episode_attempts[key] = max(attempt, self._episode_attempts.get(key, 0))
        return EpisodeArtifacts(self.path / "episodes" / key / ("attempt-%03d" % attempt), self.run_id, key, attempt)

    def finish(self, summary: Dict[str, Any]) -> None:
        self._write_reports(summary)
        _atomic_json(self.path / "reports" / "aggregate.json", summary)
        config_hash_value = None
        try:
            config_hash_value = json.loads((self.path / "manifest.json").read_text(encoding="utf-8")).get("config_hash")
        except Exception:
            pass
        _atomic_json(self.path / "status.json", {"state": "finished", "run_id": self.run_id, "config_hash": config_hash_value, "summary": summary})

    def _snapshot_sources(self) -> None:
        """Copy the executed package so a run stays readable without the repo."""

        root = Path(__file__).resolve().parent
        target_root = self.path / "source"
        files: Dict[str, str] = {}
        for path in sorted(root.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.suffix not in (".py", ".yaml", ".yml", ".txt"):
                continue
            relative = path.relative_to(root)
            target = target_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(str(path), str(target))
            files[str(relative)] = sha256_file(str(target))
        _atomic_json(self.path / "provenance" / "source.json", {"source_hash": source_hash(), "files": files})

    def _write_reports(self, summary: Dict[str, Any]) -> None:
        """episodes.csv, model_usage.csv (S2 calls, tokens, latency, retries and invalid replies) and failures.csv."""
        reports = self.path / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        episodes = list(summary.get("episodes", []))
        self._write_csv(reports / "episodes.csv", episodes)
        model = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "latency_seconds": 0.0, "transport_retries": 0, "fallbacks": 0}
        failures = []
        selected_attempts = {(str(item.get("episode_id")), str(item.get("attempt_id"))) for item in episodes if item.get("episode_id") is not None and item.get("attempt_id")}
        for attempt_dir in (self.path / "episodes").glob("*/attempt-*"):
            if selected_attempts and (attempt_dir.parent.name, attempt_dir.name) not in selected_attempts:
                continue
            for decision_file in attempt_dir.glob("decisions/*.json"):
                try:
                    record = json.loads(decision_file.read_text(encoding="utf-8"))
                    call = record.get("vlm_call", {})
                    usage = call.get("usage", {})
                    model["calls"] += 1
                    model["input_tokens"] += int(usage.get("input_tokens", 0) or 0)
                    model["output_tokens"] += int(usage.get("output_tokens", 0) or 0)
                    model["total_tokens"] += int(usage.get("total_tokens", 0) or 0)
                    model["latency_seconds"] += float(call.get("latency_seconds", 0.0) or 0.0)
                    model["transport_retries"] += int(call.get("transport_retries", 0) or 0)
                    if (record.get("decision") or {}).get("source") == "fallback":
                        model["fallbacks"] += 1
                except Exception:
                    pass
            status_file = attempt_dir / "status.json"
            if status_file.exists():
                try:
                    status = json.loads(status_file.read_text(encoding="utf-8"))
                    if status.get("status") == "failed":
                        failures.append(status)
                except Exception:
                    pass
        model["decisions"] = sum(int(item.get("decisions", 0) or 0) for item in episodes)
        model["total_system2_calls"] = sum(int(item.get("total_system2_calls") or item.get("decisions", 0) or 0) for item in episodes)
        model["environment_steps"] = sum(int(item.get("environment_steps", 0) or 0) for item in episodes)
        self._write_csv(reports / "model_usage.csv", [model])
        self._write_csv(reports / "failures.csv", failures)

    @staticmethod
    def _write_csv(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
        rows = list(rows)
        if not rows:
            path.write_text("\n", encoding="utf-8")
            return
        keys = sorted({key for row in rows for key in row})
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: json.dumps(jsonable(row.get(key)), ensure_ascii=False) if isinstance(row.get(key), (dict, list, tuple)) else row.get(key, "") for key in keys})


def git_short_hash() -> str:
    try:
        value = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        return value or "nogit"
    except Exception:
        return "nogit"


def source_hash() -> str:
    """Digest of the loopvln sources actually loaded for this run.

    The git commit describes the surrounding repository, which says nothing
    about edits to this package.  Hashing the files themselves is the only
    identifier that changes whenever the executed behaviour changes.
    """

    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        if path.suffix not in (".py", ".yaml", ".yml", ".txt"):
            continue
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def environment_metadata() -> Dict[str, Any]:
    metadata = {
        "python": sys.version,
        "platform": platform.platform(),
        "executable": sys.executable,
        "cwd": os.getcwd(),
        "command": list(sys.argv),
        "git_commit": git_short_hash(),
        "source_hash": source_hash(),
    }
    try:
        metadata["git_dirty"] = bool(subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True).strip())
    except Exception:
        metadata["git_dirty"] = None
    for command, key in (([sys.executable, "-m", "pip", "freeze"], "pip_freeze"), (["conda", "list", "--explicit"], "conda_explicit"), (["nvidia-smi", "--query-gpu=driver_version,name", "--format=csv,noheader"], "cuda")):
        try:
            metadata[key] = subprocess.check_output(command, stderr=subprocess.DEVNULL, text=True, timeout=10).splitlines()
        except Exception:
            metadata[key] = []
    return metadata


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
