"""Small read-only browser for a LoopVLN run directory.

The viewer deliberately uses only the Python standard library.  It serves the
run itself (including RGB assets) and exposes a few JSON endpoints consumed by
the embedded page.  Files are resolved below the selected run directory so a
bad URL cannot escape the run.
"""

from __future__ import annotations

import csv
import json
import mimetypes
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import parse_qs, unquote, urlparse

from loopvln.viewer_media import (
    find_dataset_root,
    load_episode_records,
    load_gt_records,
    load_translations,
)
from loopvln.viewer_replay import WORKER_PREFIX, cached_geometry, default_cache_dir
from loopvln.viewer_trace import build_trace, episode_digest


PIPELINE_PAGE_PATH = Path(__file__).with_name("web") / "pipeline.html"


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return default


def _read_events(path: Path) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
                if isinstance(item, dict):
                    events.append(item)
            except ValueError:
                continue
    except OSError:
        pass
    return events


def _read_csv(path: Path) -> List[Dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    except (OSError, csv.Error):
        return []


def _attempt_dirs(root: Path, episode_id: str) -> List[Path]:
    base = root / "episodes" / episode_id
    return sorted((p for p in base.glob("attempt-*") if p.is_dir()), key=lambda p: p.name)


def _safe_child(root: Path, relative: str) -> Optional[Path]:
    """Resolve a URL path below root, rejecting traversal and symlink escape."""
    try:
        candidate = (root / relative).resolve()
        base = root.resolve()
        candidate.relative_to(base)
    except (OSError, ValueError):
        return None
    return candidate


_OBS_STEP_RE = re.compile(r'"step"\s*:\s*(\d+)')


class ReplayManager:
    """Feeds episode ids to one long-lived Habitat replay process (``viewer_replay --worker``).

    The most recent request is served first, so clicking through episodes does not wait behind a pre-render
    queue. Without Habitat the worker fails, and the page keeps working from the logged images.
    """

    def __init__(self, run_root: Path, cache_dir: Path, enabled: bool = True) -> None:
        self.run_root = run_root
        self.cache_dir = cache_dir
        self.enabled = enabled
        self._cond = threading.Condition()
        self._pending: List[str] = []
        self._state: Dict[str, str] = {}
        self._thread: Optional[threading.Thread] = None
        self._process: Optional[subprocess.Popen] = None

    def status(self, episode_id: str, attempt: Path) -> Dict[str, Any]:
        geometry = cached_geometry(self.cache_dir, attempt, episode_id)
        if geometry is not None:
            return {"status": "ready", "geometry": geometry, "base": "/replay/%s/%s/" % (episode_id, attempt.name)}
        if not self.enabled:
            return {"status": "disabled"}
        with self._cond:
            state = self._state.get(episode_id, "")
            if state.startswith("failed"):
                return {"status": "failed", "error": state[len("failed"):].strip()}
            if state not in ("queued", "running"):
                self._state[episode_id] = "queued"
                self._pending.append(episode_id)
            elif state == "queued":
                self._pending.remove(episode_id)
                self._pending.append(episode_id)
            self._start()
            self._cond.notify_all()
            return {"status": self._state[episode_id], "queue": len(self._pending)}

    def prerender(self, episode_ids: Sequence[str]) -> None:
        if not self.enabled:
            return
        with self._cond:
            for episode_id in reversed(list(episode_ids)):
                if episode_id not in self._state:
                    self._state[episode_id] = "queued"
                    self._pending.insert(0, episode_id)
            self._start()
            self._cond.notify_all()

    def _start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._loop, name="loopvln-replay", daemon=True)
            self._thread.start()

    def _worker(self) -> subprocess.Popen:
        if self._process is not None and self._process.poll() is None:
            return self._process
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        log = (self.cache_dir / "replay.log").open("ab")
        self._process = subprocess.Popen(
            [sys.executable, "-m", "loopvln.viewer_replay", str(self.run_root), "--cache", str(self.cache_dir), "--worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, cwd=str(Path(__file__).resolve().parents[1]),
            text=True, bufsize=1,
        )
        return self._process

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._pending:
                    self._cond.wait()
                episode_id = self._pending.pop()
                self._state[episode_id] = "running"
            result = "failed worker exited"
            try:
                worker = self._worker()
                worker.stdin.write(episode_id + "\n")
                worker.stdin.flush()
                for line in worker.stdout:
                    if not line.startswith(WORKER_PREFIX):
                        continue
                    parts = line[len(WORKER_PREFIX):].strip().split(" ", 2)
                    if len(parts) >= 2 and parts[0] in ("done", "failed") and parts[1] == episode_id:
                        result = "done" if parts[0] == "done" else "failed " + (parts[2] if len(parts) > 2 else "")
                        break
            except Exception as exc:
                result = "failed %r" % (exc,)
            with self._cond:
                self._state[episode_id] = result
                self._cond.notify_all()

    def close(self) -> None:
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()


class ViewerHandler(BaseHTTPRequestHandler):
    server_version = "LoopVLNViewer/1.0"

    @property
    def root(self) -> Path:
        return self.server.run_root

    def _send(self, body: bytes, content_type: str = "application/json; charset=utf-8", status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: Any, status: int = 200) -> None:
        self._send(json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8"), status=status)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path in ("/", "/pipeline", "/pipeline.html"):
                self._send(PIPELINE_PAGE_PATH.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/run":
                self._json(self.run_overview(refresh=bool(parse_qs(parsed.query).get("refresh"))))
            elif path.startswith("/api/trace/"):
                self._json(self.trace(unquote(path[len("/api/trace/"):]).strip("/")))
            elif path.startswith("/api/replay/"):
                self._json(self.replay_status(unquote(path[len("/api/replay/"):]).strip("/")))
            elif path.startswith("/replay/"):
                self.replay_file(unquote(path[len("/replay/"):]))
            elif path.startswith("/api/decision/"):
                decision_id = unquote(path[len("/api/decision/"):]).strip("/")
                query = parse_qs(parsed.query)
                self._json(self.decision(decision_id, query.get("episode", [""])[0], query.get("attempt", [""])[0]))
            elif path.startswith("/files/"):
                self.file(unquote(path[len("/files/"):]))
            else:
                self._json({"error": "not found"}, status=404)
        except ValueError as exc:
            self._json({"error": str(exc)}, status=400)
        except Exception as exc:
            self._json({"error": str(exc)}, status=500)


    def _replay_manager(self) -> Optional[ReplayManager]:
        return getattr(self.server, "replay_manager", None)

    def run_overview(self, refresh: bool = False) -> Dict[str, Any]:
        server = self.server
        cached = getattr(server, "harness_run_overview", None)
        if cached is not None and not refresh:
            return cached
        manifest = _read_json(self.root / "manifest.json", {}) or {}
        resolved = self._run_metadata()
        aggregate = _read_json(self.root / "reports" / "aggregate.json", {}) or {}
        usage_rows = _read_csv(self.root / "reports" / "model_usage.csv")
        ids = [str(x) for x in manifest.get("episodes", [])] if isinstance(manifest, dict) else []
        if (self.root / "episodes").is_dir():
            ids += [p.name for p in sorted((self.root / "episodes").iterdir()) if p.is_dir() and p.name not in ids]
        translations = self._dataset_metadata().get("translations", {})
        episodes = []
        for episode_id in ids:
            attempt = self._latest_attempt(episode_id)
            if attempt is None:
                episodes.append({"episode_id": episode_id, "status": "pending", "mechanisms": {}})
                continue
            row = episode_digest(attempt, episode_id)
            row["instruction_zh"] = str((translations.get(episode_id) or {}).get("instruction_zh") or "")
            episodes.append(row)
        system2 = resolved.get("system2", {}) if isinstance(resolved, dict) else {}
        system1 = resolved.get("system1", {}) if isinstance(resolved, dict) else {}
        harness = resolved.get("harness", {}) if isinstance(resolved, dict) else {}
        environment = resolved.get("environment", {}) if isinstance(resolved, dict) else {}
        done = [e for e in episodes if e.get("success") is not None]

        def mean(key: str) -> Optional[float]:
            values = [float(e[key]) for e in done if e.get(key) is not None]
            return sum(values) / len(values) if values else None

        overview = {
            "run_id": manifest.get("run_id") or self.root.name,
            "dataset": resolved.get("dataset") if isinstance(resolved, dict) else None,
            "status": (_read_json(self.root / "status.json", {}) or {}).get("state"),
            "config": {
                "s2_model": system2.get("model"),
                "s1_model": system1.get("model"),
                "max_steps": environment.get("max_episode_steps"),
                "split": environment.get("split"),
                "data_path": environment.get("data_path"),
                "harness": dict(harness),
            },
            "metrics": {
                "count": len(episodes),
                "completed": len(done),
                "SR": mean("success"),
                "SPL": mean("spl"),
                "NE": mean("ne"),
                "OSR": mean("oracle_success"),
                "steps": mean("steps"),
                "s2_calls": mean("s2_calls"),
                "s1_calls": mean("s1_calls"),
            },
            "aggregate": aggregate.get("metrics_mean") or {},
            "model_usage": usage_rows[0] if usage_rows else {},
            "episodes": episodes,
            "replay": "enabled" if (self._replay_manager() and self._replay_manager().enabled) else "disabled",
        }
        server.harness_run_overview = overview
        return overview

    def trace(self, episode_id: str) -> Dict[str, Any]:
        if not episode_id or "/" in episode_id or "\\" in episode_id or episode_id in (".", ".."):
            raise ValueError("unsafe episode id")
        attempt = self._latest_attempt(episode_id)
        if attempt is None:
            return {"episode_id": episode_id, "error": "episode not found"}
        payload = build_trace(attempt, episode_id)
        payload["instruction_zh"] = self._episode_instruction(episode_id).get("instruction_zh", "")
        payload["files_base"] = "/files/episodes/%s/%s/" % (episode_id, attempt.name)
        return payload

    def replay_status(self, episode_id: str) -> Dict[str, Any]:
        if not episode_id or "/" in episode_id or "\\" in episode_id or episode_id in (".", ".."):
            raise ValueError("unsafe episode id")
        attempt = self._latest_attempt(episode_id)
        if attempt is None or not (attempt / "trajectory.csv").is_file():
            return {"status": "unavailable"}
        manager = self._replay_manager()
        if manager is None:
            cache_dir = getattr(self.server, "replay_cache_dir", None) or default_cache_dir(self.root)
            geometry = cached_geometry(Path(cache_dir), attempt, episode_id)
            if geometry is not None:
                return {"status": "ready", "geometry": geometry, "base": "/replay/%s/%s/" % (episode_id, attempt.name)}
            return {"status": "disabled"}
        return manager.status(episode_id, attempt)

    def replay_file(self, relative: str) -> None:
        cache_dir = getattr(self.server, "replay_cache_dir", None) or default_cache_dir(self.root)
        path = _safe_child(Path(cache_dir), relative)
        if path is None or not path.is_file() or path.suffix.lower() not in (".jpg", ".png", ".json"):
            self._json({"error": "file not found"}, status=404)
            return
        content_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))

        self.send_header("Cache-Control", "max-age=3600")
        self.end_headers()
        self.wfile.write(body)


    def _latest_attempt(self, episode_id: str) -> Optional[Path]:
        if not episode_id or "/" in episode_id or "\\" in episode_id or episode_id in (".", ".."):
            return None
        dirs = _attempt_dirs(self.root, episode_id)
        return dirs[-1] if dirs else None


    def _run_metadata(self) -> Dict[str, Any]:
        """Read resolved run metadata once; this is not experiment state."""
        server = self.server
        cache = getattr(server, "harness_viewer_cache", None)
        if cache is None:
            cache = {"lock": threading.RLock()}
            server.harness_viewer_cache = cache
        if "resolved" not in cache:
            cache["resolved"] = _read_json(self.root / "config" / "resolved.json", {}) or {}
        return cache["resolved"]

    def _dataset_metadata(self) -> Dict[str, Any]:
        server = self.server
        cache = getattr(server, "harness_viewer_cache", None)
        if cache is None:
            cache = {"lock": threading.RLock()}
            server.harness_viewer_cache = cache
        with cache["lock"]:
            if "dataset" in cache:
                return cache["dataset"]
            resolved = self._run_metadata()
            environment = resolved.get("environment", {}) if isinstance(resolved, dict) else {}
            split = str(environment.get("split", "val_unseen"))

            dataset_root = find_dataset_root(self.root, split) if environment.get("name") == "habitat" else None
            cache["dataset"] = {
                "split": split,
                "root": dataset_root,
                "episodes": load_episode_records(dataset_root, split),
                "gt": load_gt_records(dataset_root, split),
                "translations": load_translations(dataset_root, split),
            }
            return cache["dataset"]


    def _episode_instruction(self, episode_id: str) -> Dict[str, str]:
        data = self._dataset_metadata()
        translated = data.get("translations", {}).get(str(episode_id), {})
        record = data.get("episodes", {}).get(str(episode_id), {})
        instruction = str(translated.get("instruction", "") or "")
        if not instruction:
            raw = record.get("instruction", {}) if isinstance(record, dict) else {}
            instruction = str(raw.get("instruction_text", "") if isinstance(raw, dict) else raw or "")
        if not instruction:
            attempt = self._latest_attempt(episode_id)
            events = _read_events(attempt / "events.jsonl") if attempt else []
            started = next((e for e in events if e.get("event_type") == "episode_started"), {})
            instruction = str((started.get("payload") or {}).get("instruction", "") or "")
        return {
            "instruction": instruction,
            "instruction_zh": str(translated.get("instruction_zh", "") or ""),
        }


    def decision(self, decision_id: str, episode_id: str, attempt: str) -> Dict[str, Any]:
        if not episode_id or episode_id in {".", ".."} or "/" in episode_id or "\\" in episode_id or not decision_id or "/" in decision_id or "\\" in decision_id:
            raise ValueError("unsafe decision path")
        dirs = _attempt_dirs(self.root, episode_id)
        selected = next((p for p in dirs if p.name == attempt), dirs[-1] if dirs else None)
        if selected is None:
            return {"error": "episode not found"}
        payload = _read_json(selected / "decisions" / (decision_id + ".json"), {}) or {}


        call = payload.get("vlm_call", {}) if isinstance(payload, dict) else {}
        view_assets: Dict[str, str] = {}
        for view_id in call.get("attached_view_ids", []) if isinstance(call, dict) else []:
            view_path = selected / "assets" / str(view_id) / "rgb.png"
            if view_path.is_file():
                view_assets[str(view_id)] = str(view_path.relative_to(selected))
        if view_assets:
            payload["view_assets"] = view_assets
        return payload

    def file(self, relative: str) -> None:
        path = _safe_child(self.root, relative)
        if path is None or not path.is_file():
            self._json({"error": "file not found"}, status=404)
            return
        try:
            body = path.read_bytes()
        except OSError:
            self._json({"error": "file unavailable"}, status=404)
            return
        content_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self._send(body, content_type)

    def log_message(self, format: str, *args: Any) -> None:

        if not str(args[0]).startswith("/files/"):
            super().log_message(format, *args)


def serve(
    run_dir: str,
    host: str = "0.0.0.0",
    port: int = 9999,
    cache_dir: Optional[str] = None,
    replay: bool = True,
    prerender: bool = False,
) -> None:
    root = Path(run_dir).expanduser().resolve()
    if not (root / "manifest.json").is_file():
        raise FileNotFoundError("not a LoopVLN run directory: %s" % root)
    server = ThreadingHTTPServer((host, int(port)), ViewerHandler)
    server.run_root = root
    cache = Path(cache_dir).expanduser().resolve() if cache_dir else default_cache_dir(root)
    server.replay_cache_dir = cache
    manager = ReplayManager(root, cache, enabled=replay)
    server.replay_manager = manager
    if prerender:
        manifest = _read_json(root / "manifest.json", {}) or {}
        manager.prerender([str(x) for x in manifest.get("episodes", [])])
    print("LoopVLN viewer: http://%s:%d/ (run=%s, replay cache=%s)" % (host, int(port), root, cache), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        manager.close()
        server.server_close()


__all__ = ["serve"]
