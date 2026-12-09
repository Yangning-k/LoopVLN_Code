"""Read-only integrity checks and summaries of a run directory (``python -m loopvln inspect``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def read_events(path: str) -> List[Dict[str, Any]]:
    events = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    required = {"schema_version", "event_id", "run_id", "sequence", "timestamp_utc", "elapsed_seconds", "event_type", "component", "payload"}
    for item in events:
        missing = required - set(item)
        if missing:
            raise ValueError("event missing fields %s: %s" % (sorted(missing), path))
    if events:
        run_ids = {item.get("run_id") for item in events}
        episode_ids = {item.get("episode_id") for item in events}
        if len(run_ids) != 1 or len(episode_ids) != 1:
            raise ValueError("event identity mismatch: %s" % path)
    sequences = [int(item["sequence"]) for item in events]
    expected = list(range(1, len(events) + 1))
    if sequences != expected:
        raise ValueError("event sequence is not contiguous: %s" % path)
    elapsed = [float(item["elapsed_seconds"]) for item in events]
    if any(right < left for left, right in zip(elapsed, elapsed[1:])):
        raise ValueError("event elapsed time is not monotonic: %s" % path)
    if len({item["event_id"] for item in events}) != len(events):
        raise ValueError("duplicate event id: %s" % path)
    return events


def replay_episode(path: str) -> Dict[str, Any]:
    events = read_events(path)
    decisions = [event.get("payload", {}) for event in events if event.get("event_type") == "s2_decision"]
    return {
        "episode_id": events[0].get("episode_id") if events else None,
        "event_count": len(events),
        "decisions": decisions,
        "finished": bool(events and events[-1].get("event_type") == "episode_finished"),
    }


def validate_run(path: str) -> Dict[str, Any]:
    root = Path(path)
    files = list(root.glob("episodes/*/attempt-*/events.jsonl"))
    results = [replay_episode(str(file)) for file in files]
    manifest = root / "manifest.json"
    if not manifest.exists():
        raise ValueError("missing manifest: %s" % root)
    run_events = root / "run_events.jsonl"
    run_event_count = len(read_events(str(run_events))) if run_events.exists() and run_events.stat().st_size else 0
    return {"run": str(root), "episodes": len(results), "finished": sum(item["finished"] for item in results), "run_events": run_event_count, "details": results}
