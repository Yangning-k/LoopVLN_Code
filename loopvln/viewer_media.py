"""Transient media used by the LoopVLN compatibility viewer.

The experiment directory remains immutable: rendered frames are kept in the
viewer process and are never written to ``saved_rgb_images*`` or the run.
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional


def _read_json(path: Path) -> Any:
    try:
        if str(path).endswith(".gz"):
            with gzip.open(str(path), "rt", encoding="utf-8") as handle:
                return json.load(handle)
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None


def find_dataset_root(run_root: Path, split: str) -> Optional[Path]:
    """Find the R2R preprocessed directory without assuming one checkout path."""

    configured = os.environ.get("LOOPVLN_DATASET_ROOT", "").strip()
    candidates: List[Path] = []
    if configured:
        candidates.append(Path(configured).expanduser())

    for base in (run_root, Path.cwd(), Path(__file__).resolve()):
        for parent in [base] + list(base.parents):
            candidates.extend(
                [
                    parent / "data" / "datasets" / "r2r",
                ]
            )
    seen = set()
    for candidate in candidates:
        try:
            candidate = candidate.resolve()
        except OSError:
            continue
        if candidate in seen:
            continue
        seen.add(candidate)
        if (candidate / split / (split + "_gt.json.gz")).is_file() or (candidate / split / (split + ".json.gz")).is_file():
            return candidate
    return None


def load_episode_records(dataset_root: Optional[Path], split: str) -> Dict[str, Dict[str, Any]]:
    if dataset_root is None:
        return {}
    data = _read_json(dataset_root / split / (split + ".json.gz")) or {}
    records = data.get("episodes", []) if isinstance(data, dict) else data
    out: Dict[str, Dict[str, Any]] = {}
    for item in records if isinstance(records, list) else []:
        if isinstance(item, dict) and item.get("episode_id") is not None:
            out[str(item["episode_id"])] = item
    return out


def load_gt_records(dataset_root: Optional[Path], split: str) -> Dict[str, Dict[str, Any]]:
    if dataset_root is None:
        return {}
    data = _read_json(dataset_root / split / (split + "_gt.json.gz")) or {}
    if not isinstance(data, dict):
        return {}
    return {str(key): value for key, value in data.items() if isinstance(value, dict)}


def load_translations(dataset_root: Optional[Path], split: str) -> Dict[str, Dict[str, str]]:
    """Load only a translation file belonging to the selected split."""

    if dataset_root is None:
        return {}
    path = dataset_root / split / (split + "_instructions_zh.json")
    data = _read_json(path)
    episodes = data.get("episodes", []) if isinstance(data, dict) else data
    out: Dict[str, Dict[str, str]] = {}
    for item in episodes if isinstance(episodes, list) else []:
        if isinstance(item, dict) and item.get("episode_id") is not None:
            out[str(item["episode_id"])] = {
                "instruction": str(item.get("instruction", "") or ""),
                "instruction_zh": str(item.get("instruction_zh", "") or ""),
            }
    return out


__all__ = [
    "find_dataset_root",
    "load_episode_records",
    "load_gt_records",
    "load_translations",
]
