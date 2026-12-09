"""Episode metrics from the simulator's measurements after the episode ends.

The online loop never consults this module. Habitat's episode info is renamed to the metric names used for
R2R-CE and RxR-CE; unavailable values stay ``None``.
"""

from __future__ import annotations

from typing import Any, Dict


def _first(metrics: Dict[str, Any], *names: str) -> Any:
    for name in names:
        if name in metrics and metrics[name] is not None:
            return metrics[name]
    return None


def episode_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
    source = dict(metrics or {})
    return {
        "SR": _first(source, "success"),
        "SPL": _first(source, "spl"),
        "NE": _first(source, "distance_to_goal"),
        "oracle_success": _first(source, "oracle_success"),
        "path_length": _first(source, "path_length", "steps_taken"),
        "NDTW": _first(source, "ndtw"),
        "SDTW": _first(source, "sdtw"),
        "environment_steps": _first(source, "steps_taken"),
        "backend_metrics": {key: _compact(value) for key, value in source.items()},
    }


def _compact(value: Any) -> Any:
    if isinstance(value, (int, float, bool, str)) or value is None:
        return value
    try:
        length = len(value)
    except TypeError:
        return repr(value)[:200]
    if length <= 8:
        return value
    return {"__truncated__": True, "length": length, "head": list(value)[:4]}
