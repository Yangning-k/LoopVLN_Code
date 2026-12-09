"""Typed configuration, YAML overlays, and deterministic configuration hashes."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


@dataclass
class System2Config:
    """The frozen reasoning model behind an OpenAI-compatible Chat Completions endpoint."""

    model: str = "YOUR_S2_MODEL_ID"
    api_key_env: str = "OPENAI_API_KEY"
    base_url_env: str = "OPENAI_BASE_URL"
    # Routine decisions; planning and recovery decisions reason at reasoning_effort, at most max_reasoning_calls
    # times per episode.
    routine_effort: str = "medium"
    routine_max_tokens: int = 16384
    reasoning_effort: str = "medium"
    reasoning_max_tokens: int = 16384
    reasoning_timeout_seconds: float = 300.0
    max_reasoning_calls: int = 12
    # How the endpoint is told to reason: effort | enable_thinking | model_suffix.
    reasoning_switch: str = "effort"
    reasoning_model_suffix: str = "-thinking"
    request_timeout_seconds: float = 120.0
    transport_retries: int = 2
    retry_backoff_seconds: float = 2.0
    # pixels, or norm1000 for models that answer image coordinates on a 0-1000 grid.
    pixel_frame: str = "pixels"
    # none, or episode: one prompt-cache key per episode.
    prompt_cache_key: str = "none"


@dataclass
class System1Config:
    """The System 1 policy service (``python -m loopvln.system1.service``)."""

    model: str = "Qwen/Qwen3.5-4B"
    base_url: str = "http://127.0.0.1:8000/v1"
    api_key_env: str = "LOOPVLN_S1_API_KEY"
    base_url_env: str = "LOOPVLN_S1_BASE_URL"


@dataclass
class HarnessConfig:
    """Tool budgets and route-memory thresholds (paper Tables A1 and A2)."""

    max_decisions: int = 200
    advance_max_steps: int = 48
    climb: bool = True
    climb_max_steps: int = 16
    backtrack_max_steps: int = 60
    backtrack_max_m: float = 12.0
    route_loop_min_walk_m: float = 4.0
    route_max_interrupts: int = 3
    opening_max_returns: int = 2
    opening_min_steps_left: int = 150
    opening_return_max_steps: int = 160
    opening_stuck_decisions: int = 4
    opening_walk_m: float = 20.0
    survey_reuse_radius_m: float = 0.5


@dataclass
class EnvironmentConfig:
    name: str = "habitat"
    base_config: str = "loopvln/simulation/config/r2r.yaml"
    split: str = "val_unseen"
    data_path: Optional[str] = None
    max_episode_steps: int = 500
    # None keeps the task config: sliding along obstacles and the chassis radius.
    allow_sliding: Optional[bool] = None
    agent_radius: Optional[float] = None


@dataclass
class RuntimeConfig:
    seed: int = 0
    workers: int = 1
    simulator_gpu_ids: List[int] = field(default_factory=lambda: [0])


@dataclass
class LoggingConfig:
    output_root: str = "outputs"


@dataclass
class ExperimentConfig:
    dataset: str = "r2r"
    system2: System2Config = field(default_factory=System2Config)
    system1: System1Config = field(default_factory=System1Config)
    harness: HarnessConfig = field(default_factory=HarnessConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def validate(self) -> None:
        if not self.dataset:
            raise ValueError("dataset must be non-empty")
        if self.environment.name != "habitat":
            raise ValueError("invalid environment.name: %s" % self.environment.name)
        if self.environment.max_episode_steps <= 0:
            raise ValueError("environment.max_episode_steps must be positive")
        s2 = self.system2
        if s2.reasoning_switch not in {"effort", "enable_thinking", "model_suffix"}:
            raise ValueError("invalid system2.reasoning_switch: %s" % s2.reasoning_switch)
        if s2.pixel_frame not in {"pixels", "norm1000"}:
            raise ValueError("invalid system2.pixel_frame: %s" % s2.pixel_frame)
        if s2.prompt_cache_key not in {"none", "episode"}:
            raise ValueError("invalid system2.prompt_cache_key: %s" % s2.prompt_cache_key)
        if min(s2.routine_max_tokens, s2.reasoning_max_tokens, s2.reasoning_timeout_seconds, s2.request_timeout_seconds) <= 0:
            raise ValueError("system2 token and time limits must be positive")
        if s2.max_reasoning_calls < 0 or s2.transport_retries < 0 or s2.retry_backoff_seconds < 0:
            raise ValueError("system2 reasoning calls, retries and backoff must not be negative")
        harness = self.harness
        if min(harness.max_decisions, harness.advance_max_steps, harness.backtrack_max_steps, harness.opening_return_max_steps) <= 0:
            raise ValueError("harness decision and step budgets must be positive")
        if harness.climb_max_steps < 0 or harness.route_max_interrupts < 0 or harness.opening_max_returns < 0:
            raise ValueError("harness climb steps, interrupts and opening returns must not be negative")
        if harness.backtrack_max_m <= 0 or harness.route_loop_min_walk_m <= 0 or harness.opening_walk_m <= 0:
            raise ValueError("harness route distances must be positive")
        if harness.opening_stuck_decisions < 2 or harness.opening_min_steps_left < 0 or harness.survey_reuse_radius_m < 0:
            raise ValueError("harness opening limits out of range")
        if self.runtime.workers <= 0:
            raise ValueError("runtime.workers must be positive")
        if not isinstance(self.runtime.simulator_gpu_ids, list) or any(
            not isinstance(item, int) or isinstance(item, bool) or item < 0 for item in self.runtime.simulator_gpu_ids
        ):
            raise ValueError("runtime.simulator_gpu_ids must be a list of non-negative integers")


def _yaml_load(path: str) -> Dict[str, Any]:
    import yaml
    with open(path, "r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle) or {}
    if not isinstance(value, dict):
        raise ValueError("config root must be a mapping: %s" % path)
    return value


def _deep_merge(base: Dict[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _deep_merge(dict(result[key]), value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _reject_unknown(data: Mapping[str, Any], allowed: Iterable[str], path: str = "") -> None:
    unknown = set(data) - set(allowed)
    if unknown:
        raise ValueError("unknown config key(s) at %s: %s" % (path or "<root>", ", ".join(sorted(unknown))))


def _make(cls: Any, data: Optional[Mapping[str, Any]], path: str) -> Any:
    data = dict(data or {})
    _reject_unknown(data, cls.__dataclass_fields__, path)
    return cls(**data)


def config_from_dict(data: Mapping[str, Any]) -> ExperimentConfig:
    _reject_unknown(data, ExperimentConfig.__dataclass_fields__)
    config = ExperimentConfig(
        dataset=str(data.get("dataset", "r2r")),
        system2=_make(System2Config, data.get("system2"), "system2"),
        system1=_make(System1Config, data.get("system1"), "system1"),
        harness=_make(HarnessConfig, data.get("harness"), "harness"),
        environment=_make(EnvironmentConfig, data.get("environment"), "environment"),
        runtime=_make(RuntimeConfig, data.get("runtime"), "runtime"),
        logging=_make(LoggingConfig, data.get("logging"), "logging"),
    )
    config.validate()
    return config


def _set_dotted(data: Dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    current = data
    for part in parts[:-1]:
        if part not in current or not isinstance(current[part], dict):
            current[part] = {}
        current = current[part]
    current[parts[-1]] = value


def load_config(paths: Sequence[str], overrides: Optional[Mapping[str, Any]] = None) -> ExperimentConfig:
    """Merge the YAML files in order (later files override earlier ones), then dotted ``overrides``."""
    data: Dict[str, Any] = {}
    for path in paths:
        data = _deep_merge(data, _yaml_load(path))
    for key, value in (overrides or {}).items():
        _set_dotted(data, key, value)
    return config_from_dict(data)


def config_dict(config: ExperimentConfig) -> Dict[str, Any]:
    return asdict(config)


def config_hash(config: ExperimentConfig) -> str:
    payload = json.dumps(config_dict(config), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
