"""Navigation state shared by the harness, the environments and the model clients.

Runtime observations may carry numpy arrays in ``rgb`` and ``depth``; artifact
writers serialise references and metadata instead of embedding the arrays.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class SpatialRelation(str, Enum):
    NEAR = "near"
    BESIDE = "beside"
    INSIDE = "inside"
    BEYOND = "beyond"
    BEFORE = "before"
    AT_END = "at_end"
    FACING = "facing"


@dataclass
class Pose2D:
    x: float = 0.0
    z: float = 0.0
    yaw: float = 0.0


def view_heading_deg(view: Any, pose: Optional[Pose2D]) -> Optional[float]:
    """Heading of a retained view relative to ``pose``, left positive, in [-180, 180).

    Scan-time ``relative_heading_deg`` is only a fallback: the body may have turned since the scan.
    """
    view_pose = getattr(view, "pose", None)
    if view_pose is not None and pose is not None:
        return (math.degrees(view_pose.yaw - pose.yaw) + 180.0) % 360.0 - 180.0
    heading = (getattr(view, "metadata", None) or {}).get("relative_heading_deg")
    return None if heading is None else (float(heading) + 180.0) % 360.0 - 180.0


@dataclass
class Observation:
    step: int
    rgb: Any = None
    depth: Any = None
    pose: Optional[Pose2D] = None
    assets: Dict[str, str] = field(default_factory=dict)
    view_observations: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ActionCall:
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Decision:
    """One System 2 tool call: the tool and its arguments with S2's reported progress."""

    action: ActionCall
    reason: str = ""
    task_progress: str = ""
    progress_stage: str = "navigation"
    visual_evidence: List[str] = field(default_factory=list)
    source: str = "system2"
    raw_response: Optional[str] = None
    validation_errors: List[str] = field(default_factory=list)


@dataclass
class ExecutionStep:
    index: int
    action: ActionCall
    observation_before: Optional[Observation] = None
    observation_after: Optional[Observation] = None
    collided: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutionSegment:
    segment_id: str
    action: ActionCall
    steps: List[ExecutionStep] = field(default_factory=list)
    termination: str = "unknown"
    success: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SegmentOutcome:
    """What the body did in one segment, measured from odometry."""

    termination: str
    success: bool
    displacement: Optional[float] = None
    yaw_change: Optional[float] = None
    collision_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TerminalContract:
    """S2's stopping condition for the whole instruction, recorded at the first decision."""

    final_instruction_clause: str = ""
    preceding_milestone: str = ""
    terminal_anchors: List[str] = field(default_factory=list)
    spatial_relation: SpatialRelation = SpatialRelation.NEAR
    disambiguators: List[str] = field(default_factory=list)
    completion_predicate: str = ""


@dataclass
class EpisodeState:
    episode_id: str
    instruction: str
    decision_count: int = 0
    segment_count: int = 0
    environment_step: int = 0
    done: bool = False
    last_observation: Optional[Observation] = None
    last_segment: Optional[ExecutionSegment] = None
    last_outcome: Optional[SegmentOutcome] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Event:
    event_type: str
    component: str
    payload: Dict[str, Any] = field(default_factory=dict)
    run_id: str = ""
    episode_id: Optional[str] = None
    attempt_id: Optional[str] = None
    decision_id: Optional[str] = None
    segment_id: Optional[str] = None
    step_id: Optional[int] = None
    schema_version: int = 1
    event_id: Optional[str] = None
    sequence: Optional[int] = None
    timestamp_utc: Optional[str] = None
    elapsed_seconds: Optional[float] = None
