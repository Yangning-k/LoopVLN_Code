"""Pipeline trace of one attempt for the viewer (System 2 decisions, System 1 chunks, harness events).

Only the run's logs are read: events.jsonl, trajectory.csv, decisions/*.json and summary.json. Every environment
step is attributed to the component that produced it:

* ``bootstrap``   - the harness's opening 360-degree scan;
* ``survey``      - the harness executing an S2 SURVEY (scan in place);
* ``s1``          - System 1 walking an S2 ADVANCE sub-instruction, one model call per action chunk;
* ``s1_approach`` - System 1 walking the final clause after an S2 ARRIVE with a pixel;
* ``backtrack``   - the harness retracing the walked path for BACKTRACK (including returns to the start for another
                    opening reading);
* ``climb``       - the harness's stair routine for an S2 CLIMB;
* ``frontier``    - the harness's fallback move (turn to the most open view, walk to a floor point);
* ``stall``       - the stall safeguard's 90-degree turn after several decisions without a step;
* ``stop``        - the episode's STOP (after ARRIVE, or at the step or decision limit).
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


_STEP_KINDS = {
    "SURVEY": "survey",
    "BACKTRACK": "backtrack",
    "CLIMB": "climb",
    "FRONTIER": "frontier",
    "ADVANCE": "s1",
    "ARRIVE": "s1_approach",
}
_PLACE_RE = re.compile(r"^YOU ARE AT (P\d+)", re.M)
_VIEW_RE = re.compile(r"([\w-]+) = ([^;]+)")
_SPAN_EVENTS = ("backtrack", "stair_climb", "arrive_approach")


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _read_events(path: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for line in lines:
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            out.append(item)
    return out


def _read_rows(path: Path) -> List[Dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    except (OSError, csv.Error):
        return []


def _json_field(value: Any) -> Dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return dict(value) if isinstance(value, dict) else {}


def _int(value: Any, default: Optional[int] = None) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number else None


def prompt_context(prompt: str) -> str:
    """The per-decision part of an S2 prompt: everything the harness writes after the fixed rules."""
    index = prompt.rfind("\nINSTRUCTION:")
    return prompt[index + 1:] if index >= 0 else ""


def _image_labels(context: str) -> Dict[str, str]:
    for line in context.splitlines():
        if line.startswith("IMAGES:"):
            return {m.group(1): m.group(2).strip() for m in _VIEW_RE.finditer(line[len("IMAGES:"):])}
    return {}


def _parse_raw(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    text = str(raw or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        value = json.loads(text[start:end + 1])
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _decision_images(attempt: Path, record: Mapping[str, Any], labels: Mapping[str, str]) -> List[Dict[str, str]]:
    call = record.get("vlm_call") if isinstance(record.get("vlm_call"), dict) else {}
    observation = record.get("observation_assets") if isinstance(record.get("observation_assets"), dict) else {}
    images: List[Dict[str, str]] = []
    for view_id in call.get("attached_view_ids") or ["current"]:
        view_id = str(view_id)
        if view_id == "current":
            asset = str(observation.get("rgb") or "")
        else:
            asset = "assets/%s/rgb.png" % view_id
        if asset and (attempt / asset).is_file():
            images.append({"view_id": view_id, "asset": asset, "label": labels.get(view_id, "current view" if view_id == "current" else "")})
    for asset in call.get("attached_memory_assets") or []:
        if (attempt / str(asset)).is_file():
            images.append({"view_id": "memory", "asset": str(asset), "label": "memory panorama (an earlier pose)"})
    return images


def _s2_decisions(attempt: Path, events: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    by_event = {
        str(e.get("decision_id")): e for e in events if e.get("event_type") == "s2_decision" and e.get("decision_id")
    }
    records: Dict[str, Dict[str, Any]] = {}
    for path in sorted((attempt / "decisions").glob("*.json")):
        record = _read_json(path, {})
        if isinstance(record, dict):
            records[path.stem] = record
    ids = sorted(set(by_event) | {key for key in records if key.startswith("s2-")})
    out: List[Dict[str, Any]] = []
    for number, decision_id in enumerate(ids, start=1):
        record = records.get(decision_id, {})
        event = by_event.get(decision_id, {})
        payload = event.get("payload") or {}
        decision = record.get("decision") if isinstance(record.get("decision"), dict) else payload
        call = record.get("vlm_call") if isinstance(record.get("vlm_call"), dict) else {}
        raw = _parse_raw(record.get("raw_response") or call.get("raw"))
        context = prompt_context(str(record.get("prompt") or call.get("prompt") or ""))
        action = dict(decision.get("action") or payload.get("action") or {})
        arguments = dict(action.get("arguments") or {})
        place = _PLACE_RE.search(context)
        usage = call.get("usage") if isinstance(call.get("usage"), dict) else {}
        out.append({
            "decision_id": decision_id,
            "number": number,
            "step": _int(payload.get("step")),
            "action": {"name": str(action.get("name") or ""), "arguments": arguments},
            "reason": str(decision.get("reason") or ""),
            "visual_evidence": list(decision.get("visual_evidence") or raw.get("visual_evidence") or []),
            "task_progress": str(decision.get("task_progress") or ""),
            "current_step": raw.get("current_step"),
            "progress_stage": str(decision.get("progress_stage") or ""),
            "terminal_contract": raw.get("terminal_contract") if isinstance(raw.get("terminal_contract"), dict) else None,
            "opening_readings": raw.get("opening_readings") if isinstance(raw.get("opening_readings"), list) else None,
            "validation_errors": list(decision.get("validation_errors") or []),
            "source": str(decision.get("source") or ""),
            "eval_distance_to_goal": _float(payload.get("eval_distance_to_goal")),
            "model": str(call.get("response_model") or call.get("model") or ""),
            "latency_seconds": _float(call.get("latency_seconds")),
            "input_tokens": _int(usage.get("input_tokens")),
            "output_tokens": _int(usage.get("output_tokens")),
            "decision_class": str(call.get("decision_class") or ""),
            "images": _decision_images(attempt, record, _image_labels(context)),
            "context": context,
            "place": place.group(1) if place else None,
            "has_record": bool(record),
        })
    out.sort(key=lambda d: (d["step"] if d["step"] is not None else 10 ** 9, d["decision_id"]))
    for number, item in enumerate(out, start=1):
        item["number"] = number
    return out


def _governing(decisions: Sequence[Mapping[str, Any]], step: int) -> Optional[Mapping[str, Any]]:
    current = None
    for decision in decisions:
        if decision.get("step") is not None and int(decision["step"]) <= step:
            current = decision
    return current


def _harness_event(event: Mapping[str, Any], step: Optional[int], decision_id: Optional[str]) -> Optional[Dict[str, Any]]:
    kind = str(event.get("event_type") or "")
    p = event.get("payload") or {}
    item: Dict[str, Any] = {"type": kind, "step": step, "end": None, "decision_id": decision_id, "payload": p}
    if kind == "opening_readings":
        item["title"] = "Opening readings recorded"
        item["text"] = "S2 listed %s readings of the opening; the harness keeps O2/O3 on the route card as START:O2/O3 targets." % p.get("listed", len(p.get("readings") or []))
    elif kind == "execution_report":
        item["title"] = "System 1 walk ended: %s" % p.get("reason")
        item["text"] = "%.1f m walked in %s steps, %s S1 calls" % (_float(p.get("travelled_m")) or 0.0, p.get("steps"), p.get("s1_calls"))
    elif kind == "route_interrupt":
        reason = p.get("reason")
        item["title"] = "Harness interrupted System 1 (%s)" % reason
        if reason == "loop":
            item["text"] = "Back at P%s, already visited at step %s; %.1f m walked since." % (p.get("pid"), p.get("previous_step"), _float(p.get("walked_since_m")) or 0.0)
        else:
            item["text"] = "Walked into P%s of an abandoned branch (left for P%s)." % (p.get("pid"), p.get("branch_from"))
    elif kind == "opening_doubt":
        why = p.get("why")
        item["title"] = "OPENING CHECK reminder to S2 (%s)" % why
        item["text"] = (
            "Current instruction step unchanged for %s decisions; %s m walked on %s." % (p.get("same_step_decisions"), p.get("walked_m"), p.get("reading"))
            if why == "stuck" else "%s m walked on %s since leaving the start." % (p.get("walked_m"), p.get("reading"))
        )
    elif kind == "backtrack":
        item["title"] = "BACKTRACK -> %s" % p.get("kind")
        item["text"] = "%s, %.1f m in %s steps over %s segments" % ("reached" if p.get("reached") else "NOT reached", _float(p.get("moved_m")) or 0.0, p.get("steps"), p.get("segments"))
    elif kind == "opening_switch":
        switch = p.get("switch") or {}
        item["title"] = "Back at the start: opening %s -> %s" % (switch.get("from", "O1"), p.get("reading"))
        item["text"] = "%.1f m driven back; %s places of the old reading marked abandoned." % (_float(p.get("moved_m")) or 0.0, switch.get("abandoned_places", "?"))
    elif kind == "survey_cache_hit":
        item["title"] = "SURVEY served from cache"
        item["text"] = "%s was taken %.2f m away; no new scan." % (p.get("scan_id"), _float(p.get("distance_m")) or 0.0)
    elif kind == "stair_climb":
        item["title"] = "CLIMB"
        item["text"] = "%s steps, %s turns, %.1f m (%s)" % (p.get("steps"), p.get("turns"), _float(p.get("moved_m")) or 0.0, p.get("reason"))
    elif kind == "frontier_move":
        item["title"] = "FRONTIER move"
        item["text"] = "%s, %.1f m (%s)" % (p.get("view_id"), _float(p.get("moved_m")) or 0.0, p.get("reason"))
    elif kind == "stall_break":
        item["title"] = "Stall safeguard: %s" % p.get("action")
        item["text"] = "escape %s; no step for several decisions" % p.get("escape")
    elif kind == "arrive_approach":
        item["title"] = "ARRIVE approach by System 1"
        item["text"] = "%s steps, %.1f m, %s calls (%s)" % (p.get("steps"), _float(p.get("travelled")) or 0.0, p.get("calls"), p.get("reason"))
    elif kind == "arrive":
        item["title"] = "ARRIVE: the robot stops"
        item["text"] = "S2 committed the stop"
    elif kind == "budget_stop":
        item["title"] = {"stalled": "Stall safeguard: stop in place", "decision_cap": "Decision limit: stop in place"}.get(
            p.get("reason"), "Step limit: stop in place")
        item["text"] = "the harness ends the episode where the robot stands"
    elif kind == "s2_retry":
        item["title"] = "S2 retried (%s)" % p.get("kind")
        item["text"] = "first answer %s was not executable" % p.get("first_action")
    elif kind == "execution_failure":
        item["title"] = "Execution failure: %s" % p.get("action")
        item["text"] = str((p.get("metadata") or {}).get("reason") or p.get("termination") or "")
    elif kind == "s1_error":
        item["title"] = kind.replace("_", " ")
        item["text"] = str(p.get("error") or "")[:300]
    else:
        return None
    return item


def build_trace(attempt: Path, episode_id: str) -> Dict[str, Any]:
    events = _read_events(attempt / "events.jsonl")
    rows = _read_rows(attempt / "trajectory.csv")
    summary = _read_json(attempt / "summary.json", {}) or {}
    status = _read_json(attempt / "status.json", {}) or {}
    decisions = _s2_decisions(attempt, events)
    decision_by_id = {d["decision_id"]: d for d in decisions}


    s1_calls: List[Dict[str, Any]] = []
    for event in events:
        if event.get("event_type") != "s1_chunk":
            continue
        p = event.get("payload") or {}
        step = _int(p.get("step"), 0) or 0
        owner = _governing(decisions, step)
        args = (owner or {}).get("action", {}).get("arguments", {}) if owner else {}
        issue_view = str(args.get("view_id") or "current")
        issue_asset = None
        if owner:
            issue_asset = next((img["asset"] for img in owner["images"] if img["view_id"] == issue_view), None)
        s1_calls.append({
            "index": len(s1_calls),
            "step": step,
            "text": str(p.get("text") or ""),
            "reply": str(p.get("reply") or ""),
            "actions": list(p.get("actions") or []),
            "anchor": p.get("anchor"),
            "decision_id": owner["decision_id"] if owner else None,
            "approach": bool(owner and owner["action"]["name"] == "ARRIVE"),
            "issue_view": issue_view,
            "issue_asset": issue_asset,
            "executed": 0,
        })


    cap = next((e.get("payload") or {} for e in events if e.get("event_type") == "budget_stop"), None)
    steps: List[Dict[str, Any]] = []
    call_cursor = 0
    for index, row in enumerate(rows):
        before = _int(row.get("environment_step_before"), index) or index
        action = str(row.get("action") or "")
        decision_id = str(row.get("decision_id") or "")
        segment = str(row.get("segment_id") or "")
        decision = decision_by_id.get(decision_id)
        call_index = None
        if decision_id == "bootstrap" or segment.startswith("bootstrap"):
            kind = "bootstrap"
        elif action == "STOP":
            kind = "stop"
        else:
            kind = _STEP_KINDS.get(decision["action"]["name"], "other") if decision else "other"
        if kind in ("s1", "s1_approach"):
            while call_cursor + 1 < len(s1_calls) and s1_calls[call_cursor + 1]["step"] <= before:
                call_cursor += 1
            if s1_calls and s1_calls[call_cursor]["step"] <= before and s1_calls[call_cursor]["decision_id"] == decision_id:
                call_index = call_cursor
                s1_calls[call_cursor]["executed"] += 1
        pose = _json_field(row.get("pose_after"))
        steps.append({
            "k": index + 1,
            "action": action,
            "kind": kind,
            "decision_id": decision_id or None,
            "s1_call": call_index,
            "collided": str(row.get("collided")) == "True",
            "pose": [_float(pose.get("x")), _float(pose.get("z")), _float(pose.get("yaw"))],
        })


    for event in events:
        p = event.get("payload") or {}
        if event.get("event_type") != "stall_break" or p.get("action") != "turn":
            continue
        k = (_int(p.get("step"), -1) or 0) + 1
        for row in steps[k - 1:k + 2]:
            if row["action"] == "TURN_LEFT" and row["kind"] != "stop":
                row["kind"] = "stall"


    harness: List[Dict[str, Any]] = []
    walks: List[Dict[str, Any]] = []
    last_decision_step: Optional[int] = None
    last_decision_id: Optional[str] = None
    for event in events:
        kind = event.get("event_type")
        p = event.get("payload") or {}
        if kind == "s2_decision":
            last_decision_step = _int(p.get("step"))
            last_decision_id = str(event.get("decision_id") or "") or None
            continue
        if kind in ("s1_chunk", "episode_started", "episode_finished"):
            continue
        step = _int(p.get("step"))
        if step is None and kind == "opening_readings":
            step = decisions[0]["step"] if decisions else None
        if step is None:
            step = last_decision_step
        item = _harness_event(event, step, str(event.get("decision_id") or last_decision_id or "") or None)
        if item is None:
            continue
        if kind in _SPAN_EVENTS and step is not None and _int(p.get("steps")):
            item["end"] = step + int(p.get("steps"))
        if kind == "opening_switch":
            moved = _int(p.get("steps"))
            item["end"] = step + moved if (step is not None and moved) else None
        if kind == "execution_report":
            started = _int(p.get("step"), 0) - _int(p.get("steps"), 0) if p.get("steps") is not None else None
            walks.append({
                "decision_id": last_decision_id,
                "start": started,
                "end": _int(p.get("step")),
                "reason": p.get("reason"),
                "travelled_m": _float(p.get("travelled_m")),
                "s1_calls": p.get("s1_calls"),
                "steps": p.get("steps"),
                "landmark": p.get("landmark"),
                "eval_distance_start": _float(p.get("eval_distance_start")),
                "eval_distance_end": _float(p.get("eval_distance_end")),
            })
        harness.append(item)


    def spans(kind: str) -> List[Tuple[int, int, Optional[str]]]:
        out: List[Tuple[int, int, Optional[str]]] = []
        for step in steps:
            if step["kind"] != kind:
                continue
            if out and out[-1][1] == step["k"] - 1 and out[-1][2] == step["decision_id"]:
                out[-1] = (out[-1][0], step["k"], out[-1][2])
            else:
                out.append((step["k"] - 1, step["k"], step["decision_id"]))
        return out

    for start, end, decision_id in spans("bootstrap"):
        harness.append({"type": "bootstrap_scan", "step": start, "end": end, "decision_id": None, "payload": {},
                        "title": "Bootstrap 360-degree scan", "text": "%d turns of 30 degrees; the views go to S2's first decision." % (end - start)})
    frontier = spans("frontier")
    for item in harness:
        if item["type"] == "frontier_move":
            match = next((span for span in frontier if span[2] == item["decision_id"]), None)
            if match:
                item["step"], item["end"] = match[0], match[1]
        elif item["type"] == "stall_break":
            stall = next((span for span in spans("stall") if span[0] == item["step"]), None)
            if stall:
                item["end"] = stall[1]
    for start, end, decision_id in spans("survey"):
        harness.append({"type": "survey_scan", "step": start, "end": end, "decision_id": decision_id, "payload": {},
                        "title": "SURVEY scan for S2", "text": "%d turns in place; four views go to the next S2 decision." % (end - start)})

    harness.sort(key=lambda h: (h["step"] if h["step"] is not None else -1, 0 if h["type"] in ("execution_report", "route_interrupt") else 1))

    started = next((e for e in events if e.get("event_type") == "episode_started"), {})
    finished = next((e for e in events if e.get("event_type") == "episode_finished"), {})
    finished_payload = finished.get("payload") or {}
    metrics = summary.get("metrics") or {}
    first = decisions[0] if decisions else {}
    readings_event = next((e.get("payload") or {} for e in events if e.get("event_type") == "opening_readings"), {})
    readings = []
    for index, reading in enumerate(readings_event.get("readings") or first.get("opening_readings") or [], start=1):
        readings.append({
            "id": "O%d" % index,
            "reading": reading.get("reading"),
            "next": reading.get("next"),
            "view_id": reading.get("view_id"),
            "x": reading.get("x"),
            "y": reading.get("y"),
            "yaw": _float(reading.get("yaw")),
        })
    elapsed = _float(finished.get("elapsed_seconds"))
    s2_latency = sum(d["latency_seconds"] or 0.0 for d in decisions)
    return {
        "episode_id": str(episode_id),
        "attempt_id": attempt.name,
        "instruction": str((started.get("payload") or {}).get("instruction") or ""),
        "status": status.get("status") or summary.get("status"),
        "outcome": {
            "success": _float(metrics.get("SR")),
            "spl": _float(metrics.get("SPL")),
            "ne": _float(metrics.get("NE")),
            "oracle_success": _float(metrics.get("oracle_success")),
            "ndtw": _float(metrics.get("NDTW")),
            "path_length": _float(metrics.get("path_length")),
            "steps": len(rows),
            "s2_calls": finished_payload.get("total_system2_calls", len(decisions)),
            "s1_calls": finished_payload.get("s1_calls", len(s1_calls)),
            "budget_stop": cap,
            "elapsed_seconds": elapsed,
            "s2_latency_seconds": round(s2_latency, 2),
        },
        "route": finished_payload.get("route") or {},
        "terminal_contract": first.get("terminal_contract"),
        "opening_readings": readings,
        "decisions": decisions,
        "s1_calls": s1_calls,
        "walks": walks,
        "harness": harness,
        "steps": steps,
    }


def episode_digest(attempt: Path, episode_id: str) -> Dict[str, Any]:
    """Small per-episode row for the episode list: outcome and which mechanisms fired."""
    summary = _read_json(attempt / "summary.json", {}) or {}
    metrics = summary.get("metrics") or {}
    counts: Dict[str, int] = {}
    instruction = ""
    s2_actions: Dict[str, int] = {}
    for event in _read_events(attempt / "events.jsonl"):
        kind = str(event.get("event_type") or "")
        if kind == "budget_stop" and (event.get("payload") or {}).get("reason") == "stalled":
            kind = "stall_stop"
        counts[kind] = counts.get(kind, 0) + 1
        if kind == "episode_started":
            instruction = str((event.get("payload") or {}).get("instruction") or "")
        elif kind == "s2_decision":
            name = str(((event.get("payload") or {}).get("action") or {}).get("name") or "")
            s2_actions[name] = s2_actions.get(name, 0) + 1
    return {
        "episode_id": str(episode_id),
        "attempt_id": attempt.name,
        "instruction": instruction,
        "success": _float(metrics.get("SR")),
        "spl": _float(metrics.get("SPL")),
        "ne": _float(metrics.get("NE")),
        "oracle_success": _float(metrics.get("oracle_success")),
        "steps": _int(summary.get("environment_steps")),
        "s2_calls": _int(summary.get("total_system2_calls"), counts.get("s2_decision", 0)),
        "s1_calls": counts.get("s1_chunk", 0),
        "s2_actions": s2_actions,
        "mechanisms": {
            "opening_switch": counts.get("opening_switch", 0),
            "opening_doubt": counts.get("opening_doubt", 0),
            "backtrack": counts.get("backtrack", 0),
            "interrupt": counts.get("route_interrupt", 0),
            "climb": counts.get("stair_climb", 0),
            "frontier": counts.get("frontier_move", 0),
            "stall": counts.get("stall_break", 0),
            "cache_hit": counts.get("survey_cache_hit", 0),
            "budget_stop": counts.get("budget_stop", 0),
            "retry": counts.get("s2_retry", 0),
        },
        "status": summary.get("status"),
    }


__all__ = ["build_trace", "episode_digest", "prompt_context"]
