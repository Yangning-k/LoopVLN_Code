"""Decoupled route memory: odometry-measured movement kept apart from S2's reported progress.

Tracks visited places, abandoned branches, progress anchors, destination sightings,
and alternative readings of the opening instruction. System 2 selects the next tool;
route interrupts return control when System 1 revisits a loop or enters an abandoned branch."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

XZ = Tuple[float, float]

PLACE_RADIUS_M = 1.0
NODE_SPACING_M = 1.5
LOOP_MIN_WALK_M = 4.0
MAX_ROUTE_LINES = 8

_STOP_WORDS = {"the", "a", "an", "of", "to", "on", "in", "at", "near", "by", "with", "and", "toward", "towards", "into",
               "through", "room", "area", "side", "end", "front", "top", "bottom", "left", "right"}


_NEGATION = re.compile(r"\b(no|not|neither|nor|none|without|cannot|can't|isn't|aren't|absent|missing)\b", re.IGNORECASE)
SIGHTING_STAGES = ("final_approach", "complete")


def words(value: Any) -> set:
    return set(re.findall(r"[a-z0-9]+", str(value or "").lower())) - _STOP_WORDS


def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text or "").split())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut + " ..."


def _distance(a: XZ, b: XZ) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


@dataclass
class Visit:
    step: int
    walked_m: float
    expected: bool = False


@dataclass
class RoutePlace:
    pid: int
    xz: XZ
    floor: int
    visits: List[Visit] = field(default_factory=list)
    start: bool = False

    @property
    def name(self) -> str:
        return "P%d" % self.pid


class RouteMemory:
    def __init__(self, radius_m: float = PLACE_RADIUS_M, spacing_m: float = NODE_SPACING_M,
                 loop_min_walk_m: float = LOOP_MIN_WALK_M, max_interrupts: int = 3) -> None:
        self.radius_m = float(radius_m)
        self.spacing_m = float(spacing_m)
        self.loop_min_walk_m = float(loop_min_walk_m)
        self.max_interrupts = int(max_interrupts)
        self.places: List[RoutePlace] = []
        self.walked_m = 0.0
        self.floor = 0
        self.current: Optional[RoutePlace] = None
        self.last_place: Optional[RoutePlace] = None
        self.last_xz: Optional[XZ] = None
        self.entries: List[str] = []
        self.anchors: List[Dict[str, Any]] = []
        self.sightings: List[Dict[str, Any]] = []
        self.abandoned: List[Dict[str, Any]] = []
        self.interrupts: List[Dict[str, Any]] = []
        self.backtracks: List[Dict[str, Any]] = []
        self._last_interrupt_walked = -1e9
        self._walk: Optional[Dict[str, Any]] = None
        self._last_walk: Optional[Dict[str, Any]] = None
        self._last_step_label: Optional[int] = None
        self._entered_now: Optional[RoutePlace] = None

        self.openings: List[Dict[str, Any]] = []
        self.opening_switches: List[Dict[str, Any]] = []
        self.opening_doubts: List[Dict[str, Any]] = []
        self._reading_walked_start = 0.0
        self._reading_advanced = False
        self._same_step = 0
        self._same_step_label: Optional[int] = None
        self._doubted: set = set()


    def _nearest(self, xz: XZ) -> Tuple[Optional[RoutePlace], float]:
        best, best_d = None, float("inf")
        for place in self.places:
            if place.floor != self.floor:
                continue
            d = _distance(place.xz, xz)
            if d < best_d:
                best, best_d = place, d
        return best, best_d

    def _enter(self, place: RoutePlace, step: int, expected: bool) -> RoutePlace:
        place.visits.append(Visit(int(step), self.walked_m, expected))
        self.current = self.last_place = self._entered_now = place
        return place

    def _new_place(self, xz: XZ, step: int, expected: bool, start: bool = False) -> RoutePlace:
        place = RoutePlace(len(self.places) + 1, (float(xz[0]), float(xz[1])), self.floor, start=start)
        self.places.append(place)
        return self._enter(place, step, expected)

    def note_position(self, xz: Optional[XZ], step: int, expected: bool = False) -> Optional[RoutePlace]:
        """Advance the odometer; returns the place entered by this move, if any."""
        self._entered_now = None
        if xz is None:
            return None
        xz = (float(xz[0]), float(xz[1]))
        if self.last_xz is not None:
            self.walked_m += _distance(self.last_xz, xz)
        self.last_xz = xz
        if not self.places:
            return self._new_place(xz, step, expected, start=True)
        if self.current is not None and _distance(self.current.xz, xz) <= self.radius_m:
            return None
        place, distance = self._nearest(xz)
        if place is not None and distance <= self.radius_m:
            return self._enter(place, step, expected)
        if self.last_place is None or self.last_place.floor != self.floor or _distance(self.last_place.xz, xz) >= self.spacing_m:
            return self._new_place(xz, step, expected)
        self.current = None
        return None

    def note_floor_change(self) -> None:
        """A CLIMB that moved: places on the old floor are never matched again."""
        self.floor += 1
        self.current = self.last_place = None

    def here(self, xz: Optional[XZ]) -> Optional[RoutePlace]:
        if xz is None:
            return None
        place, distance = self._nearest(xz)
        return place if place is not None and distance <= self.radius_m else None

    def _ensure_place(self, xz: Optional[XZ], step: int) -> Optional[RoutePlace]:
        """The place at xz, created when the robot stands between places (decisions always sit on a place)."""
        place = self.here(xz)
        if place is None and xz is not None:
            place = self._new_place(xz, step, expected=True)
        return place


    def interrupt(self) -> Optional[Dict[str, Any]]:
        """Loop or abandoned-branch interrupt for the place entered by the last note_position, if any."""
        place = self._entered_now
        if place is None or len(self.interrupts) >= self.max_interrupts:
            return None
        visit = place.visits[-1]
        if visit.expected or self.walked_m - self._last_interrupt_walked < self.loop_min_walk_m:
            return None
        hit = None
        for branch in self.abandoned:
            if place.pid in branch["pids"] and not branch["reported"]:
                branch["reported"] = True
                hit = {"reason": "abandoned", "pid": place.pid, "branch_from": branch["from_pid"], "since_step": branch["step"]}
                break
        if hit is None and len(place.visits) >= 2:
            previous = place.visits[-2]
            if self.walked_m - previous.walked_m >= self.loop_min_walk_m:
                hit = {"reason": "loop", "pid": place.pid, "previous_step": previous.step,
                       "walked_since_m": round(self.walked_m - previous.walked_m, 2)}
        if hit is not None:
            hit["walked_m"] = round(self.walked_m, 2)
            self.interrupts.append(hit)
            self._last_interrupt_walked = self.walked_m
        return hit

    @staticmethod
    def interrupt_text(hit: Dict[str, Any]) -> str:
        if hit["reason"] == "abandoned":
            return ("the harness stopped System 1 because the robot walked back into P%d, part of the branch you "
                    "backtracked out of at step %d (from P%d)." % (hit["pid"], hit["since_step"], hit["branch_from"]))
        return ("the harness stopped System 1 because the robot is back at P%d, where it already was at step %d: it "
                "walked %.1f m since then and returned to the same place." % (hit["pid"], hit["previous_step"], hit["walked_since_m"]))


    def note_decision(self, xz: Optional[XZ], step: int, action: str, arguments: Dict[str, Any], reported_step: Any,
                      evidence: List[str], terminal_words: set, stage: str = "") -> None:
        place = self._ensure_place(xz, step)
        if place is None:
            return
        try:
            label: Optional[int] = int(reported_step)
        except (TypeError, ValueError):
            label = None
        last = self._last_walk
        if (
            label is not None and self._last_step_label is not None and label > self._last_step_label
            and last is not None and last["reason"] == "done" and last["end_pid"] == place.pid
            and not any(item["pid"] == place.pid for item in self.anchors)
        ):
            self.anchors.append({"id": "A%d" % (len(self.anchors) + 1), "pid": place.pid,
                                 "label": "steps up to %d done" % (label - 1)})
        if label is not None:
            self._last_step_label = label
        if self._reading_advanced:
            self._same_step = self._same_step + 1 if label is not None and label == self._same_step_label else 0
        if label is not None:
            self._same_step_label = label
        if action == "ADVANCE":
            self._reading_advanced = True
        if action == "ARRIVE" or str(stage or "") in SIGHTING_STAGES:

            seen = [item for item in evidence or [] if words(item) & terminal_words and not _NEGATION.search(str(item))]
            if seen or not any(_NEGATION.search(str(item)) for item in evidence or []):
                self.note_sighting(xz, step, str(seen[0]) if seen else "the final place, by your judgement", "s2")
        if action == "ADVANCE":
            text = str(arguments.get("instruction") or arguments.get("landmark") or "").strip()
            self._walk = {"from_pid": place.pid, "text": text}
            self._last_walk = None
        elif action in ("SURVEY", "CLIMB", "ARRIVE"):
            self.entries.append("%s: %s." % (place.name, action))

    def note_sighting(self, xz: Optional[XZ], step: int, what: str, source: str) -> None:
        place = self._ensure_place(xz, step)
        if place is not None and not any(item["pid"] == place.pid and item["source"] == source for item in self.sightings):
            self.sightings.append({"id": "T%d" % (len(self.sightings) + 1), "pid": place.pid,
                                   "what": _clip(str(what).strip().rstrip("."), 90), "source": source})

    def note_walk_end(self, xz: Optional[XZ], step: int, reason: str, travelled_m: float) -> None:
        walk, self._walk = self._walk, None
        place = self._ensure_place(xz, step)
        if walk is None or place is None:
            return
        self._last_walk = {"reason": reason, "end_pid": place.pid}
        where = "still at %s" % place.name if place.pid == walk["from_pid"] else "now at %s" % place.name
        self.entries.append("P%d: ADVANCE \"%s\" -> System 1 %s after %.1f m, %s." % (
            walk["from_pid"], _clip(walk["text"], 140), reason, float(travelled_m or 0.0), where))

    def backtrack_start(self) -> float:
        self._last_walk = None
        return self.walked_m

    def note_backtrack(self, target_pid: int, walked_start: float, reached: bool, step: int, moved_m: float) -> None:
        """Mark the places walked between leaving ``target_pid`` and starting the BACKTRACK as an abandoned branch."""
        if not 0 < target_pid <= len(self.places):
            return
        target = self.places[target_pid - 1]
        before = [v.walked_m for v in target.visits if v.walked_m <= walked_start]
        left_at = max(before) if before else 0.0
        pids = []
        for place in self.places:
            if place.pid == target.pid or place.floor != target.floor or _distance(place.xz, target.xz) <= self.radius_m:
                continue
            if any(left_at <= v.walked_m <= walked_start and not v.expected for v in place.visits):
                pids.append(place.pid)
        if pids:
            self.abandoned.append({"pids": pids, "from_pid": target.pid, "step": int(step), "reported": False})
        self.backtracks.append({"target": target.pid, "reached": bool(reached), "moved_m": round(float(moved_m), 2)})
        self.entries.append("BACKTRACK to %s (%s, %.1f m); %s." % (
            target.name, "reached" if reached else "not fully reached", float(moved_m),
            "places %s are now an abandoned branch" % ", ".join("P%d" % p for p in pids) if pids else "no branch recorded"))


    def set_openings(self, readings: List[Dict[str, Any]]) -> None:
        """Readings from System 2's first decision, the one it follows first; each {"reading", "next", "yaw"}."""
        self.openings = []
        for item in readings[:3]:
            self.openings.append({
                "id": "O%d" % (len(self.openings) + 1), "reading": _clip(str(item.get("reading") or "").strip().rstrip("."), 90),
                "next": _clip(str(item.get("next") or "").strip().rstrip("."), 60), "yaw": item.get("yaw"),
                "state": "current" if not self.openings else "untried",
            })
        self._reading_walked_start = self.walked_m

    def untried_openings(self) -> List[Dict[str, Any]]:
        return [item for item in self.openings if item["state"] == "untried" and item.get("yaw") is not None]

    def current_opening(self) -> Optional[Dict[str, Any]]:
        return next((item for item in self.openings if item["state"] == "current"), None)

    def opening_doubt(self, stuck_decisions: int, walk_m: float) -> Optional[Dict[str, Any]]:
        """Remind System 2 of the untried readings, once per reading: the current step has not advanced for
        ``stuck_decisions`` decisions, or the robot has walked ``walk_m`` since this reading left the start."""
        current = self.current_opening()
        if current is None or current["id"] in self._doubted or not self.untried_openings() or not self._reading_advanced:
            return None
        walked = self.walked_m - self._reading_walked_start
        stuck = self._same_step + 1 >= int(stuck_decisions)
        if not stuck and walked < float(walk_m):
            return None
        self._doubted.add(current["id"])
        hit = {"reading": current["id"], "why": "stuck" if stuck else "walked", "walked_m": round(walked, 1),
               "same_step_decisions": self._same_step + 1}
        self.opening_doubts.append(hit)
        return hit

    def opening_doubt_text(self, hit: Dict[str, Any]) -> str:
        current = self.current_opening() or {}
        why = ("the current step has not advanced for %d decisions" % hit["same_step_decisions"] if hit["why"] == "stuck"
               else "the robot has walked %.0f m since it left the start" % hit["walked_m"])
        options = "; ".join("START:%s = %s%s" % (item["id"], item["reading"], " (expect %s)" % item["next"] if item["next"] else "")
                            for item in self.untried_openings())
        return ("OPENING CHECK: %s. You read the opening as %s (%s%s). If what you have seen since the start does not fit "
                "the instruction, the opening may have been misread: BACKTRACK to %s; the harness drives back to the start "
                "and faces that reading. Otherwise carry on." % (
                    why, current.get("id", "O1"), current.get("reading", "your first reading"),
                    ", expecting %s" % current["next"] if current.get("next") else "", options))

    def switch_opening(self, oid: str, step: int, reached: bool = True, moved_m: float = 0.0) -> Optional[Dict[str, Any]]:
        """Back at the start for reading ``oid``: O1's places become an abandoned branch; its anchors and sightings go."""
        new = next((item for item in self.openings if item["id"] == oid), None)
        start = next((p for p in self.places if p.start), None)
        if new is None or start is None:
            return None
        old = self.current_opening()
        if old is not None:
            old["state"] = "abandoned"
        new["state"] = "current"
        pids = [p.pid for p in self.places if not p.start and p.floor == start.floor and _distance(p.xz, start.xz) > self.radius_m
                and any(v.walked_m >= self._reading_walked_start for v in p.visits)]
        if pids:
            self.abandoned.append({"pids": pids, "from_pid": start.pid, "step": int(step), "reported": False})
        self.anchors = []
        self.sightings = []
        self._last_step_label = None
        self._last_walk = None
        self._walk = None
        self._reading_walked_start = self.walked_m
        self._reading_advanced = False
        self._same_step = 0
        self._same_step_label = None
        self.entries.append("Back at the start (P%d) to try opening reading %s: %s; %s abandoned." % (
            start.pid, oid, new["reading"], old["id"] if old else "the first reading"))
        record = {"from": old["id"] if old else None, "to": oid, "step": int(step), "abandoned_places": len(pids),
                  "reached": bool(reached), "moved_m": round(float(moved_m), 2)}
        self.opening_switches.append(record)
        self.backtracks.append({"target": start.pid, "reached": bool(reached), "moved_m": round(float(moved_m), 2), "opening": oid})
        return record

    def opening_lines(self) -> List[str]:
        if len(self.openings) < 2:
            return []
        states = {"current": "followed now", "untried": "untried", "abandoned": "abandoned"}
        return ["Opening readings (listed at your first decision): " + "; ".join(
            "%s = %s%s, %s" % (item["id"], item["reading"], " (expect %s)" % item["next"] if item["next"] else "", states[item["state"]])
            for item in self.openings) + "."]


    def back_m(self, place: RoutePlace) -> float:
        """Walking distance back along the walked path to ``place`` (odometer since the robot last entered it)."""
        return max(0.0, self.walked_m - (place.visits[-1].walked_m if place.visits else 0.0))

    def targets(self, xz: Optional[XZ], max_back_m: float, limit: int = 4, openings: bool = False) -> List[Dict[str, Any]]:
        """BACKTRACK targets: confirmed progress first, then sightings, then the start; with ``openings``, also the start
        for each untried opening reading (START:O2 ...), at any distance."""
        found = self._targets(xz, max_back_m, limit)
        start = next((p for p in self.places if p.start), None)
        if openings and start is not None and start.floor == self.floor:
            for item in self.untried_openings():
                found.append({"id": "START:%s" % item["id"], "pid": start.pid, "xz": list(start.xz),
                              "back_m": round(_distance(start.xz, xz), 1) if xz is not None else 0.0,
                              "why": "the start, then opening reading %s: %s" % (item["id"], item["reading"]),
                              "opening": item["id"], "straight": True})
        return found

    def _targets(self, xz: Optional[XZ], max_back_m: float, limit: int) -> List[Dict[str, Any]]:
        here = self.here(xz)
        excluded = {pid for branch in self.abandoned for pid in branch["pids"]}
        found: List[Dict[str, Any]] = []
        used = set()

        def offer(tid: str, pid: int, why: str) -> None:
            place = self.places[pid - 1]
            if (
                pid in used or pid in excluded or place.floor != self.floor
                or (here is not None and here.pid == pid) or (xz is not None and _distance(place.xz, xz) <= self.spacing_m)
            ):
                return
            back = self.back_m(place)
            if back > max_back_m:
                return
            used.add(pid)
            found.append({"id": tid, "pid": pid, "xz": list(place.xz), "back_m": round(back, 1), "why": why})

        for anchor in reversed(self.anchors):
            offer(anchor["id"], anchor["pid"], anchor["label"])
        for sighting in reversed(self.sightings):
            offer(sighting["id"], sighting["pid"], "final place judged in view %s: %s" % (
                "by you" if sighting["source"] == "s2" else "by System 1", sighting["what"]))
        start = next((p for p in self.places if p.start), None)
        if start is not None:
            offer("START", start.pid, "the start")
        return found[:limit]

    def card(self, xz: Optional[XZ]) -> str:
        if not self.places:
            return ""
        lines = ["ROUTE SO FAR (the harness's record from odometry and System 1's reports; your earlier notes are not repeated):"]
        if len(self.entries) > MAX_ROUTE_LINES:
            lines.append("- ... %d earlier entries" % (len(self.entries) - MAX_ROUTE_LINES))
        lines.extend("- " + item for item in self.entries[-MAX_ROUTE_LINES:])
        if self.anchors:
            lines.append("Confirmed progress (System 1 finished the sub-instruction and you then moved on): " + "; ".join(
                "%s = P%d, %s" % (item["id"], item["pid"], item["label"]) for item in self.anchors[-3:]) + ".")
        if self.sightings:
            lines.append("Sightings (places where the final place was judged to be in view): " + "; ".join(
                "%s = P%d, %s: %s" % (item["id"], item["pid"], "by you" if item["source"] == "s2" else "by System 1",
                                      item["what"]) for item in self.sightings[-3:]) + ".")
        lines.extend(self.opening_lines())
        if self.abandoned:
            lines.append("Abandoned branches (you backtracked out of them): " + "; ".join(
                "%s, left for P%d at step %d" % (", ".join("P%d" % p for p in item["pids"][:6]), item["from_pid"], item["step"])
                for item in self.abandoned[-2:]) + ".")
        here = self.here(xz)
        start = next((p for p in self.places if p.start), None)
        extra = []
        if here is not None and sum(1 for v in here.visits if not v.expected) >= 2:
            extra.append("visited %d times" % sum(1 for v in here.visits if not v.expected))
        extra.append("%.1f m walked in total" % self.walked_m)
        if start is not None and xz is not None and start.floor == self.floor:
            extra.append("%.1f m from the start in a straight line" % _distance(start.xz, xz))
        lines.append("%s (%s)." % ("YOU ARE AT %s" % here.name if here is not None else "YOU ARE between recorded places",
                                    ", ".join(extra)))
        return "\n".join(lines)

    @staticmethod
    def targets_line(targets: List[Dict[str, Any]]) -> str:
        if not targets:
            return ""
        return ('BACKTRACK {"target": "<id>"}: the harness drives back along the walked path. Targets: ' + "; ".join(
            "%s = P%d (%s; %.1f m %s)" % (item["id"], item["pid"], item["why"], item["back_m"], "away" if item.get("straight") else "back")
            for item in targets) + ".")

    def stats(self) -> Dict[str, Any]:
        return {
            "places": len(self.places), "walked_m": round(self.walked_m, 2), "anchors": len(self.anchors),
            "sightings": len(self.sightings), "abandoned": len(self.abandoned),
            "interrupts": [item["reason"] for item in self.interrupts], "backtracks": list(self.backtracks),
            "openings": len(self.openings), "opening_doubts": list(self.opening_doubts),
            "opening_switches": list(self.opening_switches),
        }
