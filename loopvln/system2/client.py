"""System 2: the frozen reasoning model behind an OpenAI-compatible Chat Completions endpoint.

One completion per decision. The fixed system prompt (``prompt.txt``) defines the tools and the output format; the
user message carries the instruction, the step budget, the route summary, the preceding execution report, the
available tools and the images. Transport retries are counted and logged; a reply without a JSON object becomes an
invalid decision that the harness replaces, never a second semantic call.
"""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from loopvln.diagnostics import redact_api_keys
from loopvln.harness.types import ActionCall, Decision, view_heading_deg

PROMPT_PATH = Path(__file__).resolve().parent / "prompt.txt"
SENSOR_WIDTH, SENSOR_HEIGHT = 640, 480
_PIXEL_RANGE_TEXT = "(x 0-639, y 0-479)"
_NORM1000_RANGE_TEXT = (
    "(x 0-1000, y 0-1000: coordinates normalized to the image, x 0 at the left edge and 1000 at the right edge, "
    "y 0 at the top and 1000 at the bottom)"
)


def frame_to_sensor(value: Any, size: int, frame: str) -> Any:
    """One S2 pixel coordinate in sensor pixels; size is the image's width (x) or height (y)."""
    if frame != "norm1000" or not isinstance(value, (int, float)) or isinstance(value, bool):
        return value
    pixel = int(round(float(value) * size / 1000.0))
    return min(pixel, size - 1) if 0.0 <= float(value) <= 1000.0 else pixel


def first_json(text: str) -> Optional[Dict[str, Any]]:
    """The first JSON object in a reply that carries an action."""
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
            if isinstance(value, dict) and ("action" in value or "action_call" in value):
                return value
        except ValueError:
            continue
    return None


def parse_decision(payload: Dict[str, Any], raw: str) -> Decision:
    """The tool call and reported progress of one reply; missing fields are recorded as validation errors."""
    errors: List[str] = []
    if not isinstance(payload, dict):
        return Decision(ActionCall("STOP", {}), "Invalid structured response", source="fallback", raw_response=raw,
                        validation_errors=["response_not_object"])
    action_payload = payload.get("action", payload.get("action_call", {}))
    if isinstance(action_payload, str):
        action = ActionCall(action_payload, {})
    elif isinstance(action_payload, dict):
        if "name" not in action_payload:
            errors.append("missing_action_name")
        args = action_payload.get("arguments", {})
        if not isinstance(args, dict):
            errors.append("action_arguments_not_object")
            args = {}
        action = ActionCall(str(action_payload.get("name", "STOP")), dict(args))
    else:
        errors.append("missing_action")
        action = ActionCall("STOP", {})
    if "reason" not in payload:
        errors.append("missing_reason")
    if "task_progress" not in payload:
        errors.append("missing_task_progress")
    progress_stage = str(payload.get("progress_stage", "navigation"))
    if "progress_stage" not in payload:
        errors.append("missing_progress_stage")
    elif progress_stage not in ("navigation", "final_approach", "complete"):
        errors.append("invalid_progress_stage")
        progress_stage = "navigation"
    visual_evidence = payload.get("visual_evidence", [])
    if "visual_evidence" not in payload:
        errors.append("missing_visual_evidence")
    elif not isinstance(visual_evidence, list):
        errors.append("visual_evidence_not_list")
        visual_evidence = []
    if action.name == "STOP":
        if progress_stage == "final_approach":
            progress_stage = "complete"
        elif progress_stage != "complete":
            errors.append("stop_requires_complete_progress_stage")
        if not [item for item in visual_evidence if str(item).strip()]:
            errors.append("stop_requires_current_visual_evidence")
    return Decision(
        action=action,
        reason=str(payload.get("reason", "")),
        task_progress=str(payload.get("task_progress", "")),
        progress_stage=progress_stage,
        visual_evidence=[str(item) for item in visual_evidence if item is not None],
        raw_response=raw,
        validation_errors=errors,
    )


def image_data_url(image: Any) -> Optional[str]:
    """A model input image as JPEG at quality 90."""
    try:
        from PIL import Image

        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=90)
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    except Exception:
        return None


class System2:
    """Asks the reasoning model for the next tool call."""

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        routine_effort: str = "medium",
        routine_max_tokens: int = 16384,
        reasoning_effort: str = "medium",
        reasoning_max_tokens: int = 16384,
        reasoning_timeout_seconds: float = 300.0,
        max_reasoning_calls: int = 12,
        reasoning_switch: str = "effort",
        reasoning_model_suffix: str = "-thinking",
        request_timeout_seconds: float = 120.0,
        transport_retries: int = 2,
        retry_backoff_seconds: float = 2.0,
        pixel_frame: str = "pixels",
        prompt_cache_key: str = "none",
    ) -> None:
        from openai import OpenAI

        self.model = model
        self.api_key = api_key or "EMPTY"
        try:
            self.client = OpenAI(api_key=self.api_key, base_url=base_url, timeout=float(request_timeout_seconds), max_retries=0)
        except Exception as exc:
            raise RuntimeError(redact_api_keys(repr(exc), self.api_key)) from None
        self.routine_effort = routine_effort
        self.routine_max_tokens = int(routine_max_tokens)
        self.reasoning = {
            "effort": reasoning_effort, "max_tokens": int(reasoning_max_tokens),
            "timeout": float(reasoning_timeout_seconds), "max_calls": int(max_reasoning_calls),
        }
        self.reasoning_switch = reasoning_switch
        self.reasoning_model_suffix = reasoning_model_suffix
        self.request_timeout_seconds = float(request_timeout_seconds)
        self.transport_retries = max(0, int(transport_retries))
        self.retry_backoff_seconds = float(retry_backoff_seconds)
        self.pixel_frame = pixel_frame
        self.prompt_cache_key = prompt_cache_key
        self.asset_root: Optional[Path] = None
        self.last_call: Dict[str, Any] = {}

    # ------------------------------------------------------------------ prompt

    def system_text(self) -> str:
        text = PROMPT_PATH.read_text(encoding="utf-8").strip()
        if self.pixel_frame == "norm1000":
            if _PIXEL_RANGE_TEXT not in text:
                raise ValueError("system2.pixel_frame norm1000: the prompt states no pixel range to replace")
            text = text.replace(_PIXEL_RANGE_TEXT, _NORM1000_RANGE_TEXT)
        return text

    @staticmethod
    def user_text(instruction: str, observation: Any, panoramas: List[Dict[str, Any]], available: List[str], episode: Any) -> str:
        """The current episode state for one decision."""
        metadata = getattr(episode, "metadata", {}) or {}
        lines: List[str] = ["INSTRUCTION: %s" % instruction]
        step = int(getattr(observation, "step", 0) or 0)
        limit = metadata.get("max_episode_steps")
        if isinstance(limit, (int, float)) and not isinstance(limit, bool) and limit > 0:
            remaining = max(0, int(limit) - step)
            lines.append("STEPS: %d used of %d, %d left.%s" % (
                step, int(limit), remaining,
                " The budget is nearly spent: prefer ARRIVE if this is the destination, otherwise the most direct move." if step >= 0.7 * limit else "",
            ))
        lines.append("STOP POLICY: ARRIVE ends the episode immediately and permanently.")
        terminal = metadata.get("terminal_contract")
        if isinstance(terminal, dict) and terminal:
            lines.append("TERMINAL CONTRACT: %s" % json.dumps({
                key: terminal.get(key) for key in ("final_instruction_clause", "terminal_anchors", "spatial_relation", "disambiguators")
            }, ensure_ascii=False))
        else:
            lines.append("FIRST DECISION: include terminal_contract and opening_readings.")
        report = metadata.get("execution_report")
        if isinstance(report, dict) and report.get("reason"):
            lines.append("LAST SYSTEM 1 REPORT: ADVANCE toward '%s' ended with reason=%s after %s actions and %.1f m%s." % (
                report.get("landmark"), report.get("reason"), report.get("steps"), float(report.get("travelled_m") or 0.0),
                "; the same landmark and reason repeated %d times without progress" % int(report.get("repeat")) if int(report.get("repeat") or 1) >= 2 else "",
            ))
        feedback = metadata.get("harness_feedback")
        if feedback:
            lines.append("HARNESS FEEDBACK: %s" % feedback)
        route_card = metadata.get("route_card")
        if route_card:
            lines.append(route_card)
        lines.append("AVAILABLE ACTIONS: %s" % ", ".join(available))
        if "BACKTRACK" in available and metadata.get("route_targets_line"):
            lines.append(str(metadata["route_targets_line"]))
        if "CLIMB" in available:
            lines.append(
                'CLIMB {"view_id": "<image showing the stairs>", "x": <int>, "y": <int>}: use it when the current '
                "instruction step goes up or down stairs and the staircase is visible; x,y is the first step. The harness "
                "turns to it and walks straight along the stairs until they end. ADVANCE cannot plan across floors."
            )
        views = [("current", "current view, straight ahead")]
        for view_id, view in (observation.view_observations or {}).items():
            role = str((getattr(view, "metadata", None) or {}).get("view_role") or "view")
            heading = view_heading_deg(view, getattr(observation, "pose", None))
            views.append((str(view_id), "%s, %+d deg from current heading" % (role, int(round(heading))) if heading is not None else role))
        lines.append("IMAGES: " + "; ".join("%s = %s" % item for item in views))
        memory_lines = []
        for item in panoramas:
            pose = item.get("pose") or {}
            memory_lines.append("%s panorama_composite%s" % (
                item["item_id"], " taken at (%.1f, %.1f)" % (float(pose.get("x") or 0.0), float(pose.get("z") or 0.0)) if pose else "",
            ))
        if memory_lines:
            lines.append("MEMORY IMAGES (earlier poses, not the present): " + "; ".join(memory_lines))
        return "\n".join(lines)

    def _file_data_url(self, relative: str) -> Optional[str]:
        if self.asset_root is None:
            return None
        try:
            from PIL import Image

            root = self.asset_root.resolve()
            path = (root / str(relative)).resolve()
            path.relative_to(root)
            return image_data_url(Image.open(path).convert("RGB"))
        except (OSError, ValueError):
            return None

    # ------------------------------------------------------------------ request

    def _build_request(self, messages: List[Dict[str, Any]], thinking: Optional[str], max_tokens: int, effort: Optional[str],
                       timeout: float, cache_key: Optional[str] = None) -> Dict[str, Any]:
        """``reasoning_switch`` selects how the endpoint is told to reason: "effort" sends reasoning_effort (routine
        effort when reasoning is off), "enable_thinking" sends a boolean flag, and "model_suffix" selects a separately
        named reasoning model. max_completion_tokens and these fields go through extra_body."""
        body: Dict[str, Any] = {"max_completion_tokens": max_tokens}
        model = self.model
        if self.reasoning_switch == "enable_thinking":
            body["enable_thinking"] = thinking == "enabled"
        elif self.reasoning_switch == "model_suffix":
            if thinking == "enabled":
                model = self.model + self.reasoning_model_suffix
        else:
            level = self.routine_effort if thinking == "disabled" else (effort or self.reasoning["effort"])
            if level:
                body["reasoning_effort"] = level
        if cache_key:
            body["prompt_cache_key"] = cache_key
        return dict(model=model, messages=messages, timeout=timeout, extra_body=body)

    def _request(self, messages: List[Dict[str, Any]], thinking: Optional[str], max_tokens: int, effort: Optional[str],
                 timeout: float, cache_key: Optional[str] = None) -> Any:
        return self.client.chat.completions.create(**self._build_request(messages, thinking, max_tokens, effort, timeout, cache_key=cache_key))

    def decide(self, instruction: str, observation: Any, panoramas: List[Dict[str, Any]], available: List[str], episode: Any,
               options: Optional[Dict[str, Any]] = None) -> Decision:
        options = dict(options or {})
        system_text = self.system_text()
        user_text = self.user_text(instruction, observation, panoramas, available, episode)
        prompt = system_text + "\n\n" + user_text
        content: List[Dict[str, Any]] = [{"type": "text", "text": user_text}]
        attached_view_ids: List[str] = []
        if observation.rgb is not None:
            image = image_data_url(observation.rgb)
            if image:
                content.append({"type": "text", "text": "Navigation image view_id=current"})
                content.append({"type": "image_url", "image_url": {"url": image}})
                attached_view_ids.append("current")
        for raw_view_id, view in (observation.view_observations or {}).items():
            view_id = str(raw_view_id)
            if view_id in attached_view_ids:
                continue
            image = image_data_url(getattr(view, "rgb", None)) if view is not None else None
            if image:
                content.append({"type": "text", "text": "Panorama image view_id=%s" % view_id})
                content.append({"type": "image_url", "image_url": {"url": image}})
                attached_view_ids.append(view_id)
        attached_memory_assets: List[str] = []
        for item in panoramas:
            image = self._file_data_url(item["asset"])
            if image:
                content.append({"type": "text", "text": "Memory image item_id=%s path=%s" % (item["item_id"], item["asset"])})
                content.append({"type": "image_url", "image_url": {"url": image}})
                attached_memory_assets.append(str(item["asset"]))
        messages = [{"role": "system", "content": system_text}, {"role": "user", "content": content}]
        thinking = options.get("thinking", "disabled")
        max_tokens = int(options.get("max_tokens") or self.routine_max_tokens)
        effort = options.get("reasoning_effort")
        timeout = float(options.get("timeout") or self.request_timeout_seconds)
        cache_key = "loopvln-%s" % episode.episode_id if self.prompt_cache_key == "episode" else None
        started = time.time()
        raw = ""
        reasoning_content = ""
        error = None
        retries = 0
        empty_retries = 0
        salvaged = False
        suppress_thinking = False
        usage_payload: Dict[str, int] = {}
        cache_hit_tokens = reasoning_tokens = None
        response_model = None
        for attempt in range(self.transport_retries + 1):
            try:
                response = self._request(
                    messages, "disabled" if suppress_thinking else thinking,
                    max(2048, self.routine_max_tokens) if suppress_thinking else max_tokens,
                    None if suppress_thinking else effort, timeout, cache_key=cache_key,
                )
                choices = getattr(response, "choices", None)
                if not choices:
                    raise RuntimeError("provider returned no completion choices")
                message = getattr(choices[0], "message", None)
                if message is None:
                    raise RuntimeError("provider completion has no message")
                raw = getattr(message, "content", None) or ""
                reasoning_content = getattr(message, "reasoning_content", None)
                if reasoning_content is None and hasattr(message, "model_extra") and isinstance(message.model_extra, dict):
                    reasoning_content = message.model_extra.get("reasoning_content")
                if reasoning_content is None and isinstance(getattr(message, "__dict__", None), dict):
                    reasoning_content = message.__dict__.get("reasoning_content")
                usage = getattr(response, "usage", None)

                def usage_value(name: str) -> Any:
                    if isinstance(usage, dict):
                        return usage.get(name, 0)
                    return getattr(usage, name, 0)

                usage_payload = {
                    "input_tokens": int(usage_value("prompt_tokens") or 0),
                    "output_tokens": int(usage_value("completion_tokens") or 0),
                    "total_tokens": int(usage_value("total_tokens") or 0),
                }
                cache_hit_tokens = usage.get("prompt_cache_hit_tokens") if isinstance(usage, dict) else getattr(usage, "prompt_cache_hit_tokens", None)
                if not cache_hit_tokens:
                    prompt_details = usage.get("prompt_tokens_details") if isinstance(usage, dict) else getattr(usage, "prompt_tokens_details", None)
                    cached = (prompt_details.get("cached_tokens") if isinstance(prompt_details, dict) else getattr(prompt_details, "cached_tokens", None)) if prompt_details is not None else None
                    cache_hit_tokens = cached if cached is not None else cache_hit_tokens
                details = usage.get("completion_tokens_details") if isinstance(usage, dict) else getattr(usage, "completion_tokens_details", None)
                reasoning_tokens = (details.get("reasoning_tokens") if isinstance(details, dict) else getattr(details, "reasoning_tokens", None)) if details is not None else None
                response_model = getattr(response, "model", None)
                error = None
                if not raw.strip() and attempt < self.transport_retries:
                    # An empty answer after reasoning: ask again without reasoning, with the tail of the cut-off
                    # reasoning when there is one.
                    if (reasoning_content or "").strip() and not suppress_thinking:
                        tail = str(reasoning_content)[-6000:]
                        salvage_messages = [dict(message) for message in messages]
                        salvage_messages[-1] = {"role": "user", "content": list(content) + [{"type": "text", "text": (
                            "\n\nYour reasoning about this decision was cut off. Its final part was:\n<<<\n%s\n>>>\n"
                            "Using it, return only the required JSON object now." % tail
                        )}]}
                        messages = salvage_messages
                        salvaged = True
                    suppress_thinking = True
                    empty_retries = attempt + 1
                    continue
                break
            except Exception as exc:
                error = redact_api_keys(repr(exc), self.api_key)
                retries = attempt + 1
                if self.retry_backoff_seconds > 0 and attempt < self.transport_retries:
                    time.sleep(self.retry_backoff_seconds * (2 ** attempt))
        self.last_call = {
            "model": self.model,
            "response_model": response_model,
            "prompt": prompt,
            "pixel_frame": self.pixel_frame,
            "latency_seconds": time.time() - started,
            "transport_retries": retries,
            "empty_content_retries": empty_retries,
            "reasoning_salvaged": salvaged,
            "thinking": thinking,
            "max_tokens": max_tokens,
            "reasoning_effort": effort,
            "prompt_cache_key": cache_key,
            "decision_class": options.get("kind"),
            "attached_view_ids": attached_view_ids,
            "attached_memory_assets": attached_memory_assets,
            "error": error,
            "usage": {**usage_payload, "cache_hit_tokens": cache_hit_tokens, "reasoning_tokens": reasoning_tokens},
            "raw": raw,
            "reasoning_content": reasoning_content or "",
        }
        if error is not None:
            raise RuntimeError("System 2 transport failed after %d attempt(s): %s" % (retries, error))
        parsed = first_json(raw)
        if parsed is None:
            return Decision(ActionCall("INVALID_DECISION", {}), "S2 response was not valid JSON; safe fallback",
                            source="fallback", raw_response=raw, validation_errors=["invalid_json"])
        decision = self._sensor_pixels(parse_decision(parsed, raw))
        self.last_call["parsed"] = decision
        return decision

    def _sensor_pixels(self, decision: Decision) -> Decision:
        """Map pixel arguments from the norm1000 frame back to sensor pixels."""
        if self.pixel_frame != "norm1000":
            return decision
        arguments = dict(decision.action.arguments or {})
        for key, size in (("x", SENSOR_WIDTH), ("y", SENSOR_HEIGHT)):
            value = arguments.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                arguments[key] = frame_to_sensor(value, size, self.pixel_frame)
        decision.action = ActionCall(decision.action.name, arguments)
        return decision


def build_system2(config: Any) -> System2:
    import os

    return System2(
        model=config.model,
        api_key=os.getenv(config.api_key_env or "") or os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv(config.base_url_env or "") or os.getenv("OPENAI_BASE_URL"),
        routine_effort=config.routine_effort,
        routine_max_tokens=config.routine_max_tokens,
        reasoning_effort=config.reasoning_effort,
        reasoning_max_tokens=config.reasoning_max_tokens,
        reasoning_timeout_seconds=config.reasoning_timeout_seconds,
        max_reasoning_calls=config.max_reasoning_calls,
        reasoning_switch=config.reasoning_switch,
        reasoning_model_suffix=config.reasoning_model_suffix,
        request_timeout_seconds=config.request_timeout_seconds,
        transport_retries=config.transport_retries,
        retry_backoff_seconds=config.retry_backoff_seconds,
        pixel_frame=config.pixel_frame,
        prompt_cache_key=config.prompt_cache_key,
    )
