"""Client of the System 1 policy service (OpenAI-compatible chat completions)."""

from __future__ import annotations

import base64
import io
from typing import Any, Dict, List, Optional, Tuple

from loopvln.diagnostics import redact_api_keys
from loopvln.system1 import inputs


class System1:
    """Predicts one action chunk per call from the sub-instruction, the reference view and the recent views."""

    def __init__(self, model: str, base_url: Optional[str] = None, api_key: str = "EMPTY") -> None:
        from openai import OpenAI

        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.client = OpenAI(base_url=base_url or "http://localhost:8000/v1", api_key=api_key or "EMPTY")

    @staticmethod
    def _image_data_url(image: Any) -> Optional[str]:
        try:
            from PIL import Image

            if not isinstance(image, Image.Image):
                image = Image.fromarray(image)
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=85)
            return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        except Exception:
            return None

    def _request(self, **kwargs: Any) -> Any:
        try:
            return self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            # Suppress the original exception chain so caller logs cannot expose the key.
            raise RuntimeError(redact_api_keys(repr(exc), self.api_key)) from None

    def predict_chunk(self, text: str, reference_rgb: Any, anchor_uv: Optional[Tuple[float, float]], history: List[Any],
                      current_rgb: Any, issue_side: Optional[str] = None, progress: Optional[str] = None) -> Dict[str, Any]:
        """One to four primitive outputs (FORWARD, LEFT, RIGHT, optionally ending with DONE or LOST), greedy decoding."""
        images = inputs.compose_images(reference_rgb, anchor_uv, history, current_rgb)
        content: List[Dict[str, Any]] = [{"type": "image_url", "image_url": {"url": self._image_data_url(image)}} for image in images]
        content.append({"type": "text", "text": inputs.prompt(text, anchor_uv is not None, min(len(history), inputs.HISTORY_FRAMES),
                                                              issue_side, progress)})
        response = self._request(
            model=self.model, messages=[{"role": "user", "content": content}], max_tokens=24, temperature=0.0,
        )
        reply = response.choices[0].message.content or ""
        actions, end = inputs.parse_actions(reply)
        return {"actions": actions, "end": end, "reply": reply}
