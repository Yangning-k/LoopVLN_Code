"""The 2x2 composite of a four-view panorama, stored and shown to System 2 at later decisions."""

from __future__ import annotations

from typing import Any, Dict, Optional

PANORAMA_ORDER = ("front", "left", "back", "right")


def compose_panorama(views: Dict[str, Any]) -> Optional[Any]:
    """Labelled 2x2 grid (front, left / back, right) of one panorama, or None if a role is missing."""
    by_role: Dict[str, Any] = {}
    for view in (views or {}).values():
        role = str((getattr(view, "metadata", None) or {}).get("view_role") or "")
        if role in PANORAMA_ORDER and getattr(view, "rgb", None) is not None:
            by_role.setdefault(role, view.rgb)
    if any(role not in by_role for role in PANORAMA_ORDER):
        return None
    try:
        import numpy as np
        from PIL import Image, ImageDraw

        grid = Image.new("RGB", (640, 528), (0, 0, 0))
        for index, role in enumerate(PANORAMA_ORDER):
            rgb = by_role[role]
            image = rgb if isinstance(rgb, Image.Image) else Image.fromarray(np.asarray(rgb)[..., :3].astype("uint8"))
            panel = Image.new("RGB", (320, 264), (0, 0, 0))
            panel.paste(image.convert("RGB").resize((320, 240)), (0, 24))
            ImageDraw.Draw(panel).text((4, 4), role.upper(), fill=(255, 220, 0))
            grid.paste(panel, ((index % 2) * 320, (index // 2) * 264))
        return np.asarray(grid)
    except Exception:
        return None
