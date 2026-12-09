"""System 1 inputs and outputs: the reference view with its pixel marker, recent views, the current view, the
sub-instruction prompt with motion context, and the parsed action chunk."""

import re
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

CHUNK = 4
ENDS = ('DONE', 'LOST')
REFERENCE_SIZE, HISTORY_SIZE, CURRENT_SIZE = ((320, 240), (160, 120), (448, 336))
HISTORY_FRAMES = 3
SOURCE_SIZE = (640, 480)
_TOKEN = re.compile('\\b(FORWARD|LEFT|RIGHT|DONE|LOST|STOP)\\b', re.IGNORECASE)
PROMPT = 'You control a robot indoors. Carry out the SUBTASK with primitive actions.\nSUBTASK: {text}\n{progress}IMAGES: first = the view when the subtask was given{anchor}; {history}last = the current view.\nACTIONS: FORWARD (move 0.25 m), LEFT (turn left 30 degrees), RIGHT (turn right 30 degrees), DONE (the subtask is complete: you are where it ends), LOST (the subtask cannot be carried out from here).\nReply with 1 to {chunk} actions separated by spaces, e.g. "FORWARD FORWARD LEFT". Use DONE or LOST only as the last action.'
_SIDE_PHRASE = {'ahead': ', straight ahead of you now', 'left': ', to your left now', 'right': ', to your right now', 'behind': ', behind you now'}


def _to_image(rgb) -> Image.Image:
    return rgb if isinstance(rgb, Image.Image) else Image.fromarray(np.asarray(rgb, dtype=np.uint8)[..., :3])


def draw_anchor(image: Image.Image, uv: Tuple[float, float], source_size: Tuple[int, int] = SOURCE_SIZE) -> Image.Image:
    """Red circle with a white rim at a pixel given in source-image coordinates."""
    image = image.copy()
    scale_x, scale_y = (image.width / float(source_size[0]), image.height / float(source_size[1]))
    x, y = (uv[0] * scale_x, uv[1] * scale_y)
    radius = max(6, int(round(image.width / 32.0)))
    draw = ImageDraw.Draw(image)
    draw.ellipse([x - radius - 2, y - radius - 2, x + radius + 2, y + radius + 2], outline=(255, 255, 255), width=2)
    draw.ellipse([x - radius, y - radius, x + radius, y + radius], outline=(255, 0, 0), width=3)
    draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(255, 0, 0))
    return image


def history_strip(frames: Sequence) -> Optional[Image.Image]:
    frames = list(frames)[-HISTORY_FRAMES:]
    if not frames:
        return None
    strip = Image.new('RGB', (HISTORY_SIZE[0] * len(frames), HISTORY_SIZE[1]))
    for index, frame in enumerate(frames):
        strip.paste(_to_image(frame).resize(HISTORY_SIZE, Image.BILINEAR), (index * HISTORY_SIZE[0], 0))
    return strip


def compose_images(reference_rgb, anchor_uv: Optional[Tuple[float, float]], history: Sequence, current_rgb) -> List[Image.Image]:
    """The reference view (with the pixel marker), the strip of recent views, and the current view."""
    reference = _to_image(reference_rgb).resize(REFERENCE_SIZE, Image.BILINEAR)
    if anchor_uv is not None:
        reference = draw_anchor(reference, anchor_uv)
    images = [reference]
    strip = history_strip(history)
    if strip is not None:
        images.append(strip)
    images.append(_to_image(current_rgb).resize(CURRENT_SIZE, Image.BILINEAR))
    return images


def side_of(relative_deg: float) -> str:
    """Where a view's heading lies relative to the body now (positive = counter-clockwise = left)."""
    angle = (float(relative_deg) + 180.0) % 360.0 - 180.0
    if abs(angle) <= 45.0:
        return 'ahead'
    if abs(angle) > 135.0:
        return 'behind'
    return 'left' if angle > 0 else 'right'


def progress_text(forward_moves: int, net_turns: int, turn_deg: float = 30.0) -> str:
    """Motion since the sub-instruction was given: forward steps that moved (0.25 m each) and the net turn."""
    metres = 0.25 * max(0, int(forward_moves))
    angle = int(round((net_turns * turn_deg + 180.0) % 360.0 - 180.0))
    if metres <= 0.0 and angle == 0:
        return 'you have not moved since the subtask was given'
    moved = 'moved about %.1f m' % metres if metres > 0.0 else 'not moved forward'
    turned = 'not turned' if angle == 0 else 'turned %d degrees %s' % (abs(angle), 'left' if angle > 0 else 'right')
    return 'since the subtask was given you have %s and %s' % (moved, turned)


def prompt(text: str, has_anchor: bool, n_history: int, issue_side: Optional[str] = None, progress: Optional[str] = None) -> str:
    """The sub-instruction, the reference view's direction relative to the body, and the motion context."""
    n_history = min(int(n_history), HISTORY_FRAMES)
    history = 'then = the previous %d view%s, oldest left; ' % (n_history, '' if n_history == 1 else 's') if n_history else ''
    anchor = _SIDE_PHRASE.get(issue_side or '', '') + (' (the red circle marks the target)' if has_anchor else '')
    line = 'PROGRESS: %s.\n' % progress if progress else ''
    return PROMPT.format(text=text.strip(), anchor=anchor, history=history, chunk=CHUNK, progress=line)


def parse_actions(reply: str) -> Tuple[List[str], Optional[str]]:
    """(actions, end) from a reply: up to CHUNK actions, cut after the first DONE / LOST; STOP reads as DONE."""
    actions: List[str] = []
    for match in _TOKEN.finditer(reply or ''):
        token = match.group(1).upper()
        token = 'DONE' if token == 'STOP' else token
        actions.append(token)
        if token in ENDS or len(actions) == CHUNK:
            break
    end = actions[-1] if actions and actions[-1] in ENDS else None
    return (actions, end)
