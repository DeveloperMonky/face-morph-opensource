"""Canvas (video frame) definition and image fitting.

Pure NumPy / OpenCV (no Qt), so it can also be reused from a server-side pipeline.

Rules
-----
* Every photo is scaled to the *height* of the canvas keeping its aspect ratio
  (never stretched or squashed).
* Narrower than the canvas  -> centred, empty sides filled with the background colour.
* Wider than the canvas     -> cropped horizontally, the window is centred on the face
  (clamped to the picture edges so no background bars appear).
* If the face itself would not fit the canvas width, the photo is scaled down a bit more
  (and the extra space is filled with the background colour) so the face is always inside.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from math import gcd
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

MIN_SIDE = 64
MAX_SIDE = 4096
DEFAULT_SIZE: Tuple[int, int] = (1080, 720)
DEFAULT_BG_RGB: Tuple[int, int, int] = (0, 0, 0)
FACE_MARGIN = 0.95  # the face may use at most 95 % of the canvas width

_UID = itertools.count(1)


# --------------------------------------------------------------------------- #
# Presets (edit these lists to add / remove sizes)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Preset:
    name: str
    width: int
    height: int


PRESETS_HORIZONTAL: Tuple[Preset, ...] = (
    Preset("Full HD 16:9", 1920, 1080),
    Preset("HD 16:9", 1280, 720),
    Preset("3:2", 1080, 720),
    Preset("4:3", 1440, 1080),
    Preset("Feed 1.91:1", 1080, 566),
)

PRESETS_VERTICAL: Tuple[Preset, ...] = (
    Preset("Stories / Reels 9:16", 1080, 1920),
    Preset("HD vertical 9:16", 720, 1280),
    Preset("Portrait 4:5", 1080, 1350),
    Preset("Portrait 3:4", 1080, 1440),
    Preset("Portrait 2:3", 720, 1080),
)

PRESETS_SQUARE: Tuple[Preset, ...] = (
    Preset("Square 1:1", 1080, 1080),
    Preset("Square 1:1 small", 720, 720),
)


# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CanvasSpec:
    width: int = DEFAULT_SIZE[0]
    height: int = DEFAULT_SIZE[1]
    bg_rgb: Tuple[int, int, int] = DEFAULT_BG_RGB
    adaptive: bool = False

    @property
    def bg_bgr(self) -> Tuple[int, int, int]:
        r, g, b = self.bg_rgb
        return (int(b), int(g), int(r))


def clamp_side(value: int) -> int:
    """Clamp to [MIN_SIDE, MAX_SIDE] and force an even number (video encoders need it)."""
    v = int(max(MIN_SIDE, min(MAX_SIDE, int(value))))
    return v - (v % 2)


def sanitize_spec(spec: CanvasSpec) -> CanvasSpec:
    rgb = tuple(int(max(0, min(255, c))) for c in spec.bg_rgb)
    return CanvasSpec(clamp_side(spec.width), clamp_side(spec.height), rgb, bool(spec.adaptive))  # type: ignore[arg-type]


def ratio_text(width: int, height: int) -> str:
    g = gcd(int(width), int(height)) or 1
    a, b = width // g, height // g
    if max(a, b) <= 32:
        return f"{a}:{b}"
    return f"{width / height:.2f}:1"


def adaptive_size(sizes: Sequence[Tuple[int, int]]) -> Tuple[int, int]:
    """Canvas for 'Adaptive' mode: the midpoint between the biggest and the smallest photo
    (per dimension). Shrunk proportionally if it exceeds MAX_SIDE."""
    if not sizes:
        return DEFAULT_SIZE
    ws = [int(s[0]) for s in sizes]
    hs = [int(s[1]) for s in sizes]
    w = (max(ws) + min(ws)) / 2.0
    h = (max(hs) + min(hs)) / 2.0
    big = max(w, h)
    if big > MAX_SIDE:
        k = MAX_SIDE / big
        w, h = w * k, h * k
    return clamp_side(round(w)), clamp_side(round(h))


# --------------------------------------------------------------------------- #
@dataclass
class FittedLayer:
    """A photo already placed on the canvas + its landmarks in canvas-normalised [0,1] coords."""

    uid: int
    image: np.ndarray          # (canvas_h, canvas_w, 3) BGR
    points_norm: np.ndarray    # (K, 2) float32


def fit_image_to_canvas(
    img_bgr: np.ndarray,
    landmarks: Optional[np.ndarray],
    canvas_w: int,
    canvas_h: int,
    bg_bgr: Tuple[int, int, int] = (0, 0, 0),
) -> FittedLayer:
    h, w = img_bgr.shape[:2]
    pts = np.asarray(landmarks, dtype=np.float32) if landmarks is not None else np.zeros((0, 2), np.float32)

    if len(pts):
        x_min, x_max = float(pts[:, 0].min()), float(pts[:, 0].max())
        face_w = x_max - x_min
        face_cx = 0.5 * (x_min + x_max)
    else:
        face_w, face_cx = 0.0, w / 2.0

    s = canvas_h / float(h)                                  # fit to canvas height
    if face_w > 0 and face_w * s > canvas_w * FACE_MARGIN:   # keep the face inside
        s = canvas_w * FACE_MARGIN / face_w

    rw, rh = max(1, int(round(w * s))), max(1, int(round(h * s)))

    if rw <= canvas_w:
        ox = (canvas_w - rw) // 2
    else:  # crop around the face, never leaving the picture
        ox = int(round(canvas_w / 2.0 - face_cx * rw / w))
        ox = min(0, max(canvas_w - rw, ox))
    oy = (canvas_h - rh) // 2 if rh <= canvas_h else 0

    interp = cv2.INTER_AREA if (rw < w or rh < h) else cv2.INTER_CUBIC
    scaled = cv2.resize(img_bgr, (rw, rh), interpolation=interp)

    canvas = np.empty((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:] = bg_bgr
    x0, y0 = max(0, ox), max(0, oy)
    x1, y1 = min(canvas_w, ox + rw), min(canvas_h, oy + rh)
    if x1 > x0 and y1 > y0:
        canvas[y0:y1, x0:x1] = scaled[y0 - oy : y1 - oy, x0 - ox : x1 - ox]

    mapped = pts * np.array([rw / float(w), rh / float(h)], np.float32) + np.array([ox, oy], np.float32)
    norm = mapped / np.array([canvas_w, canvas_h], np.float32)
    norm = np.clip(norm, 0.001, 0.999).astype(np.float32)
    return FittedLayer(next(_UID), canvas, norm)
