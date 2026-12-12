"""Safe image loading (no Qt). Everything that touches untrusted files goes through here.

* extension whitelist, file-size cap, pixel-count cap, regular files only
* reads bytes + cv2.imdecode (cv2.imread fails on non-ASCII paths on Windows)
* returns a content fingerprint so duplicates can be detected even if renamed / moved
* very large photos are down-scaled on load (saves RAM and speeds up detection)
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MAX_FILE_BYTES = 40 * 1024 * 1024
MAX_IMAGE_PIXELS = 80_000_000
LOAD_MAX_SIDE = 2560


class ImageLoadError(Exception):
    """`code` is 'invalid' or 'too_large' (used as translation key suffix)."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass
class LoadedImage:
    image: np.ndarray   # BGR uint8
    fingerprint: str    # sha256 of the decoded pixels
    name: str
    path: str


def load_image(path: Path) -> LoadedImage:
    path = Path(path)
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ImageLoadError("invalid")
    try:
        if not path.is_file():
            raise ImageLoadError("invalid")
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ImageLoadError("too_large")
        data = path.read_bytes()
    except OSError:
        raise ImageLoadError("invalid")

    try:
        img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        raise ImageLoadError("too_large")
    if img is None or img.ndim != 3 or img.shape[2] != 3:
        raise ImageLoadError("invalid")

    h, w = img.shape[:2]
    if h * w > MAX_IMAGE_PIXELS:
        raise ImageLoadError("too_large")

    hasher = hashlib.sha256()
    hasher.update(f"{w}x{h}".encode("ascii"))
    hasher.update(np.ascontiguousarray(img).data)
    fingerprint = hasher.hexdigest()

    big = max(h, w)
    if big > LOAD_MAX_SIDE:
        k = LOAD_MAX_SIDE / big
        img = cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)

    return LoadedImage(np.ascontiguousarray(img), fingerprint, path.name, str(path.resolve()))
