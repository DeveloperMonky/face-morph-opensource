"""Face detection with a *semantic*, fixed-topology landmark model.

Why this exists
---------------
The morpher pairs vertex i of image A with vertex i of image B. That only works
if vertex i means the same facial point in every image (e.g. vertex 0 is always
the outer corner of the eye on the left side of the picture).

The previous OpenCV/Haar fallback returned points in whatever order Haar
happened to detect the eyes, so the left eye of photo 1 could be paired with the
right eye of photo 2 (eyes "crossing"), and nose / lips / jaw were just fixed
ratios of the face box.

Here every detector (MediaPipe or Haar) produces exactly the same K points in
the same order, defined by GROUPS below. Left/right always mean the left/right
side of the *picture* (smaller x = "left").
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    import mediapipe as mp

    HAS_MP_SOLUTIONS = hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")
except ImportError:
    mp = None
    HAS_MP_SOLUTIONS = False


# --------------------------------------------------------------------------- #
# Semantic landmark model
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Group:
    name: str
    start: int
    count: int
    loops: Tuple[Tuple[int, ...], ...]   # closed polylines (local indices)
    lines: Tuple[Tuple[int, ...], ...]   # open polylines (local indices)
    color: Tuple[int, int, int]          # RGB, used by the mesh editor

    @property
    def stop(self) -> int:
        return self.start + self.count


def _build_groups() -> List[Group]:
    spec = [
        ("eye_l", 6, [tuple(range(6))], [], (80, 220, 255)),
        ("eye_r", 6, [tuple(range(6))], [], (80, 220, 255)),
        ("pupils", 2, [], [], (255, 255, 255)),
        ("brow_l", 5, [], [tuple(range(5))], (190, 150, 255)),
        ("brow_r", 5, [], [tuple(range(5))], (190, 150, 255)),
        ("nose", 7, [], [(0, 1, 2), (5, 3, 2, 4, 6)], (120, 255, 140)),
        ("lips_outer", 8, [tuple(range(8))], [], (255, 120, 160)),
        ("lips_inner", 4, [tuple(range(4))], [], (255, 120, 160)),
        ("contour", 18, [tuple(range(18))], [], (255, 205, 90)),
    ]
    groups, cursor = [], 0
    for name, count, loops, lines, color in spec:
        groups.append(Group(name, cursor, count, tuple(loops), tuple(lines), color))
        cursor += count
    return groups


GROUPS: List[Group] = _build_groups()
GROUP_BY_NAME: Dict[str, Group] = {g.name: g for g in GROUPS}
NUM_LANDMARKS: int = GROUPS[-1].stop  # 61


def group_slice(name: str) -> slice:
    g = GROUP_BY_NAME[name]
    return slice(g.start, g.stop)


def point_group(index: int) -> Group:
    for g in GROUPS:
        if g.start <= index < g.stop:
            return g
    raise IndexError(index)


def _build_template() -> np.ndarray:
    """Canonical face. Origin = midpoint between pupils, x unit = inter-pupil
    distance D, +y down. Pupils are at (-0.5, 0) and (+0.5, 0)."""
    pts: List[Tuple[float, float]] = []

    # eyes: outer corner, upper-outer, upper-inner, inner corner, lower-inner, lower-outer
    eye_l = [(-0.75, 0.02), (-0.62, -0.06), (-0.38, -0.06), (-0.25, 0.02), (-0.38, 0.07), (-0.62, 0.07)]
    eye_r = [(-x, y) for x, y in eye_l]
    pts += eye_l + eye_r
    pts += [(-0.5, 0.0), (0.5, 0.0)]  # pupils

    # eyebrows: outer -> inner
    brow_l = [(-0.85, -0.33), (-0.67, -0.43), (-0.50, -0.46), (-0.33, -0.43), (-0.15, -0.36)]
    brow_r = [(-x, y) for x, y in brow_l]
    pts += brow_l + brow_r

    # nose: bridge top, bridge mid, tip, nostril L, nostril R, wing L, wing R
    pts += [(0.0, 0.0), (0.0, 0.35), (0.0, 0.70), (-0.14, 0.80), (0.14, 0.80), (-0.27, 0.74), (0.27, 0.74)]

    # lips outer (clockwise from left corner) and inner (L, top, R, bottom)
    pts += [(-0.38, 1.17), (-0.19, 1.08), (0.0, 1.05), (0.19, 1.08),
            (0.38, 1.17), (0.20, 1.28), (0.0, 1.32), (-0.20, 1.28)]
    pts += [(-0.32, 1.17), (0.0, 1.13), (0.32, 1.17), (0.0, 1.21)]

    # contour: jaw (left ear -> chin -> right ear, 13 pts) + forehead (right -> left, 5 pts)
    cy, rx, ry, p = 0.10, 1.08, 1.65, 2.4
    for th in np.linspace(0.0, np.pi, 13):
        c, s = np.cos(th), np.sin(th)
        x = -rx * np.sign(c) * abs(c) ** (2.0 / p)
        y = cy + ry * abs(s) ** (2.0 / p)
        pts.append((float(x), float(y)))
    for th in np.pi * np.array([0.85, 0.675, 0.5, 0.325, 0.15]):
        pts.append((float(-rx * np.cos(th)), float(cy - 1.25 * np.sin(th))))

    arr = np.asarray(pts, dtype=np.float32)
    assert len(arr) == NUM_LANDMARKS, (len(arr), NUM_LANDMARKS)
    return arr


TEMPLATE: np.ndarray = _build_template()
PUPIL_L, PUPIL_R = GROUP_BY_NAME["pupils"].start, GROUP_BY_NAME["pupils"].start + 1


# MediaPipe FaceMesh index for each semantic point, same order as GROUPS.
# (pupils use iris centres 468 / 473 when refine_landmarks=True)
MP_INDICES: List[int] = (
    [33, 160, 158, 133, 153, 144]            # eye_l  (picture-left eye)
    + [263, 387, 385, 362, 380, 373]         # eye_r  (picture-right eye)
    + [468, 473]                             # pupils
    + [70, 63, 105, 66, 107]                 # brow_l outer -> inner
    + [300, 293, 334, 296, 336]              # brow_r outer -> inner
    + [168, 6, 1, 98, 327, 129, 358]         # nose
    + [61, 37, 0, 267, 291, 314, 17, 84]     # lips outer
    + [78, 13, 308, 14]                      # lips inner
    + [234, 132, 58, 172, 150, 176, 152, 400, 379, 397, 288, 361, 454]  # jaw L -> R
    + [284, 297, 10, 67, 54]                 # forehead R -> L
)
assert len(MP_INDICES) == NUM_LANDMARKS


# --------------------------------------------------------------------------- #
@dataclass
class DetectedFace:
    index: int
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    all_landmarks: np.ndarray        # (NUM_LANDMARKS, 2) pixel coords, semantic order
    source: str = "haar"

    # convenient per-feature views (used by the selection dialog overlay)
    @property
    def eyes_pts(self) -> np.ndarray:
        return self.all_landmarks[0:12]

    @property
    def nose_pts(self) -> np.ndarray:
        return self.all_landmarks[group_slice("nose")]

    @property
    def lips_pts(self) -> np.ndarray:
        return self.all_landmarks[group_slice("lips_outer")]

    @property
    def contour_pts(self) -> np.ndarray:
        return self.all_landmarks[group_slice("contour")]


def fit_template(
    pupil_l: Sequence[float],
    pupil_r: Sequence[float],
    bbox: Optional[Tuple[int, int, int, int]] = None,
    img_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Place the canonical face on an image given the two pupils (picture-left
    first). The bbox, when given, only gently adjusts width/height."""
    pl = np.asarray(pupil_l, dtype=np.float32)
    pr = np.asarray(pupil_r, dtype=np.float32)
    if pl[0] > pr[0]:
        pl, pr = pr, pl
    d_vec = pr - pl
    D = max(float(np.linalg.norm(d_vec)), 1.0)
    ang = float(np.arctan2(d_vec[1], d_vec[0]))
    c, s = np.cos(ang), np.sin(ang)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    center = 0.5 * (pl + pr)

    sx = sy = 1.0
    if bbox is not None:
        x, y, w, h = bbox
        sx = float(np.clip(w / (2.2 * D), 0.9, 1.15))
        # chin should land near the bottom of the box
        sy = float(np.clip((y + h - center[1]) / (1.75 * D), 0.85, 1.2))

    local = TEMPLATE * np.array([sx, sy], dtype=np.float32) * D
    pts = local @ rot.T + center
    if img_size is not None:
        w_img, h_img = img_size
        pts[:, 0] = np.clip(pts[:, 0], 0, w_img - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, h_img - 1)
    return pts.astype(np.float32)


class FaceFeatureDetector:
    """Detects faces and returns the semantic landmark set (see GROUPS)."""

    def __init__(self, max_num_faces: int = 8):
        self.max_num_faces = max_num_faces
        self._mp_mesh = None
        self._haar_face = None
        self._haar_eye = None
        self._haar_eye_glasses = None

        if HAS_MP_SOLUTIONS:
            self._mp_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=max_num_faces,
                refine_landmarks=True,
                min_detection_confidence=0.5,
            )
        else:
            cv_data = cv2.data.haarcascades
            self._haar_face = cv2.CascadeClassifier(cv_data + "haarcascade_frontalface_default.xml")
            self._haar_eye = cv2.CascadeClassifier(cv_data + "haarcascade_eye.xml")
            self._haar_eye_glasses = cv2.CascadeClassifier(cv_data + "haarcascade_eye_tree_eyeglasses.xml")

    @property
    def backend_name(self) -> str:
        return "MediaPipe" if self._mp_mesh is not None else "OpenCV Haar"

    def detect_faces(self, bgr_image: np.ndarray) -> List[DetectedFace]:
        if self._mp_mesh is not None:
            return self._detect_mediapipe(bgr_image)
        return self._detect_haar(bgr_image)

    # ------------------------------------------------------------------ #
    def _detect_mediapipe(self, bgr_image: np.ndarray) -> List[DetectedFace]:
        h, w = bgr_image.shape[:2]
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        results = self._mp_mesh.process(rgb)
        if not results.multi_face_landmarks:
            return []

        faces: List[DetectedFace] = []
        for idx, face_lms in enumerate(results.multi_face_landmarks):
            raw = np.array([(lm.x * w, lm.y * h) for lm in face_lms.landmark], dtype=np.float32)
            xs, ys = raw[:, 0], raw[:, 1]
            x0, y0 = max(0, int(xs.min())), max(0, int(ys.min()))
            x1, y1 = min(w - 1, int(xs.max())), min(h - 1, int(ys.max()))

            pts = np.zeros((NUM_LANDMARKS, 2), dtype=np.float32)
            for i, mp_i in enumerate(MP_INDICES):
                if mp_i < len(raw):
                    pts[i] = raw[mp_i]
            if len(raw) < 478:  # no iris landmarks -> pupil = eye centre
                pts[PUPIL_L] = pts[group_slice("eye_l")].mean(axis=0)
                pts[PUPIL_R] = pts[group_slice("eye_r")].mean(axis=0)

            faces.append(
                DetectedFace(idx, (x0, y0, max(1, x1 - x0), max(1, y1 - y0)), pts, source="mediapipe")
            )
        return faces

    # ------------------------------------------------------------------ #
    def _find_eye_pair(
        self, gray: np.ndarray, box: Tuple[int, int, int, int]
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Return (pupil_left, pupil_right) in image coords, or None."""
        x, y, fw, fh = box
        top, bottom = int(fh * 0.12), int(fh * 0.62)
        roi = cv2.equalizeHist(gray[y + top : y + bottom, x : x + fw])
        min_sz = (max(8, int(fw * 0.12)), max(8, int(fw * 0.08)))
        mid_x = x + fw * 0.5

        cands: List[Tuple[float, float, float]] = []  # (cx, cy, area) in image coords
        for cascade in (self._haar_eye, self._haar_eye_glasses):
            if cascade is None or cascade.empty():
                continue
            for (ex, ey, ew, eh) in cascade.detectMultiScale(roi, 1.08, 4, minSize=min_sz):
                if ew > fw * 0.5:
                    continue
                cands.append((x + ex + ew / 2.0, y + top + ey + eh / 2.0, float(ew * eh)))
            if any(c[0] < mid_x for c in cands) and any(c[0] >= mid_x for c in cands):
                break  # found something on each side, no need for the glasses cascade

        left = [c for c in cands if c[0] < mid_x]
        right = [c for c in cands if c[0] >= mid_x]
        best, best_score = None, -1e9
        for l in left:
            for r in right:
                dx, dy = r[0] - l[0], abs(r[1] - l[1])
                if not (0.25 * fw <= dx <= 0.70 * fw) or dy > 0.20 * fw:
                    continue
                score = (l[2] + r[2]) / float(fw * fw) - 2.0 * dy / fw
                if score > best_score:
                    best, best_score = (l, r), score
        if best is None:
            return None
        l, r = best
        return np.array([l[0], l[1]], np.float32), np.array([r[0], r[1]], np.float32)

    def _detect_haar(self, bgr_image: np.ndarray) -> List[DetectedFace]:
        h, w = bgr_image.shape[:2]
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        rects = self._haar_face.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
        if len(rects) == 0:  # second, more permissive pass
            eq = cv2.equalizeHist(gray)
            rects = self._haar_face.detectMultiScale(eq, scaleFactor=1.05, minNeighbors=3, minSize=(48, 48))
        if len(rects) == 0:
            return []

        rects = sorted(rects, key=lambda r: -int(r[2]) * int(r[3]))[: self.max_num_faces]
        faces: List[DetectedFace] = []
        for idx, (x, y, fw, fh) in enumerate(rects):
            x, y, fw, fh = int(x), int(y), int(fw), int(fh)
            pair = self._find_eye_pair(gray, (x, y, fw, fh))
            if pair is None:  # sensible default eye positions inside the face box
                pl = np.array([x + fw * 0.30, y + fh * 0.40], np.float32)
                pr = np.array([x + fw * 0.70, y + fh * 0.40], np.float32)
            else:
                pl, pr = pair
            pts = fit_template(pl, pr, bbox=(x, y, fw, fh), img_size=(w, h))
            faces.append(DetectedFace(idx, (x, y, fw, fh), pts, source="haar"))
        return faces

    # ------------------------------------------------------------------ #
    @staticmethod
    def draw_thin_white_overlay(bgr_image: np.ndarray, face: DetectedFace, thickness: int = 1) -> np.ndarray:
        """Draws a thin white outline of eyes, brows, nose, lips and contour."""
        overlay = bgr_image.copy()
        white = (255, 255, 255)
        pts = face.all_landmarks
        for g in GROUPS:
            gp = pts[g.start : g.stop]
            for loop in g.loops:
                poly = gp[list(loop)].astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(overlay, [poly], True, white, thickness, cv2.LINE_AA)
            for line in g.lines:
                poly = gp[list(line)].astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(overlay, [poly], False, white, thickness, cv2.LINE_AA)
        for p in pts[PUPIL_L : PUPIL_R + 1]:
            cv2.circle(overlay, (int(p[0]), int(p[1])), 2, white, -1, cv2.LINE_AA)
        return overlay
