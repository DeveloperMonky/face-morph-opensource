"""Interactive editor for the face mesh of one image (click + drag vertices)."""
from typing import List, Optional

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from scipy.spatial import Delaunay

from face_detector import GROUPS, point_group
from i18n_manager import IniTranslator

HIT_RADIUS_PX = 14.0      # how close (screen px) the cursor must be to grab a vertex
MIN_ZOOM, MAX_ZOOM = 0.5, 16.0


class MeshEditCanvas(QWidget):
    """Shows the image with the landmark mesh on top; vertices can be dragged.

    Mouse: left drag = move vertex | wheel = zoom | right/middle drag = pan | double click = reset view.
    Points are stored in *image pixel* coordinates.
    """

    points_changed = Signal()

    def __init__(self, image_bgr: np.ndarray, points: np.ndarray, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(520, 460)
        self.setCursor(Qt.CursorShape.ArrowCursor)

        rgb = np.ascontiguousarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        h, w = rgb.shape[:2]
        self._img_w, self._img_h = w, h
        self._pixmap = QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy())

        self.points = np.asarray(points, dtype=np.float32).copy()
        self.show_triangles = True
        self._undo: List[np.ndarray] = []

        self._zoom = 1.0          # multiplier on top of "fit to widget"
        self._pan = QPointF(0, 0)  # screen-space offset of the image centre
        self._hover: Optional[int] = None
        self._drag: Optional[int] = None
        self._panning = False
        self._last_pos = QPointF()

    # ---------------- view transform ---------------- #
    def _fit_scale(self) -> float:
        return min(self.width() / self._img_w, self.height() / self._img_h) * 0.96

    def _scale(self) -> float:
        return self._fit_scale() * self._zoom

    def _origin(self) -> QPointF:
        s = self._scale()
        return QPointF(
            (self.width() - self._img_w * s) / 2.0 + self._pan.x(),
            (self.height() - self._img_h * s) / 2.0 + self._pan.y(),
        )

    def _to_screen(self, p) -> QPointF:
        o, s = self._origin(), self._scale()
        return QPointF(o.x() + float(p[0]) * s, o.y() + float(p[1]) * s)

    def _to_image(self, pos: QPointF) -> np.ndarray:
        o, s = self._origin(), self._scale()
        return np.array([(pos.x() - o.x()) / s, (pos.y() - o.y()) / s], dtype=np.float32)

    def reset_view(self) -> None:
        self._zoom, self._pan = 1.0, QPointF(0, 0)
        self.update()

    # ---------------- public API ---------------- #
    def set_points(self, pts: np.ndarray, record_undo: bool = True) -> None:
        if record_undo:
            self._push_undo()
        self.points = np.asarray(pts, dtype=np.float32).copy()
        self.points_changed.emit()
        self.update()

    def set_show_triangles(self, on: bool) -> None:
        self.show_triangles = on
        self.update()

    def can_undo(self) -> bool:
        return bool(self._undo)

    def undo(self) -> None:
        if self._undo:
            self.points = self._undo.pop()
            self.points_changed.emit()
            self.update()

    def _push_undo(self) -> None:
        self._undo.append(self.points.copy())
        if len(self._undo) > 100:
            self._undo.pop(0)

    # ---------------- hit testing ---------------- #
    def _nearest(self, pos: QPointF) -> Optional[int]:
        o, s = self._origin(), self._scale()
        scr = self.points * s + np.array([o.x(), o.y()], dtype=np.float32)
        d = np.hypot(scr[:, 0] - pos.x(), scr[:, 1] - pos.y())
        i = int(np.argmin(d))
        return i if d[i] <= HIT_RADIUS_PX else None

    # ---------------- painting ---------------- #
    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor(10, 10, 12))

        o, s = self._origin(), self._scale()
        target = QRectF(o.x(), o.y(), self._img_w * s, self._img_h * s)
        p.drawPixmap(target, self._pixmap, QRectF(self._pixmap.rect()))

        # triangulation of the current mesh (informative: shows how the warp will be cut)
        if self.show_triangles and len(self.points) >= 3:
            try:
                tri = Delaunay(self.points).simplices
                p.setPen(QPen(QColor(255, 255, 255, 55), 1))
                for a, b, c in tri:
                    poly = QPolygonF([self._to_screen(self.points[a]),
                                      self._to_screen(self.points[b]),
                                      self._to_screen(self.points[c])])
                    p.drawPolygon(poly)
            except Exception:
                pass

        # feature outlines
        for g in GROUPS:
            gp = self.points[g.start : g.stop]
            p.setPen(QPen(QColor(*g.color, 235), 1.6))
            for loop in g.loops:
                pts = [self._to_screen(gp[i]) for i in loop]
                p.drawPolygon(QPolygonF(pts))
            for line in g.lines:
                pts = [self._to_screen(gp[i]) for i in line]
                p.drawPolyline(QPolygonF(pts))

        # vertices
        for i, pt in enumerate(self.points):
            g = point_group(i)
            c = self._to_screen(pt)
            active = i == self._drag or (self._drag is None and i == self._hover)
            r = 6.5 if active else 4.0
            p.setPen(QPen(QColor(0, 0, 0, 220), 1.5))
            p.setBrush(QBrush(QColor(255, 255, 255) if active else QColor(*g.color)))
            p.drawEllipse(c, r, r)

        p.end()

    # ---------------- interaction ---------------- #
    def mousePressEvent(self, e) -> None:
        pos = e.position()
        if e.button() == Qt.MouseButton.LeftButton:
            idx = self._nearest(pos)
            if idx is not None:
                self._push_undo()
                self._drag = idx
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
            else:
                self._panning = True  # dragging empty space pans, handy when zoomed in
                self.setCursor(Qt.CursorShape.SizeAllCursor)
        elif e.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._panning = True
            self.setCursor(Qt.CursorShape.SizeAllCursor)
        self._last_pos = pos
        self.update()

    def mouseMoveEvent(self, e) -> None:
        pos = e.position()
        if self._drag is not None:
            q = self._to_image(pos)
            q[0] = float(np.clip(q[0], 0, self._img_w - 1))
            q[1] = float(np.clip(q[1], 0, self._img_h - 1))
            self.points[self._drag] = q
            self.points_changed.emit()
        elif self._panning:
            d = pos - self._last_pos
            self._pan += QPointF(d.x(), d.y())
        else:
            h = self._nearest(pos)
            if h != self._hover:
                self._hover = h
                self.setCursor(Qt.CursorShape.OpenHandCursor if h is not None else Qt.CursorShape.ArrowCursor)
        self._last_pos = pos
        self.update()

    def mouseReleaseEvent(self, _e) -> None:
        self._drag = None
        self._panning = False
        self.setCursor(
            Qt.CursorShape.OpenHandCursor if self._hover is not None else Qt.CursorShape.ArrowCursor
        )
        self.update()

    def mouseDoubleClickEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.LeftButton and self._nearest(e.position()) is None:
            self.reset_view()

    def wheelEvent(self, e) -> None:
        steps = e.angleDelta().y() / 120.0
        if steps == 0:
            return
        pos = e.position()
        before = self._to_image(pos)
        self._zoom = float(np.clip(self._zoom * (1.18 ** steps), MIN_ZOOM, MAX_ZOOM))
        # keep the image point under the cursor fixed
        after_screen = self._to_screen(before)
        self._pan += QPointF(pos.x() - after_screen.x(), pos.y() - after_screen.y())
        self.update()


class FaceMeshEditorDialog(QDialog):
    """Modal editor. After exec() == Accepted read `result_points`."""

    def __init__(
        self,
        image_bgr: np.ndarray,
        points: np.ndarray,
        default_points: np.ndarray,
        filename: str,
        translator: IniTranslator,
        parent=None,
    ):
        super().__init__(parent)
        self.t = translator
        self.default_points = np.asarray(default_points, dtype=np.float32).copy()
        self.result_points = np.asarray(points, dtype=np.float32).copy()

        self.setWindowTitle(self.t.t("Editor", "title", filename=filename))
        self.resize(980, 760)

        root = QVBoxLayout(self)
        hint = QLabel(self.t.t("Editor", "hint"))
        hint.setWordWrap(True)
        root.addWidget(hint)

        self.canvas = MeshEditCanvas(image_bgr, points, self)
        self.canvas.points_changed.connect(self._refresh_buttons)
        root.addWidget(self.canvas, stretch=1)

        row = QHBoxLayout()
        self.btn_undo = QPushButton(self.t.t("Editor", "btn_undo"))
        self.btn_undo.clicked.connect(self.canvas.undo)
        self.btn_reset = QPushButton(self.t.t("Editor", "btn_reset"))
        self.btn_reset.clicked.connect(self._reset_auto)
        self.btn_view = QPushButton(self.t.t("Editor", "btn_reset_view"))
        self.btn_view.clicked.connect(self.canvas.reset_view)
        self.chk_tri = QCheckBox(self.t.t("Editor", "show_triangles"))
        self.chk_tri.setChecked(True)
        self.chk_tri.toggled.connect(self.canvas.set_show_triangles)

        self.btn_cancel = QPushButton(self.t.t("Editor", "btn_cancel"))
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_save = QPushButton(self.t.t("Editor", "btn_save"))
        self.btn_save.setDefault(True)
        self.btn_save.clicked.connect(self._save)

        for w in (self.btn_undo, self.btn_reset, self.btn_view, self.chk_tri):
            row.addWidget(w)
        row.addStretch()
        row.addWidget(self.btn_cancel)
        row.addWidget(self.btn_save)
        root.addLayout(row)
        self._refresh_buttons()

    def _refresh_buttons(self) -> None:
        self.btn_undo.setEnabled(self.canvas.can_undo())

    def _reset_auto(self) -> None:
        self.canvas.set_points(self.default_points, record_undo=True)

    def _save(self) -> None:
        self.result_points = self.canvas.points.copy()
        self.accept()
