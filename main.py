import html
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional

# Hard cap on decoded image size. Must be set BEFORE cv2 is imported (decompression-bomb guard).
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(80_000_000))

import cv2
import numpy as np
from PySide6.QtCore import QByteArray, QElapsedTimer, QMimeData, Qt, QTimer, Signal
from PySide6.QtGui import (
    QDrag,
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QFontMetrics,
    QImage,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from canvas_dialog import CanvasDialog
from canvas_fit import (
    CanvasSpec,
    FittedLayer,
    adaptive_size,
    fit_image_to_canvas,
    ratio_text,
)
from face_detector import DetectedFace, FaceFeatureDetector
from gpu_morpher import GpuFaceMorpher
from i18n_manager import IniTranslator
from image_io import ImageLoadError, load_image
from mesh_editor import FaceMeshEditorDialog
from mui_icons import SVG_DELETE, SVG_EDIT, SVG_MOON, SVG_SUN, SVG_TRANSLATE, load_app_icon, render_svg_icon

MIN_FACES = 2
MAX_IMAGES = 60
MIME_SLOT_INDEX = "application/x-facemorph-slot-index"
APP_USER_MODEL_ID = "NetTurner.FaceMorphing.2026.12"  # Windows: own taskbar identity (icon)
# Folder with main.py (or the PyInstaller bundle) -> locales, icon.png
BASE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))


def plain_tooltip(text: str) -> str:
    """Tooltips auto-detect rich text; file names are untrusted, so force escaped plain text."""
    return f"<p style='white-space:pre'>{html.escape(text)}</p>"


def parse_slot_index(mime: QMimeData) -> Optional[int]:
    """Drag payload may come from any app -> never trust it."""
    try:
        return int(bytes(mime.data(MIME_SLOT_INDEX)).decode("ascii"))
    except (ValueError, UnicodeDecodeError):
        return None


def show_message(parent, icon: QMessageBox.Icon, title: str, text: str) -> None:
    box = QMessageBox(parent)
    box.setIcon(icon)
    box.setWindowTitle(title)
    box.setTextFormat(Qt.TextFormat.PlainText)  # no HTML rendering of file names / error texts
    box.setText(text)
    box.exec()


class MultiFaceSelectionDialog(QDialog):
    """Modal UI to choose reference face when >1 face is detected, showing thin white feature overlays."""

    def __init__(
        self,
        image_bgr: np.ndarray,
        faces: List[DetectedFace],
        translator: IniTranslator,
        filename: str = "",
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle(translator.t("Detection", "multiple_faces_title", filename=filename))
        self.resize(920, 640)
        self.setMinimumSize(920, 640)
        self.image_bgr = image_bgr
        self.faces = faces
        self.translator = translator
        self.selected_index = 0

        layout = QHBoxLayout(self)

        self.preview_label = QLabel()
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(480, 440)
        self.preview_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        layout.addWidget(self.preview_label, stretch=3)

        right_panel = QVBoxLayout()
        prompt = QLabel(translator.t("Detection", "multiple_faces_prompt"))
        prompt.setWordWrap(True)
        right_panel.addWidget(prompt)

        features_info = QLabel(
            f"• {translator.t('Detection', 'feature_eyes')}\n"
            f"• {translator.t('Detection', 'feature_nose')}\n"
            f"• {translator.t('Detection', 'feature_lips')}\n"
            f"• {translator.t('Detection', 'feature_contour')}"
        )
        right_panel.addWidget(features_info)

        self.btn_group = QButtonGroup(self)
        for i, _face in enumerate(faces):
            rb = QRadioButton(f"Face #{i + 1}")
            if i == 0:
                rb.setChecked(True)
            self.btn_group.addButton(rb, i)
            right_panel.addWidget(rb)

        self.btn_group.idToggled.connect(self._on_choice_changed)
        right_panel.addStretch()

        confirm_btn = QPushButton(translator.t("Detection", "btn_confirm_face"))
        confirm_btn.clicked.connect(self.accept)
        right_panel.addWidget(confirm_btn)

        layout.addLayout(right_panel, stretch=1)
        self._update_overlay_preview(0)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_overlay_preview(self.selected_index)

    def _on_choice_changed(self, face_id: int, checked: bool) -> None:
        if checked:
            self.selected_index = face_id
            self._update_overlay_preview(face_id)

    def _update_overlay_preview(self, face_id: int) -> None:
        overlaid = FaceFeatureDetector.draw_thin_white_overlay(self.image_bgr, self.faces[face_id], thickness=1)
        rgb = cv2.cvtColor(overlaid, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        target_size = self.preview_label.contentsRect().size()
        if target_size.width() < 10 or target_size.height() < 10:
            target_size = self.preview_label.size()
        pix = QPixmap.fromImage(qimg).scaled(
            target_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview_label.setPixmap(pix)


class DropZoneFrame(QFrame):
    """Central viewport & drop zone. Click opens file dialog only when 0 images are loaded."""

    clicked_empty = Signal()
    files_dropped = Signal(list)
    resized = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setObjectName("DropZone")
        self.has_loaded_images = False
        self._press_pos = None

    def set_has_loaded_images(self, loaded: bool) -> None:
        self.has_loaded_images = loaded
        self.setCursor(Qt.CursorShape.ArrowCursor if loaded else Qt.CursorShape.PointingHandCursor)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.resized.emit()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._press_pos = event.pos()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if (
            not self.has_loaded_images
            and event.button() == Qt.MouseButton.LeftButton
            and self._press_pos is not None
            and (event.pos() - self._press_pos).manhattanLength() < 8
        ):
            self.clicked_empty.emit()
        self._press_pos = None
        super().mouseReleaseEvent(event)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.files_dropped.emit(paths)
        event.acceptProposedAction()


class ElidedPathLabel(QLabel):
    """QLabel that elides long file paths in the middle without forcing horizontal overflow."""

    def __init__(self, full_path: str, parent=None):
        super().__init__(parent)
        self._full_path = full_path
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setToolTip(plain_tooltip(full_path))
        self._update_elide()

    def set_full_path(self, full_path: str) -> None:
        self._full_path = full_path
        self.setToolTip(plain_tooltip(full_path))
        self._update_elide()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_elide()

    def _update_elide(self) -> None:
        avail = max(40, self.width() - 4)
        fm = QFontMetrics(self.font())
        self.setText(fm.elidedText(self._full_path, Qt.TextElideMode.ElideMiddle, avail))


class ImageSlotCard(QFrame):
    """Single image slot with thumbnail, filename, elided full path, top-right delete icon, and drag reorder."""

    delete_requested = Signal(int)
    edit_requested = Signal(int)
    reorder_requested = Signal(int, int)  # (from_index, to_index)
    files_dropped = Signal(list)

    def __init__(
        self,
        index: int,
        image_bgr: np.ndarray,
        filename: str,
        full_path: str,
        icon_color: str,
        edit_tooltip: str = "",
        parent=None,
    ):
        super().__init__(parent)
        self.index = index
        self.full_path = full_path
        self._drag_start_pos = None
        self.setObjectName("ImageSlotCard")
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setAcceptDrops(True)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(4)

        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(6)

        # Thumbnail
        thumb_lbl = QLabel()
        thumb_lbl.setFixedSize(48, 48)
        thumb_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        thumb_lbl.setPixmap(
            QPixmap.fromImage(qimg).scaled(
                48, 48, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
        )
        top_row.addWidget(thumb_lbl)

        # Pencil (edit mesh) button overlaid on the thumbnail's top-right corner
        edit_btn = QPushButton(thumb_lbl)
        edit_btn.setObjectName("SlotEditBtn")
        edit_btn.setFixedSize(20, 20)
        edit_btn.setIcon(render_svg_icon(SVG_EDIT, color="#ffffff", size=12))
        edit_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        edit_btn.setToolTip(edit_tooltip)
        edit_btn.move(thumb_lbl.width() - edit_btn.width(), 0)
        edit_btn.clicked.connect(lambda: self.edit_requested.emit(self.index))

        # Filename + elided dim gray full path underneath
        info_col = QVBoxLayout()
        info_col.setContentsMargins(0, 0, 0, 0)
        info_col.setSpacing(2)

        name_lbl = QLabel(f"{index + 1}. {filename}")
        name_lbl.setObjectName("SlotFileName")
        name_lbl.setMinimumWidth(0)
        name_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        name_lbl.setTextFormat(Qt.TextFormat.PlainText)
        name_lbl.setToolTip(plain_tooltip(filename))

        path_lbl = ElidedPathLabel(full_path)
        path_lbl.setObjectName("SlotFullPath")

        info_col.addWidget(name_lbl)
        info_col.addWidget(path_lbl)
        top_row.addLayout(info_col, stretch=1)

        # Top-right trash button using Material Icon SVG
        del_btn = QPushButton()
        del_btn.setObjectName("SlotDeleteBtn")
        del_btn.setFixedSize(26, 26)
        del_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        del_btn.setIcon(render_svg_icon(SVG_DELETE, color=icon_color, size=16))
        del_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        del_btn.clicked.connect(lambda: self.delete_requested.emit(self.index))
        top_row.addWidget(del_btn, alignment=Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)

        outer.addLayout(top_row)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_start_pos = event.pos()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if not (event.buttons() & Qt.MouseButton.LeftButton) or self._drag_start_pos is None:
            return
        if (event.pos() - self._drag_start_pos).manhattanLength() < 10:
            return
        drag = QDrag(self)
        mime = QMimeData()
        mime.setData(MIME_SLOT_INDEX, QByteArray(str(self.index).encode("utf-8")))
        drag.setMimeData(mime)
        drag.exec(Qt.DropAction.MoveAction)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasFormat(MIME_SLOT_INDEX) or event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        if event.mimeData().hasFormat(MIME_SLOT_INDEX) or event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        mime = event.mimeData()
        if mime.hasFormat(MIME_SLOT_INDEX):
            src_idx = parse_slot_index(mime)
            if src_idx is not None and src_idx != self.index:
                self.reorder_requested.emit(src_idx, self.index)
            event.acceptProposedAction()
        elif mime.hasUrls():  # files dropped on top of a card used to be silently ignored
            paths = [u.toLocalFile() for u in mime.urls() if u.isLocalFile()]
            if paths:
                self.files_dropped.emit(paths)
            event.acceptProposedAction()


class ImageSlotListWidget(QScrollArea):
    """Scrollable list below sliders supporting both external file drop and internal drag-and-drop reorder."""

    files_dropped = Signal(list)
    slot_deleted = Signal(int)
    slot_edit_requested = Signal(int)
    slot_reordered = Signal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self.setAcceptDrops(True)
        self.setObjectName("ImageListScroll")

        self._container = QWidget()
        self._container.setMinimumWidth(0)
        self._container.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._container.setAcceptDrops(True)
        self._vbox = QVBoxLayout(self._container)
        self._vbox.setContentsMargins(4, 4, 4, 4)
        self._vbox.setSpacing(6)
        self._vbox.addStretch()
        self.setWidget(self._container)

    def set_slots(self, items, icon_color: str, edit_tooltip: str = "") -> None:
        while self._vbox.count() > 0:
            item = self._vbox.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        for idx, (img, fname, fpath) in enumerate(items):
            card = ImageSlotCard(idx, img, fname, fpath, icon_color=icon_color, edit_tooltip=edit_tooltip)
            card.delete_requested.connect(self.slot_deleted.emit)
            card.edit_requested.connect(self.slot_edit_requested.emit)
            card.reorder_requested.connect(self.slot_reordered.emit)
            card.files_dropped.connect(self.files_dropped.emit)
            self._vbox.addWidget(card)

        self._vbox.addStretch()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls() or event.mimeData().hasFormat(MIME_SLOT_INDEX):
            event.acceptProposedAction()

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        if event.mimeData().hasUrls() or event.mimeData().hasFormat(MIME_SLOT_INDEX):
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        if event.mimeData().hasUrls():
            paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
            if paths:
                self.files_dropped.emit(paths)
            event.acceptProposedAction()
        elif event.mimeData().hasFormat(MIME_SLOT_INDEX):
            src_idx = parse_slot_index(event.mimeData())
            count = max(0, self._vbox.count() - 1)
            if src_idx is not None and count > 0 and src_idx != count - 1:
                self.slot_reordered.emit(src_idx, count - 1)
            event.acceptProposedAction()


@dataclass
class Slot:
    """One loaded photo. A single list of Slots replaces the 5 parallel lists that had to be
    kept in sync by hand (a classic source of bugs on delete / reorder)."""

    image: np.ndarray
    landmarks: np.ndarray        # editable (what the morpher uses), image-pixel coords
    auto_landmarks: np.ndarray   # original detection, for 'reset'
    name: str
    path: str
    fingerprint: str             # hash of the pixels -> duplicate detection
    fitted: Optional[FittedLayer] = None  # cache: photo placed on the canvas


class FaceMorphingWindow(QMainWindow):
    def __init__(self, translator: IniTranslator, canvas_spec: CanvasSpec):
        super().__init__()
        self.base_dir = BASE_DIR
        self.translator = translator
        self.canvas_spec = canvas_spec
        self.detector = FaceFeatureDetector()

        self.slots: List[Slot] = []
        cw, ch = self._target_canvas_size()
        self.morpher = GpuFaceMorpher(width=cw, height=ch, bg_bgr=canvas_spec.bg_bgr)
        self._fit_key = (cw, ch, canvas_spec.bg_bgr)

        self.dark_mode = True
        self.is_playing = False
        self.current_time = 0.0
        self._clock = QElapsedTimer()

        self.setWindowTitle(self.translator.t("UI", "app_title"))
        self.setWindowIcon(load_app_icon(self.base_dir))
        self._apply_initial_geometry()

        self._build_ui()
        self._apply_theme()

        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._on_tick)

    def _apply_initial_geometry(self) -> None:
        screen = QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen else None
        if avail:
            target_w = min(1280, max(1020, int(avail.width() * 0.85)))
            target_h = min(820, max(660, int(avail.height() * 0.85)))
            min_w = min(980, avail.width())
            min_h = min(620, avail.height())
            self.setMinimumSize(min_w, min_h)
            self.resize(target_w, target_h)
        else:
            self.setMinimumSize(980, 620)
            self.resize(1180, 760)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        # Top bar: Language icon + selector + Sun/Moon theme toggle + GPU status
        top_bar = QHBoxLayout()
        self.lang_icon_lbl = QLabel()
        self.lang_label = QLabel(self.translator.t("UI", "lang_label") + ":")
        self.lang_combo = QComboBox()
        self.lang_combo.addItem("English", "en")
        self.lang_combo.addItem("Español", "es")
        self.lang_combo.addItem("Português (Brasil)", "pt_br")
        self.lang_combo.setCurrentIndex(max(0, self.lang_combo.findData(self.translator.lang)))
        self.lang_combo.currentIndexChanged.connect(self._on_language_changed)

        self.theme_btn = QPushButton()
        self.theme_btn.clicked.connect(self._toggle_theme)

        backend_txt = "GPU (ModernGL)" if self.morpher.use_gpu else "CPU Fallback"
        self.gpu_badge = QLabel(f"Compute: {backend_txt} | Detector: {self.detector.backend_name}")

        top_bar.addWidget(self.lang_icon_lbl)
        top_bar.addWidget(self.lang_label)
        top_bar.addWidget(self.lang_combo)
        top_bar.addWidget(self.theme_btn)
        top_bar.addStretch()
        top_bar.addWidget(self.gpu_badge)
        root.addLayout(top_bar)

        # Main split: Top-Left (Viewport/Drop) | Right (Sliders + Image Slots List below)
        main_split = QHBoxLayout()

        left_widget = QWidget()
        left_widget.setMinimumWidth(0)
        left_col = QVBoxLayout(left_widget)
        left_col.setContentsMargins(0, 0, 0, 0)

        self.drop_zone = DropZoneFrame()
        self.drop_zone.clicked_empty.connect(self._open_file_dialog)
        self.drop_zone.files_dropped.connect(self._handle_paths)
        self.drop_zone.resized.connect(self._on_drop_zone_resized)

        drop_layout = QVBoxLayout(self.drop_zone)
        drop_layout.setContentsMargins(8, 8, 8, 8)
        self.drop_label = QLabel(self.translator.t("UI", "drop_hint"))
        self.drop_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.drop_label.setWordWrap(True)
        self.drop_label.setMinimumWidth(0)
        self.drop_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        drop_layout.addWidget(self.drop_label)
        left_col.addWidget(self.drop_zone, stretch=4)

        action_row = QHBoxLayout()
        self.btn_browse = QPushButton(self.translator.t("UI", "btn_browse"))
        self.btn_browse.clicked.connect(self._open_file_dialog)
        self.btn_clear = QPushButton(self.translator.t("UI", "btn_clear"))
        self.btn_clear.clicked.connect(self._clear_faces)
        self.btn_play = QPushButton(self.translator.t("UI", "btn_play"))
        self.btn_play.clicked.connect(self._toggle_play)
        action_row.addWidget(self.btn_browse)
        action_row.addWidget(self.btn_clear)
        action_row.addWidget(self.btn_play)
        self.btn_canvas = QPushButton(self.translator.t("Canvas", "btn_canvas"))
        self.btn_canvas.clicked.connect(self._change_canvas)
        action_row.addWidget(self.btn_canvas)
        left_col.addLayout(action_row)

        self.status_label = QLabel(self.translator.t("UI", "min_images_status", count=0))
        left_col.addWidget(self.status_label)
        self.canvas_label = QLabel()
        self.canvas_label.setTextFormat(Qt.TextFormat.PlainText)
        left_col.addWidget(self.canvas_label)

        main_split.addWidget(left_widget, stretch=3)

        # Right side: Sliders on top, Image Slots List below sliders
        right_widget = QWidget()
        right_widget.setMinimumWidth(290)
        right_col = QVBoxLayout(right_widget)
        right_col.setContentsMargins(12, 0, 0, 0)

        self.lbl_speed = QLabel()
        self.slider_speed = QSlider(Qt.Orientation.Horizontal)
        self.slider_speed.setRange(2, 50)
        self.slider_speed.setValue(10)
        self.slider_speed.valueChanged.connect(self._refresh_slider_labels)
        right_col.addWidget(self.lbl_speed)
        right_col.addWidget(self.slider_speed)

        self.lbl_duration = QLabel()
        self.slider_duration = QSlider(Qt.Orientation.Horizontal)
        self.slider_duration.setRange(5, 50)
        self.slider_duration.setValue(10)
        self.slider_duration.valueChanged.connect(self._refresh_slider_labels)
        right_col.addWidget(self.lbl_duration)
        right_col.addWidget(self.slider_duration)

        self.lbl_scrub = QLabel()
        self.slider_scrub = QSlider(Qt.Orientation.Horizontal)
        self.slider_scrub.setRange(0, 1000)
        self.slider_scrub.setValue(0)
        self.slider_scrub.sliderMoved.connect(self._on_scrub_moved)
        right_col.addWidget(self.lbl_scrub)
        right_col.addWidget(self.slider_scrub)

        # Image slots list below sliders
        self.slot_list = ImageSlotListWidget()
        self.slot_list.files_dropped.connect(self._handle_paths)
        self.slot_list.slot_deleted.connect(self._delete_slot)
        self.slot_list.slot_edit_requested.connect(self._edit_slot)
        self.slot_list.slot_reordered.connect(self._reorder_slots)
        right_col.addWidget(self.slot_list, stretch=1)

        self.btn_export = QPushButton(self.translator.t("UI", "btn_render"))
        self.btn_export.clicked.connect(self._export_video)
        right_col.addWidget(self.btn_export)

        main_split.addWidget(right_widget, stretch=2)
        root.addLayout(main_split)

        self._refresh_slider_labels()
        self._sync_drop_click_state()
        self._update_canvas_label()

    def _on_drop_zone_resized(self) -> None:
        if len(self.slots) >= 1:
            self._render_current_time()

    def _sync_drop_click_state(self) -> None:
        has_imgs = len(self.slots) > 0
        self.drop_zone.set_has_loaded_images(has_imgs)

    def _refresh_slider_labels(self) -> None:
        spd = self.slider_speed.value() / 10.0
        dur = self.slider_duration.value() / 10.0
        pct = self.slider_scrub.value() / 10.0
        self.lbl_speed.setText(f"{self.translator.t('Sliders', 'transition_speed')}: {spd:.1f}x")
        self.lbl_duration.setText(f"{self.translator.t('Sliders', 'face_duration')}: {dur:.1f}s")
        self.lbl_scrub.setText(f"{self.translator.t('Sliders', 'timeline_scrub')}: {pct:.1f}%")

    def _apply_theme(self) -> None:
        if self.dark_mode:
            fg = "#f5f5f5"
            dim_gray = "#8e8e98"
            self.setStyleSheet("""
                QMainWindow, QWidget { background-color: #000000; color: #f5f5f5; font-size: 13px; }
                QFrame#DropZone { border: 2px dashed #ba3a46; border-radius: 8px; background-color: #0c0c0e; }
                QScrollArea#ImageListScroll { border: 1px solid #26262e; border-radius: 6px; background-color: #08080a; }
                QFrame#ImageSlotCard { border: 1px solid #26262e; border-radius: 6px; background-color: #111116; }
                QLabel#SlotFileName { color: #f5f5f5; font-weight: bold; background-color: transparent;}
                QLabel#SlotFullPath { color: #8e8e98; font-size: 11px; background-color: transparent;}
                QPushButton { background-color: #16161a; border: 1px solid #ba3a46; padding: 8px 14px; border-radius: 5px; color: #ffffff; }
                QPushButton:hover { background-color: #ba3a46; color: #ffffff; }
                QPushButton#SlotDeleteBtn { background-color: transparent; border: none; padding: 2px; }
                QPushButton#SlotDeleteBtn:hover { background-color: #ba3a46; border-radius: 4px; }
                QPushButton#SlotEditBtn { background-color: rgba(0,0,0,170); border: none; border-radius: 4px; padding: 0px; }
                QPushButton#SlotEditBtn:hover { background-color: #ba3a46; }
                QSlider::groove:horizontal { height: 6px; background: #26262e; border-radius: 3px; }
                QSlider::handle:horizontal { background: #ba3a46; width: 16px; margin: -5px 0; border-radius: 8px; }
                QComboBox { background-color: #16161a; border: 1px solid #ba3a46; padding: 5px; border-radius: 4px; }
            """)
            # Moon icon for Dark mode toggle
            self.theme_btn.setIcon(render_svg_icon(SVG_MOON, color=fg, size=18))
            self.theme_btn.setText(self.translator.t("UI", "theme_dark"))
            self.lang_icon_lbl.setPixmap(render_svg_icon(SVG_TRANSLATE, color=fg, size=18).pixmap(18, 18))
        else:
            fg = "#12181b"
            dim_gray = "#6c7275"
            self.setStyleSheet("""
                QMainWindow, QWidget { background-color: #ECEEDF; color: #12181b; font-size: 13px; }
                QFrame#DropZone { border: 2px dashed #CFAB8D; border-radius: 8px; background-color: #F6F5F0; }
                QScrollArea#ImageListScroll { border: 1px solid #CFAB8D; border-radius: 6px; background-color: #E5E1D8; }
                QFrame#ImageSlotCard { border: 1px solid #D9C4B0; border-radius: 6px; background-color: #ffffff; }
                QLabel#SlotFileName { color: #CFAB8D; font-weight: bold; background-color: transparent;}
                QLabel#SlotFullPath { color: #D9C4B0; font-size: 11px; background-color: transparent;}
                QPushButton { background-color: #ffffff; border: 1px solid #CFAB8D; padding: 8px 14px; border-radius: 5px; color: #12181b; }
                QPushButton:hover { background-color: #BBDCE5; color: #12181b; border-color: #9EC5D0; }
                QPushButton#SlotDeleteBtn { background-color: transparent; border: none; padding: 2px; }
                QPushButton#SlotDeleteBtn:hover { background-color: #CFAB8D; border-radius: 4px; }
                QPushButton#SlotEditBtn { background-color: rgba(18,24,27,170); border: none; border-radius: 4px; padding: 0px; }
                QPushButton#SlotEditBtn:hover { background-color: #BBDCE5; }
                QSlider::groove:horizontal { height: 6px; background: #D9C4B0; border-radius: 3px; }
                QSlider::handle:horizontal { background: #CFAB8D; width: 16px; margin: -5px 0; border-radius: 8px; }
                QComboBox { background-color: #CFAB8D; border: 1px solid #CFAB8D; padding: 5px; border-radius: 4px; }
            """)
            # Sun icon for Light mode toggle
            self.theme_btn.setIcon(render_svg_icon(SVG_SUN, color=fg, size=18))
            self.theme_btn.setText(self.translator.t("UI", "theme_light"))
            self.lang_icon_lbl.setPixmap(render_svg_icon(SVG_TRANSLATE, color=fg, size=18).pixmap(18, 18))

        self._rebuild_slot_list(icon_color=fg)

    def _rebuild_slot_list(self, icon_color: str | None = None) -> None:
        if icon_color is None:
            icon_color = "#f5f5f5" if self.dark_mode else "#12181b"
        items = [(s.image, s.name, s.path) for s in self.slots]
        self.slot_list.set_slots(items, icon_color=icon_color, edit_tooltip=self.translator.t("Editor", "tooltip_edit"))

    def _toggle_theme(self) -> None:
        self.dark_mode = not self.dark_mode
        self._apply_theme()

    def _on_language_changed(self) -> None:
        code = self.lang_combo.currentData()
        self.translator.load_language(code)
        self.setWindowTitle(self.translator.t("UI", "app_title"))
        self.lang_label.setText(self.translator.t("UI", "lang_label") + ":")
        if len(self.slots) == 0:
            self.drop_label.setText(self.translator.t("UI", "drop_hint"))
        self.btn_browse.setText(self.translator.t("UI", "btn_browse"))
        self.btn_clear.setText(self.translator.t("UI", "btn_clear"))
        self.btn_play.setText(self.translator.t("UI", "btn_play"))
        self.btn_export.setText(self.translator.t("UI", "btn_render"))
        self.btn_canvas.setText(self.translator.t("Canvas", "btn_canvas"))
        self._update_canvas_label()
        self._apply_theme()
        self._refresh_slider_labels()
        self._refresh_status_text()

    def _refresh_status_text(self) -> None:
        cnt = len(self.slots)
        if cnt < MIN_FACES:
            self.status_label.setText(self.translator.t("UI", "min_images_status", count=cnt))
        else:
            self.status_label.setText(self.translator.t("UI", "ready_status", count=cnt))

    def _open_file_dialog(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            self.translator.t("UI", "btn_browse"),
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp)",
        )
        if files:
            self._handle_paths(files)

    # ------------------------------------------------------------------ #
    # Canvas
    # ------------------------------------------------------------------ #
    def _target_canvas_size(self):
        if self.canvas_spec.adaptive and self.slots:
            return adaptive_size([(s.image.shape[1], s.image.shape[0]) for s in self.slots])
        return self.canvas_spec.width, self.canvas_spec.height

    def _sync_canvas(self) -> None:
        """Adaptive mode: the canvas follows the loaded photos. Resizes the GPU target when needed."""
        cw, ch = self._target_canvas_size()
        key = (cw, ch, self.canvas_spec.bg_bgr)
        if key != self._fit_key:
            self._fit_key = key
            self.morpher.set_canvas(cw, ch, self.canvas_spec.bg_bgr)
            for s in self.slots:
                s.fitted = None
        self._update_canvas_label()

    def _update_canvas_label(self) -> None:
        w, h = self.morpher.width, self.morpher.height
        key = "canvas_info_adaptive" if self.canvas_spec.adaptive else "canvas_info"
        self.canvas_label.setText(self.translator.t("Canvas", key, w=w, h=h, ratio=ratio_text(w, h)))

    def _layers(self) -> List[FittedLayer]:
        """Photos placed on the canvas (cached; rebuilt when the canvas or the mesh changes)."""
        w, h = self.morpher.width, self.morpher.height
        for s in self.slots:
            if s.fitted is None or s.fitted.image.shape[:2] != (h, w):
                s.fitted = fit_image_to_canvas(s.image, s.landmarks, w, h, self.canvas_spec.bg_bgr)
        return [s.fitted for s in self.slots]

    def _change_canvas(self) -> None:
        was_playing = self.is_playing
        self._pause()
        dlg = CanvasDialog(self.translator, self.canvas_spec, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.canvas_spec = dlg.spec()
            idx = self.lang_combo.findData(self.translator.lang)  # language may have changed in the dialog
            if idx >= 0 and idx != self.lang_combo.currentIndex():
                self.lang_combo.setCurrentIndex(idx)
            self._sync_canvas()
            self._render_current_time()
        if was_playing and len(self.slots) >= MIN_FACES:
            self._play()

    # ------------------------------------------------------------------ #
    # Importing images
    # ------------------------------------------------------------------ #
    def _handle_paths(self, paths: List[str]) -> None:
        tr = self.translator
        report: List[str] = []
        known = {s.fingerprint for s in self.slots}

        for p in paths:
            if len(self.slots) >= MAX_IMAGES:
                report.append(tr.t("Import", "skip_limit", max=MAX_IMAGES))
                break
            name = Path(p).name
            try:
                loaded = load_image(Path(p))
            except ImageLoadError as exc:
                report.append(tr.t("Import", f"skip_{exc.code}", filename=name))
                continue

            if loaded.fingerprint in known:  # same pixels already in the list (even if renamed / moved)
                report.append(tr.t("Import", "skip_duplicate", filename=name))
                continue

            try:
                faces = self.detector.detect_faces(loaded.image)
            except Exception:
                report.append(tr.t("Import", "skip_error", filename=name))
                continue
            if not faces:
                report.append(tr.t("Detection", "no_face_found", filename=name))
                continue

            if len(faces) > 1:
                dlg = MultiFaceSelectionDialog(loaded.image, faces, tr, name, self)
                if dlg.exec() != QDialog.DialogCode.Accepted:
                    continue  # cancelled -> skip this photo
                chosen = faces[dlg.selected_index]
            else:
                chosen = faces[0]

            known.add(loaded.fingerprint)
            lm = np.asarray(chosen.all_landmarks, dtype=np.float32)
            self.slots.append(
                Slot(
                    image=loaded.image,
                    landmarks=lm.copy(),
                    auto_landmarks=lm.copy(),
                    name=loaded.name,
                    path=loaded.path,
                    fingerprint=loaded.fingerprint,
                )
            )

        self._after_slots_changed()

        if report:
            if len(report) > 15:
                report = report[:15] + [f"... (+{len(report) - 15})"]
            show_message(
                self,
                QMessageBox.Icon.Warning,
                tr.t("UI", "app_title"),
                tr.t("Import", "report_title") + "\n\n" + "\n".join(report),
            )

    def _after_slots_changed(self) -> None:
        self._sync_canvas()
        self._sync_drop_click_state()
        self._rebuild_slot_list()
        self._refresh_status_text()
        total = self._total_duration()
        if self.current_time > total:
            self.current_time = 0.0
        self._render_current_time()

    def _edit_slot(self, idx: int) -> None:
        """Pencil button: open the mesh editor for photo `idx` and store the edited vertices."""
        if not (0 <= idx < len(self.slots)):
            return
        slot = self.slots[idx]
        was_playing = self.is_playing
        self._pause()

        dlg = FaceMeshEditorDialog(
            slot.image, slot.landmarks, slot.auto_landmarks, slot.name, self.translator, self
        )
        if dlg.exec() == QDialog.DialogCode.Accepted:
            slot.landmarks = dlg.result_points.copy()
            slot.fitted = None  # face position changed -> re-fit (crop window follows the face)
            self._render_current_time()

        if was_playing and len(self.slots) >= MIN_FACES:
            self._play()

    def _delete_slot(self, idx: int) -> None:
        if 0 <= idx < len(self.slots):
            self.slots.pop(idx)
            if len(self.slots) < MIN_FACES:
                self._pause()
            self._after_slots_changed()

    def _reorder_slots(self, src_idx: int, dst_idx: int) -> None:
        n = len(self.slots)
        if not (0 <= src_idx < n and 0 <= dst_idx < n) or src_idx == dst_idx:
            return
        self.slots.insert(dst_idx, self.slots.pop(src_idx))
        self._rebuild_slot_list()
        self._render_current_time()

    def _clear_faces(self) -> None:
        self._pause()
        self.slots.clear()
        self.current_time = 0.0
        self.slider_scrub.setValue(0)
        self._after_slots_changed()

    # ------------------------------------------------------------------ #
    # Playback
    # ------------------------------------------------------------------ #
    def _total_duration(self) -> float:
        n = max(1, len(self.slots))
        face_dur = self.slider_duration.value() / 10.0
        speed = self.slider_speed.value() / 10.0
        return n * (face_dur + 1.0 / speed)

    def _play(self) -> None:
        self.is_playing = True
        self._clock.restart()
        self.timer.start()

    def _pause(self) -> None:
        self.is_playing = False
        self.timer.stop()

    def _toggle_play(self) -> None:
        if len(self.slots) < MIN_FACES:
            return
        if self.is_playing:
            self._pause()
        else:
            self._play()

    def _on_scrub_moved(self, value: int) -> None:
        if len(self.slots) < MIN_FACES:
            return
        self._pause()
        self.current_time = (value / 1000.0) * self._total_duration()
        self._refresh_slider_labels()
        self._render_current_time()

    def _on_tick(self) -> None:
        if len(self.slots) < MIN_FACES:
            return
        total = self._total_duration()
        # real elapsed time (a fixed 0.033 s step made playback slower than real time when rendering lagged)
        dt = min(0.1, self._clock.restart() / 1000.0)
        self.current_time += dt
        if self.current_time > total:
            self.current_time = 0.0
        pct = int((self.current_time / max(0.001, total)) * 1000)
        self.slider_scrub.blockSignals(True)
        self.slider_scrub.setValue(max(0, min(1000, pct)))
        self.slider_scrub.blockSignals(False)
        self._refresh_slider_labels()
        self._render_current_time()

    def _render_current_time(self) -> None:
        n = len(self.slots)
        if n == 0:
            self._show_empty()
            return
        try:
            layers = self._layers()
            if n < MIN_FACES:  # a single photo: just show it on the canvas
                frame_bgr = layers[0].image
            else:
                frame_bgr = self.morpher.get_frame_at_time(
                    layers,
                    t_seconds=self.current_time,
                    face_duration=self.slider_duration.value() / 10.0,
                    transition_speed=self.slider_speed.value() / 10.0,
                )
        except Exception as exc:  # never let a render error spin forever inside the timer
            self._pause()
            show_message(
                self,
                QMessageBox.Icon.Critical,
                self.translator.t("UI", "app_title"),
                self.translator.t("Video", "render_error", error=str(exc)),
            )
            return
        self._show_frame(frame_bgr)

    def _show_frame(self, frame_bgr: np.ndarray) -> None:
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        target_size = self.drop_zone.contentsRect().size()
        if target_size.width() < 10 or target_size.height() < 10:
            target_size = self.drop_label.size()
        pix = QPixmap.fromImage(qimg).scaled(
            target_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.drop_label.setPixmap(pix)

    def _show_empty(self) -> None:
        self.drop_label.setPixmap(QPixmap())
        self.drop_label.setText(self.translator.t("UI", "drop_hint"))

    # ------------------------------------------------------------------ #
    # Export
    # ------------------------------------------------------------------ #
    def _export_video(self) -> None:
        tr = self.translator
        if len(self.slots) < MIN_FACES:
            show_message(
                self,
                QMessageBox.Icon.Warning,
                tr.t("UI", "app_title"),
                tr.t("UI", "min_images_status", count=len(self.slots)),
            )
            return

        self._pause()
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            tr.t("UI", "btn_render"),
            f"face_morph_export_{datetime.now():%Y-%m-%d_%H-%M-%S}.mp4",
            "MP4 Video (*.mp4)",
        )
        if not out_path:
            return
        if not out_path.lower().endswith(".mp4"):
            out_path += ".mp4"

        fps = 30
        total_frames = max(1, int(self._total_duration() * fps))
        face_dur = self.slider_duration.value() / 10.0
        speed = self.slider_speed.value() / 10.0
        layers = self._layers()
        size = (self.morpher.width, self.morpher.height)  # the canvas IS the video frame

        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not writer.isOpened():
            writer.release()
            show_message(self, QMessageBox.Icon.Critical, tr.t("UI", "app_title"), tr.t("Video", "render_start_error"))
            return

        progress = QProgressDialog(
            tr.t("Video", "rendering_progress", progress=0), tr.t("Video", "render_cancel"), 0, total_frames, self
        )
        progress.setWindowTitle(tr.t("UI", "app_title"))
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setValue(0)

        cancelled = False
        last_pct = -1
        try:
            for i in range(total_frames):
                if progress.wasCanceled():
                    cancelled = True
                    break
                frame = self.morpher.get_frame_at_time(
                    layers, t_seconds=i / fps, face_duration=face_dur, transition_speed=speed
                )
                writer.write(frame)
                pct = int(100 * (i + 1) / total_frames)
                if pct != last_pct:
                    last_pct = pct
                    progress.setLabelText(tr.t("Video", "rendering_progress", progress=pct))
                progress.setValue(i + 1)
            writer.release()
            progress.close()
            if cancelled:
                try:
                    os.remove(out_path)  # do not leave a truncated mp4 behind
                except OSError:
                    pass
            else:
                show_message(
                    self, QMessageBox.Icon.Information, tr.t("UI", "app_title"), tr.t("Video", "render_complete", path=out_path)
                )
        except Exception as exc:
            writer.release()
            progress.close()
            show_message(
                self, QMessageBox.Icon.Critical, tr.t("UI", "app_title"), tr.t("Video", "render_error", error=str(exc))
            )


def main() -> int:
    if sys.platform == "win32":  # own AppUserModelID -> taskbar shows OUR icon, not python.exe's
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
        except Exception:
            pass

    app = QApplication(sys.argv)
    app.setApplicationName("Face Morphing")
    #app.setAuthor("Net Turner")
    #app.setCompany("DeveloperMonkey")
    #app.setVersion("1.2.09 - Beta")
    app.setWindowIcon(load_app_icon(BASE_DIR))

    translator = IniTranslator(BASE_DIR, lang="en")  # Default: English (changeable in the canvas pop-up)
    canvas_dialog = CanvasDialog(translator)
    if canvas_dialog.exec() != QDialog.DialogCode.Accepted:
        return 0

    win = FaceMorphingWindow(translator, canvas_dialog.spec())
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
