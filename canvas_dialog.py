"""Pop-up shown before the main window: choose the canvas (video frame) size and background."""
from typing import List, Optional, Sequence

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractButton,
    QButtonGroup,
    QColorDialog,
    QComboBox,
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from canvas_fit import (
    DEFAULT_BG_RGB,
    DEFAULT_SIZE,
    MAX_SIDE,
    MIN_SIDE,
    PRESETS_HORIZONTAL,
    PRESETS_SQUARE,
    PRESETS_VERTICAL,
    CanvasSpec,
    Preset,
    ratio_text,
    sanitize_spec,
)
from i18n_manager import IniTranslator

TAB_HORIZONTAL, TAB_VERTICAL, TAB_SQUARE, TAB_CUSTOM, TAB_ADAPTIVE = range(5)

DIALOG_QSS = """
    QDialog, QWidget { background-color: #000000; color: #f5f5f5; font-size: 13px; }
    QTabWidget::pane { border: 1px solid #26262e; border-radius: 6px; background-color: #08080a; }
    QTabBar::tab { background: #16161a; border: 1px solid #26262e; padding: 7px 14px; margin-right: 2px;
                   border-top-left-radius: 5px; border-top-right-radius: 5px; color: #c9c9d1; }
    QTabBar::tab:selected { background: #08080a; color: #ffffff; border-bottom-color: #08080a; }
    QPushButton { background-color: #16161a; border: 1px solid #ba3a46; padding: 8px 14px; border-radius: 5px; color: #ffffff; }
    QPushButton:hover { background-color: #ba3a46; }
    QSpinBox, QComboBox { background-color: #16161a; border: 1px solid #ba3a46; padding: 5px; border-radius: 4px; }
    QLabel#Hint { color: #8e8e98; }
"""


class PresetCard(QAbstractButton):
    """Checkable card drawing a rectangle with the preset's aspect ratio, name and size."""

    BOX_W, BOX_H = 118, 76

    def __init__(self, preset: Preset, parent=None):
        super().__init__(parent)
        self.preset = preset
        self.setCheckable(True)
        self.setFixedSize(150, 134)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        checked, hover = self.isChecked(), self.underMouse()

        p.setBrush(QColor("#1d1216") if checked else (QColor("#121216") if hover else QColor("#0c0c0e")))
        p.setPen(QPen(QColor("#ba3a46") if checked else QColor("#26262e"), 2 if checked else 1))
        p.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 6, 6)

        ar = self.preset.width / float(self.preset.height)
        if ar >= self.BOX_W / float(self.BOX_H):
            rw, rh = self.BOX_W, self.BOX_W / ar
        else:
            rw, rh = self.BOX_H * ar, self.BOX_H
        rect = QRectF((self.width() - rw) / 2.0, 10 + (self.BOX_H - rh) / 2.0, rw, rh)
        p.setPen(QPen(QColor("#e6e6ea"), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(rect)

        font = self.font()
        font.setBold(True)
        p.setFont(font)
        p.setPen(QColor("#f5f5f5"))
        name = QFontMetrics(font).elidedText(self.preset.name, Qt.TextElideMode.ElideRight, self.width() - 10)
        p.drawText(QRectF(5, 10 + self.BOX_H + 6, self.width() - 10, 18), Qt.AlignmentFlag.AlignCenter, name)

        font.setBold(False)
        p.setFont(font)
        p.setPen(QColor("#9a9aa4"))
        p.drawText(
            QRectF(5, 10 + self.BOX_H + 24, self.width() - 10, 18),
            Qt.AlignmentFlag.AlignCenter,
            f"{self.preset.width} x {self.preset.height} px",
        )
        p.end()


class CanvasDialog(QDialog):
    """After exec() == Accepted call `spec()`."""

    def __init__(self, translator: IniTranslator, initial: Optional[CanvasSpec] = None, parent=None):
        super().__init__(parent)
        self.t = translator
        self.setStyleSheet(DIALOG_QSS)
        self.setMinimumSize(780, 520)
        self._updating = False
        init = sanitize_spec(initial) if initial else CanvasSpec(DEFAULT_SIZE[0], DEFAULT_SIZE[1], DEFAULT_BG_RGB)
        self._bg = QColor(*init.bg_rgb)

        root = QVBoxLayout(self)

        # language selector (the main window is created after this dialog)
        lang_row = QHBoxLayout()
        lang_row.addStretch()
        self.lang_combo = QComboBox()
        self.lang_combo.addItem("English", "en")
        self.lang_combo.addItem("Español", "es")
        self.lang_combo.addItem("Português (Brasil)", "pt_br")
        self.lang_combo.setCurrentIndex(max(0, self.lang_combo.findData(self.t.lang)))
        self.lang_combo.currentIndexChanged.connect(self._on_language_changed)
        lang_row.addWidget(self.lang_combo)
        root.addLayout(lang_row)

        body = QHBoxLayout()
        root.addLayout(body, stretch=1)

        # ---- left: tabs ---- #
        self.tabs = QTabWidget()
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.cards: List[PresetCard] = []
        for presets in (PRESETS_HORIZONTAL, PRESETS_VERTICAL, PRESETS_SQUARE):
            self.tabs.addTab(self._build_preset_page(presets), "")

        self.custom_hint = QLabel()
        self.custom_hint.setObjectName("Hint")
        self.custom_hint.setWordWrap(True)
        self.custom_hint.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.tabs.addTab(self._wrap(self.custom_hint), "")

        self.adaptive_hint = QLabel()
        self.adaptive_hint.setObjectName("Hint")
        self.adaptive_hint.setWordWrap(True)
        self.adaptive_hint.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.tabs.addTab(self._wrap(self.adaptive_hint), "")
        body.addWidget(self.tabs, stretch=1)

        # ---- right: size / background ---- #
        side = QVBoxLayout()
        side.setContentsMargins(10, 0, 0, 0)

        size_row = QHBoxLayout()
        col_w, col_h = QVBoxLayout(), QVBoxLayout()
        self.lbl_w, self.lbl_h = QLabel(), QLabel()
        self.spin_w, self.spin_h = QSpinBox(), QSpinBox()
        for sp in (self.spin_w, self.spin_h):
            sp.setRange(MIN_SIDE, MAX_SIDE)
            sp.setSingleStep(2)
            sp.setSuffix(" px")
            sp.setMinimumWidth(96)
        self.spin_w.setValue(init.width)
        self.spin_h.setValue(init.height)
        self.spin_w.valueChanged.connect(self._on_spin_changed)
        self.spin_h.valueChanged.connect(self._on_spin_changed)
        col_w.addWidget(self.lbl_w)
        col_w.addWidget(self.spin_w)
        col_h.addWidget(self.lbl_h)
        col_h.addWidget(self.spin_h)
        self.btn_swap = QPushButton("\u21c5")
        self.btn_swap.setFixedWidth(36)
        self.btn_swap.clicked.connect(self._swap)
        size_row.addLayout(col_w)
        size_row.addWidget(self.btn_swap, alignment=Qt.AlignmentFlag.AlignBottom)
        size_row.addLayout(col_h)
        side.addLayout(size_row)

        self.ratio_lbl = QLabel()
        self.ratio_lbl.setObjectName("Hint")
        side.addWidget(self.ratio_lbl)

        self.lbl_bg = QLabel()
        side.addSpacing(10)
        side.addWidget(self.lbl_bg)
        self.btn_bg = QPushButton()
        self.btn_bg.clicked.connect(self._pick_color)
        side.addWidget(self.btn_bg)
        side.addStretch()

        self.btn_create = QPushButton()
        self.btn_create.setDefault(True)
        self.btn_create.clicked.connect(self.accept)
        side.addWidget(self.btn_create)
        body.addLayout(side)

        self.tabs.currentChanged.connect(self._on_tab_changed)

        # initial state
        if init.adaptive:
            self.tabs.setCurrentIndex(TAB_ADAPTIVE)
        else:
            self._select_matching_card(init.width, init.height)
        self._retranslate()
        self._on_tab_changed(self.tabs.currentIndex())

    # ------------------------------------------------------------------ #
    @staticmethod
    def _wrap(widget: QWidget) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.addWidget(widget)
        lay.addStretch()
        return page

    def _build_preset_page(self, presets: Sequence[Preset]) -> QWidget:
        page = QWidget()
        grid = QGridLayout(page)
        grid.setContentsMargins(12, 12, 12, 12)
        grid.setSpacing(10)
        for i, preset in enumerate(presets):
            card = PresetCard(preset)
            card.clicked.connect(lambda _checked=False, pr=preset: self._on_card_clicked(pr))
            self.group.addButton(card)
            self.cards.append(card)
            grid.addWidget(card, i // 3, i % 3, alignment=Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        grid.setRowStretch(grid.rowCount(), 1)
        grid.setColumnStretch(3, 1)
        return page

    # ------------------------------------------------------------------ #
    def _retranslate(self) -> None:
        tr = lambda key: self.t.t("Canvas", key)  # noqa: E731
        self.setWindowTitle(tr("dialog_title"))
        for idx, key in enumerate(("tab_horizontal", "tab_vertical", "tab_square", "tab_custom", "tab_adaptive")):
            self.tabs.setTabText(idx, tr(key))
        self.custom_hint.setText(tr("custom_hint"))
        self.adaptive_hint.setText(tr("adaptive_hint"))
        self.lbl_w.setText(tr("width"))
        self.lbl_h.setText(tr("height"))
        self.lbl_bg.setText(tr("background"))
        self.btn_swap.setToolTip(tr("swap_tooltip"))
        self.btn_create.setText(tr("btn_create"))
        self._refresh_color_button()
        self._refresh_ratio()

    def _on_language_changed(self) -> None:
        self.t.load_language(self.lang_combo.currentData())
        self._retranslate()

    def _refresh_color_button(self) -> None:
        c = self._bg
        lum = 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()
        fg = "#000000" if lum > 140 else "#ffffff"
        self.btn_bg.setText(c.name().upper())
        self.btn_bg.setStyleSheet(
            f"QPushButton {{ background-color: {c.name()}; color: {fg}; border: 1px solid #ba3a46; padding: 8px 14px; border-radius: 5px; }}"
        )

    def _refresh_ratio(self) -> None:
        if self.tabs.currentIndex() == TAB_ADAPTIVE:
            self.ratio_lbl.setText(self.t.t("Canvas", "adaptive_size_auto"))
        else:
            self.ratio_lbl.setText(ratio_text(self.spin_w.value(), self.spin_h.value()))

    # ------------------------------------------------------------------ #
    def _set_values(self, w: int, h: int) -> None:
        self._updating = True
        self.spin_w.setValue(w)
        self.spin_h.setValue(h)
        self._updating = False
        self._refresh_ratio()

    def _uncheck_cards(self) -> None:
        self.group.setExclusive(False)
        for c in self.cards:
            c.setChecked(False)
        self.group.setExclusive(True)

    def _select_matching_card(self, w: int, h: int) -> None:
        for c in self.cards:
            if (c.preset.width, c.preset.height) == (w, h):
                c.setChecked(True)
                self.tabs.setCurrentIndex(self._tab_of_card(c))
                return
        self.tabs.setCurrentIndex(TAB_CUSTOM)

    def _tab_of_card(self, card: PresetCard) -> int:
        if card.preset in PRESETS_HORIZONTAL:
            return TAB_HORIZONTAL
        if card.preset in PRESETS_VERTICAL:
            return TAB_VERTICAL
        return TAB_SQUARE

    def _on_card_clicked(self, preset: Preset) -> None:
        self._set_values(preset.width, preset.height)

    def _on_spin_changed(self) -> None:
        if self._updating:
            return
        self._uncheck_cards()
        if self.tabs.currentIndex() not in (TAB_CUSTOM,):
            self.tabs.setCurrentIndex(TAB_CUSTOM)  # typing a size == custom canvas
        self._refresh_ratio()

    def _on_tab_changed(self, index: int) -> None:
        adaptive = index == TAB_ADAPTIVE
        self.spin_w.setEnabled(not adaptive)
        self.spin_h.setEnabled(not adaptive)
        self.btn_swap.setEnabled(not adaptive)
        if adaptive:
            self._uncheck_cards()
        self._refresh_ratio()

    def _swap(self) -> None:
        w, h = self.spin_w.value(), self.spin_h.value()
        self._uncheck_cards()
        self._set_values(h, w)
        self.tabs.setCurrentIndex(TAB_CUSTOM)

    def _pick_color(self) -> None:
        color = QColorDialog.getColor(self._bg, self, self.t.t("Canvas", "pick_color_title"))
        if color.isValid():
            self._bg = color
            self._refresh_color_button()

    # ------------------------------------------------------------------ #
    def spec(self) -> CanvasSpec:
        adaptive = self.tabs.currentIndex() == TAB_ADAPTIVE
        return sanitize_spec(
            CanvasSpec(
                self.spin_w.value(),
                self.spin_h.value(),
                (self._bg.red(), self._bg.green(), self._bg.blue()),
                adaptive,
            )
        )
