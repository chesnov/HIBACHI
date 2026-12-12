"""A fixed-length scale bar for figures, opened from the viewer's Layers menu
("Scale Bar...").

Journals require a scale bar on published images. This draws a plain white bar
of a length the user chooses (in um), labelled with that length. It is napari's
own scale-bar overlay, so it is drawn on the screen rather than in the scene: it
stays in its corner while the view is rotated, panned or zoomed (its length
follows the zoom), and it is part of napari's screenshots and of turntable
movies.

Why napari's overlay is not simply switched on: it draws the bar from a length
in WORLD units and writes the label as that number with the unit's name. The
app's 3D layers are scaled so that one world unit is one XY pixel (z is scaled
by the z/xy voxel ratio), not one micrometre, so napari alone would draw the
right bar with the wrong number. Here the length is converted to world units
(um / um-per-world-unit, read from the open image), and the label is set to the
entered value after napari's own update, on the same events. The 3D world space
is isotropic after the app's z scaling, so the bar is right in any rotation
(orthographic view).
"""

from typing import Callable

from PyQt5.QtCore import Qt  # type: ignore
from PyQt5.QtWidgets import (  # type: ignore
    QAction, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFormLayout,
    QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

POSITIONS = ("bottom_right", "bottom_left", "top_right", "top_left")


def _visual(viewer):
    """napari's drawing of the scale bar (private API of napari 0.5.x)."""
    return viewer.window._qt_viewer.canvas._overlay_to_visual.get(viewer.scale_bar)


class ScaleBarWidget(QWidget):
    """Length (um), font size, corner, and show/hide for the viewer's scale bar."""

    def __init__(self, viewer, um_per_world: Callable[[], float], parent=None):
        super().__init__(parent)
        self.viewer = viewer
        self.um_per_world = um_per_world
        self.label_text = None
        form = QFormLayout()
        self.length = QDoubleSpinBox()
        self.length.setRange(0.01, 100000.0)
        self.length.setDecimals(2)
        self.length.setValue(50.0)
        self.length.setSuffix(" \u00b5m")
        form.addRow("Length", self.length)
        self.font = QSpinBox()
        self.font.setRange(4, 72)
        self.font.setValue(12)
        form.addRow("Font size", self.font)
        self.corner = QComboBox()
        self.corner.addItems([p.replace("_", " ") for p in POSITIONS])
        form.addRow("Position", self.corner)
        self.show_box = QCheckBox("Show scale bar")
        self.show_box.setChecked(True)
        form.addRow(self.show_box)
        buttons = QHBoxLayout()
        apply_button = QPushButton("Apply")
        apply_button.clicked.connect(self.apply)
        buttons.addStretch(1)
        buttons.addWidget(apply_button)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        box = QVBoxLayout(self)
        box.addLayout(form)
        box.addLayout(buttons)
        box.addWidget(self.status)
        # After napari's own handlers (connected when the overlay was made),
        # so the label written here is the one that stays.
        self.viewer.camera.events.zoom.connect(self._relabel)
        self.viewer.scale_bar.events.connect(self._relabel)

    def _relabel(self, event=None) -> None:
        if self.label_text is None:
            return
        vis = _visual(self.viewer)
        if vis is not None:
            vis.node.text.text = self.label_text

    def apply(self) -> None:
        sb = self.viewer.scale_bar
        if not self.show_box.isChecked():
            self.label_text = None
            sb.visible = False
            self.status.setText("Scale bar hidden.")
            return
        um = float(self.length.value())
        per = float(self.um_per_world())
        self.label_text = f"{um:g} \u00b5m"
        sb.unit = None
        sb.colored = True
        sb.color = "white"
        sb.ticks = False
        sb.box = False
        sb.font_size = int(self.font.value())
        sb.position = POSITIONS[self.corner.currentIndex()]
        sb.length = um / per
        sb.visible = True
        self._relabel()
        self.status.setText(f"{self.label_text} bar ({per:.4g} \u00b5m per world unit).")


def install_scale_bar_menu(viewer, um_per_world: Callable[[], float]) -> None:
    """Adds "Scale Bar..." to the viewer's Layers menu; it opens a small floating
    window. `um_per_world` returns the micrometres per napari world unit of the
    open image (the XY pixel size in 3D, 1 in 2D where layers are scaled in um)."""
    qt_window = viewer.window._qt_window
    menu = None
    for act in qt_window.menuBar().actions():
        if act.menu() is not None and act.text().replace("&", "").strip().lower() == "layers":
            menu = act.menu()
            break
    if menu is None:
        menu = qt_window.menuBar().addMenu("&Labels")
    state = {"dialog": None}

    def open_dialog() -> None:
        dlg = state["dialog"]
        if dlg is None:
            dlg = QDialog(qt_window, Qt.Tool)
            dlg.setWindowTitle("Scale Bar")
            box = QVBoxLayout(dlg)
            box.setContentsMargins(0, 0, 0, 0)
            box.addWidget(ScaleBarWidget(viewer, um_per_world, dlg))
            dlg.resize(300, dlg.sizeHint().height())
            state["dialog"] = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    action = QAction("Scale Bar...", qt_window)
    action.setStatusTip("Draw a fixed-length scale bar (for figures)")
    action.triggered.connect(open_dialog)
    menu.addAction(action)
    viewer.window._scale_bar_action = action       # keep a reference alive
