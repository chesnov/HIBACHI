"""app_launch: extracted from helper_funcs.py (auto-split along functional seams)."""


import os
import sys
import gc
import yaml  # type: ignore
import tifffile as tiff  # type: ignore
import napari  # type: ignore
from magicgui import magicgui  # type: ignore
from typing import Any
from PyQt5.QtCore import QEvent, QObject, QTimer, Qt  # type: ignore
from PyQt5.QtGui import QIcon  # type: ignore
from PyQt5.QtWidgets import (  # type: ignore
    QApplication, QMessageBox, QVBoxLayout, QHBoxLayout, QPushButton, QWidget,
    QLabel, QFrame, QSizePolicy, QScrollArea, QToolButton
)

from .gui_text_utils import app_icon_path
from .project_manager import ProjectManager, app_state
from .project_view_window import ProjectViewWindow

# Diagnostics. Best-effort: if logging_setup is unavailable for any reason we
# fall back to a plain logger so this module still imports and runs.
try:
    from .logging_setup import get_logger, lifecycle
    log = get_logger("app_launch")
except Exception:  # pragma: no cover
    import logging
    log = logging.getLogger("hibachi.app_launch")

    def lifecycle(event, fields=None):
        log.info("%s %s", event, " ".join(f"{k}={v!r}" for k, v in (fields or {}).items()))


_shutdown_hook_connected = False


def _stop_running_qthreads_before_teardown() -> None:
    """Stop every still-running QThread before Qt's C++ objects are destroyed.

    This is the fix for the "exited with an error (code -6)" crash. Code -6 is a
    SIGABRT, and the diagnostics traced it to this exact sequence at exit:

        Application closed normally (exit 0)
        QThread: Destroyed while thread is still running   <- Qt fatal -> abort()

    When the app quits while a napari viewer is still open (e.g. the user closes
    the project window rather than clicking "Back to Project"), that viewer's
    background StatusChecker QThread is still running. When the QThread's C++
    object is later destroyed during interpreter teardown while it is still
    running, Qt calls abort(). We pre-empt that here, in aboutToQuit -- which
    fires the instant app.quit() is called, while every object is still alive --
    by stopping each running QThread so nothing is running when it is destroyed.

    napari parents its StatusChecker to the viewer's main window (not to the
    QApplication), so we search under every top-level window, not just the app.
    """
    from PyQt5.QtCore import QThread  # local import: keep module top light

    app = QApplication.instance()
    if app is None:
        return

    threads = set()
    try:
        for w in app.topLevelWidgets():
            try:
                threads.update(w.findChildren(QThread))
            except Exception:
                pass
    except Exception:
        return

    for th in threads:
        try:
            if not th.isRunning():
                continue
        except Exception:
            continue

        lifecycle("shutdown.qthread.stop", {"thread": type(th).__name__})

        # 1) Cooperative stop. napari's StatusChecker loops until interruption is
        #    requested but blocks on a Python Event, so requestInterruption()
        #    alone won't wake it -- we also set that Event. Older variants use a
        #    private _terminate flag; set it too. All best-effort.
        try:
            th.requestInterruption()
        except Exception:
            pass
        ev = getattr(th, "_need_status_update", None)
        if ev is not None and hasattr(ev, "set"):
            try:
                ev.set()
            except Exception:
                pass
        if hasattr(th, "_terminate"):
            try:
                th._terminate = True
            except Exception:
                pass
        try:
            th.quit()  # no-op for non-event-loop threads, harmless
        except Exception:
            pass

        # 2) Wait for a clean exit.
        try:
            if th.wait(1500):
                continue
        except Exception:
            pass

        # 3) Last resort: hard-terminate so the C++ destructor won't see a
        #    running thread and abort(). Acceptable only because we are exiting.
        try:
            log.warning("Force-terminating unresponsive %s thread at shutdown.",
                        type(th).__name__)
            th.terminate()
            th.wait(500)
        except Exception:
            pass


def _install_shutdown_hook(app) -> None:
    """Connect the QThread-stopping cleanup to aboutToQuit (exactly once)."""
    global _shutdown_hook_connected
    if _shutdown_hook_connected or app is None:
        return
    try:
        app.aboutToQuit.connect(_stop_running_qthreads_before_teardown)
        _shutdown_hook_connected = True
    except Exception:
        pass


def _has_open_napari_viewer() -> bool:
    """True if any napari viewer window is currently open/visible.

    napari's main window is a top-level widget whose class lives in a napari
    module, so we look for a visible top-level widget from the napari package.
    """
    app = QApplication.instance()
    if app is None:
        return False
    try:
        for w in app.topLevelWidgets():
            try:
                if not w.isVisible():
                    continue
                if "napari" in (type(w).__module__ or ""):
                    return True
            except Exception:
                pass
    except Exception:
        pass
    return False


def _check_if_last_window() -> None:
    """Quit the app only when the project window is gone AND no viewer is open.

    This runs 100 ms after any napari window is destroyed (see
    _handle_napari_close). It must NOT quit just because the project window
    isn't the visible window at that instant: when the user closes one sample
    and opens another, the freshly-opened napari viewer is what's visible and
    the project window is not -- quitting there would tear the app down right as
    the user opens a sample (the "code -6 on open" crash). So we also require
    that no napari viewer is open before quitting.
    """
    app = QApplication.instance()
    if not app:
        return
    pv = app_state.project_view_window
    valid = False
    try:
        if pv:
            valid = pv.isVisible()
    except Exception:
        pass

    if valid:
        return  # project window is up; nothing to do

    if _has_open_napari_viewer():
        # A viewer is open (e.g. the user just opened a sample). Do not quit.
        lifecycle("app.quit.skipped", {"reason": "napari viewer still open"})
        return

    lifecycle("app.quit", {"reason": "no project window and no open viewer"})
    app.quit()

def _layer_list_dock(viewer):
    """Locate napari's layer-list dock widget across versions, so we can place
    the toggle directly beneath it. Returns the QDockWidget or None."""
    for accessor in (lambda: viewer.window._qt_viewer.dockLayerList,
                     lambda: viewer.window.qt_viewer.dockLayerList):
        try:
            d = accessor()
            if d is not None:
                return d
        except Exception:
            pass
    try:
        from PyQt5.QtWidgets import QDockWidget
        for d in viewer.window._qt_window.findChildren(QDockWidget):
            if "layer list" in d.windowTitle().lower():
                return d
    except Exception:
        pass
    return None


# --------------------------------------------------------------------------- #
# Compact left-panel building blocks
#
# The left column is shared with napari's own layer-controls and layer-list
# docks. Every dock we add there competes with the layer list for vertical
# space, and each one costs a title bar (~24 px) plus its own margins on top of
# its actual content. So: one dock, compact rows, and a hard height cap so the
# surplus height goes to the layer list instead of to empty panel padding.
# --------------------------------------------------------------------------- #

_PANEL_BTN_HEIGHT = 26        # standard row height inside the control panel
_PANEL_PRIMARY_HEIGHT = 30    # slightly taller for the primary Process action
_LAYER_LIST_MIN_HEIGHT = 160  # preferred floor for napari's layer list, in px
_LAYER_LIST_MIN_FLOOR = 80    # never go below this, however short the screen
_LAYER_LIST_FRACTION = 0.18   # ...but never claim more than this share of it


def _compactify(btn: QPushButton, height: int = _PANEL_BTN_HEIGHT) -> QPushButton:
    """Force a button to a fixed, compact row height.

    Fixed *height* (not width) is deliberate: it makes the panel's total height
    deterministic, which is what lets _lock_panel_height cap the dock exactly.
    """
    btn.setFixedHeight(height)
    btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    return btn


def _compact_button(text: str, tooltip: str = "",
                    height: int = _PANEL_BTN_HEIGHT) -> QPushButton:
    """A panel button: compact fixed height, full tooltip retained."""
    btn = QPushButton(text)
    if tooltip:
        btn.setToolTip(tooltip)
    return _compactify(btn, height)


def _hline() -> QFrame:
    """A 1 px separator used instead of a second dock title bar."""
    line = QFrame()
    line.setFrameShape(QFrame.HLine)
    line.setFrameShadow(QFrame.Plain)
    line.setFixedHeight(1)
    line.setStyleSheet("color: #3a3a3a; background-color: #3a3a3a; border: none;")
    return line


def _section_header(text: str) -> QWidget:
    """A small caption + hairline: the visual grouping a dock title used to give
    us, for about a fifth of the vertical cost."""
    holder = QWidget()
    lay = QVBoxLayout(holder)
    lay.setContentsMargins(0, 3, 0, 1)
    lay.setSpacing(1)

    label = QLabel(text.upper())
    font = label.font()
    font.setPointSize(max(7, font.pointSize() - 2))
    font.setBold(True)
    label.setFont(font)
    label.setStyleSheet("color: #8a8a8a; letter-spacing: 1px;")
    lay.addWidget(label)
    lay.addWidget(_hline())

    holder.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
    return holder


def _lock_panel_height(container: QWidget, dock=None, slack: int = 6) -> None:
    """Cap the panel (and its dock) at exactly the height of its contents.

    Without this, QMainWindow is free to hand spare vertical space to our dock,
    which then sits as dead padding under the buttons while the layer list stays
    squeezed. Capping the dock's maximum height forces that surplus to the only
    remaining expandable dock in the column -- the layer list.

    Applied immediately and again on the next two event-loop turns, because the
    real title-bar chrome height is only measurable once the window is shown.
    """
    def _apply(measure_chrome: bool) -> None:
        try:
            layout = container.layout()
            if layout is not None:
                layout.activate()
            content_h = container.sizeHint().height() + slack
            container.setMaximumHeight(content_h)
            if dock is not None:
                chrome = 30  # fallback: typical dock title bar + frame
                if measure_chrome:
                    measured = dock.height() - container.height()
                    if 0 < measured <= 80:
                        chrome = measured
                dock.setMaximumHeight(content_h + chrome)
        except Exception:
            log.debug("could not lock control panel height", exc_info=True)

    _apply(measure_chrome=False)
    QTimer.singleShot(0, lambda: _apply(True))
    QTimer.singleShot(300, lambda: _apply(True))


def _available_height(widget=None) -> int:
    """Available height of the screen the window is really on, in logical px.

    primaryScreen() is the wrong question on a laptop-plus-external setup: the
    viewer often opens on the secondary display, and we would size the layer
    list against a monitor it is not on. Ask the widget for its own screen and
    only fall back to the primary one.

    Logical pixels are the right unit here -- they are the same coordinate
    space as setMinimumHeight -- but note they SHRINK with display scaling: a
    1920x1080 panel at 150% reports 720, minus taskbar ~672. That is why the
    caller must not compare this against a fixed cliff.
    """
    screen = None
    if widget is not None:
        try:
            screen = widget.screen()            # Qt >= 5.14
        except Exception:
            screen = None
        if screen is None:
            try:
                screen = QApplication.screenAt(widget.geometry().center())
            except Exception:
                screen = None
    if screen is None:
        try:
            screen = QApplication.primaryScreen()
        except Exception:
            screen = None
    try:
        return int(screen.availableGeometry().height()) if screen else 0
    except Exception:
        return 0


def _give_layer_list_room(viewer, panel_dock=None) -> None:
    """Give napari's layer list a floor on its height, and dock our panel
    directly beneath it so the grouping reads top-to-bottom.

    WHY THE FLOOR IS PROPORTIONAL AND UNCONDITIONAL
    This used to read `if screen_h > 700: setMinimumHeight(160)`, which is a
    cliff: one pixel either side of it decided between a comfortable layer list
    and a collapsed one. Because availableGeometry() is in LOGICAL pixels, any
    display scaling pushes a machine over the edge -- a 1080p laptop at 150%
    reports ~672 and lost the floor entirely, which is why the panel looked
    fine on an unscaled desktop monitor and squished nearly everywhere else.

    Below the cliff nothing held the list open, and _lock_panel_height (which
    deliberately caps our own dock so surplus space flows to the layer list)
    left it free to collapse to roughly one row.

    So: always set a floor, but scale it to the screen and cap it at the
    preferred 160 px. A short display still gets a usable list without the
    minimum forcing the window taller than the screen.

    Applied again on later event-loop turns because the window has not always
    been shown -- and therefore not always been assigned to its final screen --
    by the time this runs.
    """
    layer_list = _layer_list_dock(viewer)
    if layer_list is None:
        return

    def _apply() -> None:
        try:
            window = getattr(viewer.window, "_qt_window", None)
            avail_h = _available_height(window)
            if avail_h <= 0:
                floor = _LAYER_LIST_MIN_HEIGHT
            else:
                floor = max(_LAYER_LIST_MIN_FLOOR,
                            min(_LAYER_LIST_MIN_HEIGHT,
                                int(avail_h * _LAYER_LIST_FRACTION)))
            layer_list.setMinimumHeight(floor)
        except Exception:
            log.debug("could not set a floor on the layer list", exc_info=True)

    _apply()
    QTimer.singleShot(0, _apply)
    QTimer.singleShot(300, _apply)

    if panel_dock is not None:
        try:
            viewer.window._qt_window.splitDockWidget(
                layer_list, panel_dock, Qt.Vertical
            )
        except Exception:
            log.debug("could not place control panel under the layer list",
                      exc_info=True)


# --------------------------------------------------------------------------- #
# The segmentation viewer's side panel: one column that scrolls as a whole
#
# The left side used to be four separate docks stacked by QMainWindow: napari's
# layer controls and layer list, our control panel and the rotation button.
# Qt cannot make a window shorter than the summed MINIMUM heights of the docks
# in a column (~860 px here), so on a 1080p screen at 125-150% scaling Windows
# maximised the window taller than the screen, the control panel's buttons sat
# below the taskbar, and manual resizing stopped at the same floor.
#
# Now the four are sections of ONE dock whose content is a single scroll area.
# The dock's minimum height is small, so the window always fits; when the
# screen is short the whole column scrolls -- no section is squeezed or given a
# scrollbar of its own -- and when it is tall nothing scrolls and the spare
# height goes to the layer list. Any section can be collapsed from its header,
# and the choice is remembered.
# --------------------------------------------------------------------------- #

_LAYER_ROWS_SHOWN_MIN = 4     # the layer list always shows at least this many rows
_LAYER_ROWS_SHOWN_MAX = 10    # ...and grows with the layer count up to this many
_LAYER_ROW_FALLBACK_PX = 32   # napari's row height, if the view cannot tell us


def _panel_settings():
    """Where section collapse state is kept: per install, beside resources.json."""
    from PyQt5.QtCore import QSettings
    try:
        from ..fluorescence_module.resource_budget import state_dir
        path = os.path.join(state_dir(), "viewer_layout.ini")
    except Exception:
        path = os.path.join(os.path.expanduser("~"), ".hibachi", "viewer_layout.ini")
    return QSettings(path, QSettings.IniFormat)


class CollapsibleSection(QWidget):
    """A header that shows or hides the section's body. Remembers its state."""

    def __init__(self, title: str, body: QWidget, key: str,
                 expanded: bool = True, parent=None):
        super().__init__(parent)
        self._key = f"sections/{key}"
        self.body = body

        self.header = QToolButton()
        self.header.setText(title)
        self.header.setCheckable(True)
        self.header.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.header.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.header.setAutoRaise(True)
        self.header.setStyleSheet(
            "QToolButton { border: none; padding: 3px 2px; font-weight: bold;"
            " color: #b0b0b0; text-align: left; }")
        self.header.toggled.connect(self._apply)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.header)
        lay.addWidget(_hline())
        lay.addWidget(body)

        saved = _panel_settings().value(self._key, None)
        if saved is not None:
            expanded = str(saved).lower() in ("true", "1")
        self.header.setChecked(expanded)
        self._apply(expanded, save=False)

    def _apply(self, expanded: bool, save: bool = True) -> None:
        self.header.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.body.setVisible(expanded)
        if save:
            _panel_settings().setValue(self._key, bool(expanded))

    def set_expanded(self, expanded: bool) -> None:
        self.header.setChecked(bool(expanded))

    def is_expanded(self) -> bool:
        return self.header.isChecked()


def _fit_layer_list_to_layers(viewer, view) -> None:
    """Give the layer list room for its layers, instead of a fixed floor.

    The column scrolls as a whole, so the list does not have to fit the screen
    by itself: it asks for enough height to show every layer, between
    _LAYER_ROWS_SHOWN_MIN and _LAYER_ROWS_SHOWN_MAX rows, re-sized as layers
    are added or removed. Past the maximum it scrolls internally, as napari's
    list always has. On a tall screen it also takes the column's spare height.

    napari's list view asks for a large default height of its own (~480 px,
    whatever the layer count), which would push the column into scrolling on
    every screen. Its vertical size hint is therefore ignored and replaced by
    the row-based minimum.
    """
    if view is None:
        return
    view.setSizePolicy(view.sizePolicy().horizontalPolicy(), QSizePolicy.Ignored)
    # Spare height given to the Layers section must reach the list itself, not
    # the layer/viewer button rows napari stacks around it.
    try:
        holder = view.parentWidget().layout()
        holder.setStretchFactor(view, 1)
    except Exception:
        pass

    def _update(*_args) -> None:
        try:
            row_h = _LAYER_ROW_FALLBACK_PX
            if view.model() is not None and view.model().rowCount() > 0:
                hinted = view.sizeHintForRow(0)
                if hinted > 0:
                    row_h = hinted
            # One spare row, so there is always somewhere to drop a dragged
            # layer below the last one.
            shown = max(_LAYER_ROWS_SHOWN_MIN,
                        min(_LAYER_ROWS_SHOWN_MAX, len(viewer.layers) + 1))
            view.setMinimumHeight(shown * row_h + 2 * view.frameWidth() + 4)
        except Exception:
            log.debug("could not size the layer list", exc_info=True)

    _update()
    try:
        viewer.layers.events.inserted.connect(_update)
        viewer.layers.events.removed.connect(_update)
    except Exception:
        pass
    QTimer.singleShot(0, _update)


def build_scrollable_side_panel(viewer, sections) -> Any:
    """Replace the left column with one dock that scrolls as a whole.

    `sections` is a list of ``(title, widget, key, expanded)`` added below
    napari's layer controls and layer list, which are moved in from their own
    docks. Returns the new dock, or None if napari's docks could not be found
    (the caller then falls back to separate docks).

    napari's Window > Layer Controls / Layer List menu items show and hide
    napari's docks. Those are now empty and hidden, so showing one is turned
    into toggling the matching section instead.
    """
    qv = getattr(viewer.window, "_qt_viewer", None)
    try:
        controls_dock = qv.dockLayerControls
        list_dock = qv.dockLayerList
        controls_w = controls_dock.widget()
        list_w = list_dock.widget()
    except Exception:
        log.debug("napari's layer docks were not found", exc_info=True)
        return None
    if controls_w is None or list_w is None:
        return None

    # Detach napari's widgets from their docks (setWidget does not delete the
    # previous widget) and hide the now-empty docks.
    controls_dock.setWidget(QWidget())
    list_dock.setWidget(QWidget())
    controls_dock.hide()
    list_dock.hide()

    content = QWidget()
    column = QVBoxLayout(content)
    column.setContentsMargins(4, 2, 4, 4)
    column.setSpacing(6)

    # The layer controls are exactly their natural height; only the layer list
    # takes spare height on a tall screen.
    controls_w.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
    s_controls = CollapsibleSection("Layer controls", controls_w,
                                    "layer_controls")
    s_layers = CollapsibleSection("Layers", list_w, "layer_list")
    # The layer list view itself, by name: searching the container for "an item
    # view" finds a hidden popup list inside one of napari's buttons first.
    _fit_layer_list_to_layers(viewer, getattr(qv, "layers", None))
    column.addWidget(s_controls)
    column.addWidget(s_layers, 1)
    for title, widget, key, expanded in sections:
        if widget is None:
            continue
        widget.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        column.addWidget(CollapsibleSection(title, widget, key, expanded))

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.NoFrame)
    # Width is never scrolled: the column is as wide as its widest section.
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    scroll.setWidget(content)

    def _fit_width() -> None:
        try:
            need = content.minimumSizeHint().width()
            bar = scroll.verticalScrollBar().sizeHint().width()
            scroll.setMinimumWidth(need + bar + 2)
        except Exception:
            pass
    _fit_width()
    QTimer.singleShot(0, _fit_width)

    # The side panel is a scrollbar wider than napari's own column. Keep the
    # right column's width (the parameter panel) as it was, so that width comes
    # from the canvas instead: the parameters are the part that runs wide.
    window = viewer.window._qt_window
    from PyQt5.QtWidgets import QDockWidget
    right = [(d, d.width()) for d in window.findChildren(QDockWidget)
             if d.isVisible() and window.dockWidgetArea(d) == Qt.RightDockWidgetArea]

    dock = viewer.window.add_dock_widget(scroll, area="left", name="Side panel")
    # Registered on the napari Window (a plain object; the Viewer model does
    # not accept new attributes) so that helpers adding controls later --
    # add_channel_visibility_toggle, the movie recorder, the overlay ROI panel
    # -- append sections here instead of docking separately.
    viewer.window._hibachi_side_panel = {"dock": dock, "column": column,
                                         "fit": _fit_width}

    def _keep_right_width() -> None:
        try:
            live = [(d, w) for d, w in right if d.isVisible()]
            if live:
                window.resizeDocks([d for d, _ in live], [w for _, w in live],
                                   Qt.Horizontal)
        except Exception:
            pass
    _keep_right_width()
    QTimer.singleShot(0, _keep_right_width)

    # Route napari's menu toggles for the two emptied docks to the sections.
    for napari_dock, section in ((controls_dock, s_controls),
                                 (list_dock, s_layers)):
        def _redirect(visible, d=napari_dock, s=section):
            if visible:
                QTimer.singleShot(0, d.hide)
                s.set_expanded(not s.is_expanded())
        napari_dock.visibilityChanged.connect(_redirect)
    return dock


def ensure_side_panel(viewer):
    """The viewer's scrollable side panel, created on first use. None if napari's
    layer docks cannot be found (callers then dock separately, as before)."""
    window = getattr(viewer, "window", None)
    panel = getattr(window, "_hibachi_side_panel", None)
    if panel is not None:
        return panel
    if build_scrollable_side_panel(viewer, []) is None:
        return None
    return getattr(window, "_hibachi_side_panel", None)


def add_side_panel_section(viewer, title: str, widget: QWidget, key: str,
                           expanded: bool = True):
    """Add `widget` as a collapsible section of the side panel.

    Returns the side panel's dock, or None if there is no side panel -- the
    caller then docks `widget` on its own, exactly as before. Every viewer that
    adds controls through the shared helpers (the segmentation viewer and the
    multi-channel overlay alike) therefore gets ONE left column that scrolls as
    a whole, instead of separate docks whose summed minimum heights can make
    the window taller than the screen.
    """
    panel = ensure_side_panel(viewer)
    if panel is None:
        return None
    try:
        widget.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        panel["column"].addWidget(CollapsibleSection(title, widget, key, expanded))
        panel["fit"]()
        QTimer.singleShot(0, panel["fit"])
    except Exception:
        log.debug("could not add %r to the side panel", title, exc_info=True)
        return None
    return panel["dock"]


def make_channel_visibility_button(viewer) -> QPushButton:
    """Build (and fully wire) the all-channels hide/show toggle button.

    Returned bare so it can either get its own dock (add_channel_visibility_toggle,
    used by the cross-channel viewer) or be folded into a larger panel.
    """
    btn = QPushButton()
    btn.setToolTip("Hide or show every channel at once, instead of toggling each "
                   "layer's eye icon individually.")

    def _any_visible():
        return any(getattr(l, "visible", False) for l in viewer.layers)

    def _refresh():
        btn.setText("🙈 Hide All Channels" if _any_visible()
                    else "👁️ Show All Channels")

    def _toggle():
        hide = _any_visible()          # something is visible -> hide everything
        for layer in list(viewer.layers):
            try:
                layer.visible = not hide
            except Exception:
                pass
        _refresh()

    btn.clicked.connect(_toggle)
    _refresh()
    # Keep the label correct as layers are added/removed (e.g. after processing).
    try:
        viewer.layers.events.inserted.connect(lambda e: _refresh())
        viewer.layers.events.removed.connect(lambda e: _refresh())
    except Exception:
        pass

    return btn


def add_channel_visibility_toggle(viewer):
    """Add one button, docked immediately under the channel (layer) list, that
    toggles every layer between all-hidden and all-shown. The label reflects the
    action it will perform next.

    Kept as a standalone dock for viewers that have no other controls (the
    cross-channel viewer). The segmentation viewer folds the same button into its
    single merged control panel instead -- see build_segmentation_control_panel.
    """
    btn = _compactify(make_channel_visibility_button(viewer))

    container = QWidget()
    lay = QVBoxLayout(container)
    lay.setContentsMargins(5, 3, 5, 3)
    lay.addWidget(btn)

    side = add_side_panel_section(viewer, "Channels", container, "channels")
    if side is not None:
        return side
    dock = viewer.window.add_dock_widget(container, area="left", name="Channels")
    # Cap it and move it to sit directly below the layer list.
    _lock_panel_height(container, dock)
    _give_layer_list_room(viewer, dock)
    return dock


def build_segmentation_control_panel(viewer, gui_manager):
    """Build the single merged left-hand control panel for the segmentation viewer.

    Replaces what used to be four separate left docks (Navigation, Channels,
    Processing Control, ROI / Sub-region -- four title bars and eight stacked
    full-width rows) with one dock, section hairlines, and paired button rows.

    Returns (container, refresh_nav). The caller docks the container and is free
    to call refresh_nav(); all signal wiring is already done here.
    """
    container = QWidget()
    outer = QVBoxLayout(container)
    outer.setContentsMargins(6, 4, 6, 6)
    outer.setSpacing(4)

    # ---- Processing ------------------------------------------------------- #
    # Navigation (Back / Forward) is non-destructive: it never deletes results.
    # Computing is a separate, explicit action (Process), which is the only thing
    # that clears downstream results. Forward is allowed only into already-
    # processed steps and disables at the first unprocessed one; all the
    # enable/frontier logic lives in the gui_manager.
    #
    # No "Processing" section header here: it is the first thing in the panel and
    # the status line below already names the step, so the header would only cost
    # height.

    # The step name lives here rather than in the button label. It used to be
    # interpolated into the button text, which made the button demand enough
    # width for "Re-process Step 4: Calculate Features (clears later results)"
    # and dragged the whole left column wide. Two lines are reserved so the
    # panel's height never changes as the text does.
    status = QLabel("")
    status.setWordWrap(True)
    status.setAlignment(Qt.AlignLeft | Qt.AlignTop)
    _sf = status.font()
    _sf.setPointSize(max(7, _sf.pointSize() - 1))
    status.setFont(_sf)
    status.setStyleSheet("color: #a8a8a8;")
    status.setFixedHeight(status.fontMetrics().height() * 2 + 4)
    outer.addWidget(status)

    btn_process = _compact_button(
        "\u2699 Process Current Step",
        "Process this step with the current parameters.\n"
        "Re-processing a step clears the results of every step after it.",
        height=_PANEL_PRIMARY_HEIGHT,
    )
    outer.addWidget(btn_process)

    # Back and Forward are a natural pair -> one row instead of two.
    nav_row = QHBoxLayout()
    nav_row.setContentsMargins(0, 0, 0, 0)
    nav_row.setSpacing(4)
    btn_back = _compact_button(
        "\u25c0 Back",
        "Go to the previous step. Non-destructive \u2014 results are kept.\n"
        "If you changed parameters here, you'll be asked to discard them or\n"
        "process this step first.",
    )
    btn_forward = _compact_button(
        "Forward \u25b6",
        "Go to the next step (no computation). Enabled only for steps that are\n"
        "already processed; disabled once you reach the first unprocessed step.",
    )
    nav_row.addWidget(btn_back)
    nav_row.addWidget(btn_forward)
    outer.addLayout(nav_row)

    # ---- Sub-region (ROI) ------------------------------------------------- #
    # The section header carries the name, so the old redundant in-panel
    # "Sub-region (ROI)" QLabel is gone, and the three buttons share one row.
    outer.addWidget(_section_header("Sub-region (ROI)"))

    roi_row = QHBoxLayout()
    roi_row.setContentsMargins(0, 0, 0, 0)
    roi_row.setSpacing(4)
    btn_draw = _compact_button(
        "\u270f Draw",
        "Add a polygon layer to draw a sub-region.\n"
        "Click to add vertices, double-click to close.",
    )
    btn_confirm = _compact_button(
        "\u2713 Apply",
        "Crop to the drawn polygon and process only that region.\n"
        "Parameters tuned here can be transferred to the full image\n"
        "via 'Set New Channel Config' in the Project View.",
    )
    btn_clear = _compact_button(
        "\u2717 Clear",
        "Remove the drawing layer and leave region mode.\n"
        "The region and its results are KEPT on disk \u2014 use Delete\n"
        "to remove one permanently.",
    )
    btn_open = _compact_button(
        "\u2937 Open region",
        "Step into one of this image's saved regions without\n"
        "closing the viewer. Saved regions are outlined on the\n"
        "full image.",
    )
    btn_delete = _compact_button(
        "\U0001f5d1 Delete region",
        "Delete a saved region and everything computed on it.\n"
        "Full-image results are not affected. Cannot be undone.",
    )
    # Restart used to be a button on the "Resume previous session?" prompt that
    # appeared every time a part-processed channel was opened. Removing that
    # prompt would have left no way to start a channel over, so it is here --
    # deliberate rather than in the way.
    btn_restart = _compact_button(
        "\u21ba Restart processing",
        "Choose a step to restart from: its results and those of\n"
        "every later step are deleted, earlier steps' are kept.\n"
        "Step 1 restarts from scratch. Asks for confirmation.\n"
        "Cannot be undone.",
    )
    btn_draw.clicked.connect(gui_manager.draw_roi)
    btn_confirm.clicked.connect(gui_manager.confirm_roi)
    btn_clear.clicked.connect(gui_manager.clear_roi)
    btn_open.clicked.connect(gui_manager.open_roi_session)
    btn_delete.clicked.connect(gui_manager.delete_roi_session)
    btn_restart.clicked.connect(gui_manager.restart_processing)
    for _b in (btn_draw, btn_confirm, btn_clear):
        roi_row.addWidget(_b)
    outer.addLayout(roi_row)

    # Second row: acting on regions that already exist, kept apart from the
    # draw/apply/clear flow above so Delete is not adjacent to Clear.
    roi_row2 = QHBoxLayout()
    roi_row2.setContentsMargins(0, 0, 0, 0)
    roi_row2.setSpacing(4)
    for _b in (btn_open, btn_delete):
        roi_row2.addWidget(_b)
    outer.addLayout(roi_row2)

    # ---- Channels --------------------------------------------------------- #
    # A hairline rather than a section header: the button labels itself.
    outer.addWidget(_hline())
    outer.addWidget(_compactify(make_channel_visibility_button(viewer)))

    # ---- Start over -------------------------------------------------------- #
    outer.addWidget(_hline())
    outer.addWidget(btn_restart)

    # ---- Leave ------------------------------------------------------------ #
    outer.addWidget(_hline())
    outer.addWidget(
        _compactify(make_back_to_project_button(viewer, gui_manager))
    )

    # ---- Behaviour (unchanged semantics) ---------------------------------- #
    def refresh_nav():
        # While a step is processing, leave the buttons as the process-start
        # handler set them; this also avoids a race when "Process now" is
        # chosen from the Back prompt (which starts processing synchronously).
        worker = getattr(gui_manager, "worker", None)
        if worker is not None and worker.isRunning():
            return
        idx = gui_manager.current_step["value"]
        total = gui_manager.num_steps
        btn_back.setEnabled(gui_manager.can_go_back())
        btn_forward.setEnabled(gui_manager.can_go_forward())
        can_proc = gui_manager.can_process()
        btn_process.setEnabled(can_proc)
        if can_proc and idx < total:
            step_name = gui_manager.processing_steps[idx]
            display = gui_manager.step_display_names.get(step_name, step_name)
            if gui_manager.is_current_step_dirty():
                btn_process.setText(f"\u2699 Re-process Step {idx + 1}")
                status.setText(
                    f"Step {idx + 1}/{total} \u00b7 {display}\n"
                    "Re-processing clears later results."
                )
            else:
                btn_process.setText(f"\u2699 Process Step {idx + 1}")
                status.setText(f"Step {idx + 1}/{total} \u00b7 {display}")
        elif gui_manager.valid_frontier() >= total:
            btn_process.setText("\u2713 All Steps Complete")
            status.setText(f"All {total} steps complete.")
        else:
            btn_process.setText("\u2699 Process Current Step")
            status.setText(f"Step {idx + 1}/{total}")

    def on_back():
        gui_manager.go_back()
        refresh_nav()

    def on_forward():
        gui_manager.go_forward()
        refresh_nav()

    def on_process():
        # Asynchronous: process_started disables the buttons, process_finished
        # re-runs refresh_nav once the step (and any advance) has completed.
        gui_manager.execute_processing_step()

    btn_back.clicked.connect(on_back)
    btn_forward.clicked.connect(on_forward)
    btn_process.clicked.connect(on_process)

    def disable_buttons_during_process():
        btn_back.setEnabled(False)
        btn_forward.setEnabled(False)
        btn_process.setEnabled(False)
        btn_process.setText("Processing\u2026")
        status.setText("Processing \u2014 please wait.")

    gui_manager.process_started.connect(disable_buttons_during_process)
    gui_manager.process_finished.connect(refresh_nav)
    # Editing a parameter can change the frontier (this step becomes dirty),
    # so re-evaluate the buttons whenever a value changes.
    gui_manager.params_edited.connect(refresh_nav)

    return container, refresh_nav


def close_viewer_on_error(viewer):
    """Context manager: close `viewer` if the guarded block raises, then re-raise.

    A napari window is owned by Qt, so it is NOT garbage-collected when the
    function that created it unwinds. Any failure between creating a viewer and
    finishing its setup therefore leaves a live window holding a GL context and
    whatever data was loaded, for the rest of the session -- and because those
    windows are visible top-level napari widgets, `_has_open_napari_viewer()`
    counts them, so the app can no longer reach its quit condition either.

    Accumulating contexts this way is a plausible route to a GPU driver reset
    (observed once as `amdgpu: ... context is lost` followed by SIGABRT), which
    is why this is a guard rather than a nicety.

    Cleanup never masks the original exception.
    """
    import contextlib

    @contextlib.contextmanager
    def _guard():
        try:
            yield
        except BaseException:
            if viewer is not None:
                try:
                    viewer.close()
                    lifecycle("viewer.setup.failed.closed")
                except Exception as close_exc:
                    log.warning("Could not close a partially-set-up viewer: %s",
                                close_exc)
                gc.collect()
            raise

    return _guard()


def _show_render_mode(viewer) -> None:
    """Say so in the viewer when it draws without the graphics card.

    The launcher chooses software rendering when the graphics driver cannot
    provide what napari needs (see launcher/gpu_env.py). Everything still works,
    but slowly -- and a slow viewer that does not explain itself looks like a
    bug in HIBACHI. The note is permanent, with the reason in its tooltip.
    """
    if os.environ.get("HIBACHI_GL_MODE") != "software":
        return
    reason = os.environ.get("HIBACHI_GL_REASON") or "set in the environment"
    try:
        label = QLabel("\u26a0 Software rendering \u2014 no graphics-card "
                       "acceleration")
        label.setToolTip(
            "The viewer is drawing without the graphics card, so large images "
            "open and move slowly. Results are not affected.\n\n"
            f"Reason: {reason}\n\n"
            "Updating the graphics driver, or running HIBACHI on the computer "
            "itself rather than over Remote Desktop, usually restores it.")
        label.setStyleSheet("color: #e0a040; padding: 0 8px;")
        viewer.window._qt_window.statusBar().addPermanentWidget(label)
        log.info("viewer is using software rendering: %s", reason)
    except Exception:
        log.debug("could not show the rendering-mode note", exc_info=True)


def _record_viewer_renderer(viewer) -> None:
    """Ask the viewer's OWN OpenGL context what it renders on, and keep it.

    The launcher's probe runs before the app exists, in a separate process;
    driver profiles (NVIDIA Control Panel, AMD Software) can put the real
    viewer somewhere else. This is the ground truth: the context napari draws
    with. Kept in the process environment for the Settings tab and logged.
    """
    try:
        canvas = viewer.window._qt_viewer.canvas
        scene = getattr(canvas, "_scene_canvas", canvas)
        scene.set_current()
        from vispy.gloo import gl
        renderer = str(gl.glGetParameter(gl.GL_RENDERER) or "")
        vendor = str(gl.glGetParameter(gl.GL_VENDOR) or "")
    except Exception:
        log.debug("could not read the viewer's OpenGL renderer", exc_info=True)
        return
    if renderer:
        os.environ["HIBACHI_VIEWER_RENDERER"] = renderer
        log.info("viewer OpenGL renderer: %s (%s)", renderer, vendor)


class _StopStepOnClose(QObject):
    """Stop a running step when its viewer window is closed.

    Closing the window used to skip the stop that Back to Project performs:
    the step's thread kept running (or stayed blocked waiting for its worker
    processes), the app quit underneath it -- "QThread: Destroyed while thread
    is still running", a SIGABRT -- and the step's half-written artifact was
    left on disk, where the next open read it as a finished step. Runs on the
    Close event, while the window and the manager are still intact, the same
    stop Back to Project uses: cancel the step, kill its worker processes,
    delete its partial artifact, detach the thread so the quit-time cleanup
    waits for it.
    """

    def __init__(self, gui_manager, parent=None):
        super().__init__(parent)
        self._gui_manager = gui_manager

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Close and self._gui_manager is not None:
            lifecycle("viewer.close.stop_step")
            try:
                self._gui_manager._stop_worker_safely()
            except Exception:
                log.exception("Could not stop the running step on window close")
        return False


def _handle_napari_close() -> None:
    """Callback when Napari closes."""
    lifecycle("napari.destroyed", {"note": "qt window destroyed signal fired"})
    QTimer.singleShot(100, _check_if_last_window)

def interactive_segmentation_with_config(selected_folder: str = None,
                                         project_manager=None,
                                         roi_name: str = None) -> None:
    """Launches Napari with the DynamicGUIManager for a single sample.

    `roi_name` opens a specific saved region instead of the full image. Without it
    the manager behaves as before: full image, or a prompt when the channel has a
    saved region.
    """
    try:
        from .gui_manager import (
            DynamicGUIManager, is_supported_mode, unsupported_mode_message,
        )
    except ImportError:
        return

    app = QApplication.instance() or QApplication(sys.argv)
    viewer = None
    
    try:
        if not selected_folder:
            raise ValueError("No folder selected.")
            
        contents = os.listdir(selected_folder)
        tif = next(
            (f for f in contents if f.lower().endswith(('.tif', '.tiff'))), None
        )
        yml = next(
            (f for f in contents if f.lower().endswith(('.yaml', '.yml'))), None
        )
        
        if not tif or not yml:
            raise FileNotFoundError("Missing TIF/YAML files in folder.")

        file_loc = os.path.join(selected_folder, tif)
        with open(os.path.join(selected_folder, yml), 'r') as f:
            config = yaml.safe_load(f)
        mode = config.get('mode')

        # Validate the mode BEFORE anything expensive or stateful is built.
        # Creating the viewer first and finding out afterwards left a live napari
        # window -- and its GL context and image -- orphaned on every attempt,
        # because the failure happens inside DynamicGUIManager's constructor, so
        # there is no manager to run shutdown_and_cleanup(). Those windows are
        # also visible top-level napari widgets, so _has_open_napari_viewer()
        # counted them and the app could no longer reach its quit condition.
        if not is_supported_mode(mode):
            lifecycle("viewer.open.rejected", {
                "folder": os.path.basename(selected_folder),
                "mode": mode,
                "reason": "unsupported mode",
            })
            log.warning("Refusing to open %r: unsupported mode %r",
                        selected_folder, mode)
            QMessageBox.warning(None, "This config cannot be opened",
                                unsupported_mode_message(mode, selected_folder))
            app_state.show_project_view_signal.emit()
            return

        # Prepare a fast preview BEFORE the viewer exists. Adding a
        # 928-megapixel layer freezes napari's main thread while it downscales
        # the plane to fit the GPU's texture limit and builds a thumbnail, so
        # an unprepared image locks the window for minutes. Does nothing when
        # the preview is already current, or when the image is small enough not
        # to need one.
        try:
            from .display_pyramid import build_with_progress
            build_with_progress([file_loc])
        except Exception as exc:
            # The image still opens without a preview, just slowly.
            log.warning("Could not prepare a display preview: %s", exc)

        image_stack = tiff.memmap(file_loc, mode='r') 
        lifecycle("viewer.open", {
            "folder": os.path.basename(selected_folder),
            "mode": mode,
            "shape": getattr(image_stack, "shape", None),
            "dtype": str(getattr(image_stack, "dtype", "?")),
        })
        viewer = napari.Viewer(title=f"Segmentation: {os.path.basename(selected_folder)}")

        qt_window = viewer.window._qt_window
        qt_window.destroyed.connect(_handle_napari_close)
        _show_render_mode(viewer)
        # After the window is shown, when its context exists.
        QTimer.singleShot(0, lambda: _record_viewer_renderer(viewer))

        # Open maximized and bring to the foreground so the user doesn't have to
        # click the app icon to surface it.
        try:
            qt_window.showMaximized()
            qt_window.raise_()
            qt_window.activateWindow()
        except Exception:
            pass

        gui_manager = DynamicGUIManager(viewer, config, image_stack, file_loc, mode,
                                        roi_name=roi_name,
                                        project_manager=project_manager)
        control_panel, refresh_nav = build_segmentation_control_panel(
            viewer, gui_manager
        )
        _close_stopper = _StopStepOnClose(gui_manager, qt_window)
        qt_window.installEventFilter(_close_stopper)

        # Movie recorder (3D samples only: rotation or Z fly-through), a
        # section of the side panel.
        # The cross-channel overlay adds this too; single-channel projects open
        # here instead, so without this the turntable would be unavailable to
        # them. Gated on a 3D image and a non-2D mode; failure must never block
        # the viewer, so it is best-effort.
        try:
            _shape = getattr(image_stack, "shape", None)
            # Rank comes from the config's dimension block, not the mode string,
            # which is now the same for every project. The shape alone is not
            # enough: a 2D image with a channel axis is also three-dimensional,
            # and the mode test is what used to exclude it. `config_ndim`
            # returns None when a config declares nothing, in which case fall
            # back to the shape rather than refusing outright.
            from .metadata import config_ndim
            _declared = config_ndim(config)
            _is_3d = (
                _shape is not None and len(_shape) >= 3
                and (_declared == 3 if _declared is not None else True)
            )
            rotation_widget = None
            if _is_3d:
                from ..fluorescence_module.turntable import make_turntable_widget
                rotation_widget = make_turntable_widget(viewer)
        except Exception as exc:
            rotation_widget = None
            log.warning("Could not add 3D rotation recorder: %s", exc)

        # One scrollable side panel instead of four stacked docks, so the
        # window can never be taller than the screen (see the comment above
        # build_scrollable_side_panel).
        side = build_scrollable_side_panel(viewer, [
            ("Controls", control_panel, "controls", True),
            ("Movie", rotation_widget, "rotation", True),
        ])
        if side is None:
            # napari's docks moved in some version: keep the old layout.
            control_dock = viewer.window.add_dock_widget(
                control_panel, area="left", name="Controls")
            _lock_panel_height(control_panel, control_dock)
            _give_layer_list_room(viewer, control_dock)
            if rotation_widget is not None:
                viewer.window.add_dock_widget(
                    rotation_widget, area="left", name="Rotation")
        refresh_nav()

    except Exception as e:
        log.exception("Failed to open segmentation viewer for %r", selected_folder)
        # A viewer created before the failure MUST be closed here. Setup did not
        # finish, so no DynamicGUIManager exists to tear it down, and napari
        # windows are not garbage-collected while Qt still holds them: the window
        # stayed open, holding its GL context and the image, for the rest of the
        # session. Repeated attempts accumulated contexts, and a visible orphan
        # also blocks the app's "no project window and no open viewer" quit path.
        if viewer is not None:
            try:
                viewer.close()
                lifecycle("viewer.open.failed.closed", {
                    "folder": os.path.basename(selected_folder or ""),
                })
            except Exception as close_exc:
                # Never let cleanup mask the original error.
                log.warning("Could not close the partially-opened viewer: %s",
                            close_exc)
            viewer = None
            gc.collect()
        QMessageBox.critical(None, "Error", str(e))
        app_state.show_project_view_signal.emit()

def _apply_app_identity(app: QApplication) -> None:
    """
    Give the running application its name and icon.

    The window/taskbar/dock icon comes from QApplication.setWindowIcon -- NOT
    from the .desktop file -- so this is what makes the icon appear while the
    app is running, on every platform. setDesktopFileName links the running
    window to the installed `hibachi.desktop` entry on Linux (GNOME/Wayland).
    """
    app.setApplicationName("HIBACHI")
    app.setApplicationDisplayName("HIBACHI")
    app.setOrganizationName("HIBACHI")
    try:
        # Qt >= 5.7; ties the running window to hibachi.desktop on Linux.
        app.setDesktopFileName("hibachi")
    except Exception:
        pass
    icon = app_icon_path()
    if icon:
        app.setWindowIcon(QIcon(icon))


def launch_image_segmentation_tool() -> QApplication:
    """Main entry point for the GUI application."""
    app = QApplication.instance() or QApplication(sys.argv)
    _apply_app_identity(app)
    
    # Prevent Napari from attempting to shut down the global app lifecycle 
    # when a viewer closes. This prevents the `_close_app` TypeError on macOS.
    app.setQuitOnLastWindowClosed(False)

    # Stop any still-running QThreads (notably napari's StatusChecker) the moment
    # we quit, so they aren't destroyed while running -> prevents the SIGABRT
    # (code -6) crash on exit. See _stop_running_qthreads_before_teardown.
    _install_shutdown_hook(app)

    def show_pv():
        if not app_state.project_view_window:
            app_state.project_view_window = ProjectViewWindow(ProjectManager())
        pv = app_state.project_view_window
        pv.showNormal()          # de-minimise if needed
        pv.show()
        pv.raise_()
        pv.activateWindow()

    app_state.show_project_view_signal.connect(show_pv)
    show_pv()
    return app

def make_back_to_project_button(viewer: napari.Viewer, gui_manager: Any) -> QPushButton:
    """Creates the bare 'Back to Project List' button, fully wired.

    Returned without its own container/dock so it can be folded into the merged
    control panel. create_back_to_project_button still wraps it in a QWidget for
    any caller that wants a standalone dockable widget.
    """
    def _do():
        nonlocal viewer, gui_manager

        # Each numbered step below is logged so that if the process aborts
        # (SIGABRT / "code -6") during teardown, the last breadcrumb in the log
        # tells us exactly which step it died on -- the faulthandler dump then
        # names the thread/line.
        lifecycle("back_to_project.click")

        # 1. Clean up background tasks and data
        if gui_manager:
            lifecycle("cleanup.begin")
            gui_manager.shutdown_and_cleanup()
            gui_manager = None
            lifecycle("cleanup.end")

        # 2. Show project view first
        app_state.show_project_view_signal.emit()

        # 3. Safely close Napari
        if viewer:
            v = viewer
            viewer = None  # Break Python reference cycle

            try:
                # Hide immediately for responsiveness
                if hasattr(v.window, '_qt_window'):
                    v.window._qt_window.hide()

                # CRITICAL FIX: Use Napari's native close() instead of qt_win.close().
                # This ensures the internal app_model deregisters its actions properly
                # and prevents the 'in_n_out missing window' TypeError on macOS.
                lifecycle("napari.close.scheduled", {"delay_ms": 50})
                QTimer.singleShot(50, lambda: (lifecycle("napari.close.invoke"), v.close()))
            except Exception:
                log.exception("Error while closing napari viewer")

            # Force GC to collect the Python Napari viewer object
            QTimer.singleShot(200, lambda: (lifecycle("gc.collect.post_close"), gc.collect()))

    btn = QPushButton("\u2190 Back to Project List")
    btn.clicked.connect(_do)
    return btn


def create_back_to_project_button(viewer: napari.Viewer, gui_manager: Any) -> QWidget:
    """Standalone dockable wrapper around make_back_to_project_button.

    Retained for backwards compatibility -- it is re-exported from helper_funcs.
    The segmentation viewer no longer uses it; it embeds the bare button in the
    merged control panel instead.
    """
    w = QWidget()
    l = QVBoxLayout()
    w.setLayout(l)
    l.addWidget(_compactify(make_back_to_project_button(viewer, gui_manager)))
    l.setContentsMargins(5, 5, 5, 5)
    return w