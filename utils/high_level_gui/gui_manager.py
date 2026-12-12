import os
import sys
import threading
import gc
import copy
import json
import shutil
import time
import traceback
import yaml  # type: ignore
from typing import Dict, Any, List, Optional, Tuple, Union

import numpy as np
from .napari_shortcuts import shape_edit_block
from .long_paths import extended
# NOTE: skimage.draw.polygon used to be imported here for ROI masking. All
# polygon rasterisation now goes through roi_sharing.polygon_mask /
# rasterize_polygon_band, which bands its work instead of returning per-pixel
# coordinate arrays. Do not reintroduce it: on a whole-slide region the
# coordinate arrays alone are hundreds of GB and the process is killed.
from PyQt5.QtWidgets import (  # type: ignore
    QMessageBox, QWidget, QVBoxLayout, QScrollArea, QLabel,
    QTextEdit, QProgressBar, QApplication, QPushButton, QFileDialog, QDockWidget, QLayout
)
from PyQt5.QtCore import QThread, pyqtSignal, QObject, Qt, QTimer  # type: ignore
from PyQt5.QtGui import QTextCursor  # type: ignore
import napari  # type: ignore

# --- Relative Imports ---
try:
    from ..fluorescence_module.fluorescence_strategy import FluorescenceStrategy
    from ..fluorescence_module.config_migration import (
        UNIFIED_MODE, config_basename, find_config_path, find_processed_dir,
        normalise_mode)
    from .processing_strategies import ProcessingStrategy
    from .helper_funcs import create_parameter_widget
except ImportError as e:
    print(f"Error importing dependencies in gui_manager.py: {e}")
    raise

# Diagnostics. Best-effort with a plain-logger fallback so this module always
# imports even if logging_setup is somehow absent.
try:
    from .logging_setup import get_logger, lifecycle
    log = get_logger("gui_manager")
except Exception:  # pragma: no cover
    import logging as _logging
    log = _logging.getLogger("hibachi.gui_manager")

    def lifecycle(event, fields=None):
        log.info("%s %s", event, " ".join(f"{k}={v!r}" for k, v in (fields or {}).items()))


# =============================================================================
# 0. Processing-mode registry
# =============================================================================
# Single source of truth for which modes this build can open. It lives at module
# level (rather than inline in DynamicGUIManager.__init__) so callers can check a
# mode BEFORE building a napari viewer -- constructing the viewer first and
# discovering the mode is unsupported afterwards leaked a live GL context on
# every attempt.

#: mode string -> strategy class. The one place this mapping is defined; both
#: DynamicGUIManager and the pre-viewer validation in app_launch read it.
STRATEGY_CLASSES: Dict[str, Any] = {
    UNIFIED_MODE: FluorescenceStrategy,
}

SUPPORTED_MODES: Tuple[str, ...] = tuple(STRATEGY_CLASSES)

#: Modes that earlier versions wrote into configs and this build no longer has.
#: Both former ramified modes are the fluorescence pipeline under an old name,
#: so both point at the single surviving mode.
RETIRED_MODES: Dict[str, str] = {
    'ramified': UNIFIED_MODE,
    'ramified_2d': UNIFIED_MODE,
}


def strategy_for(mode: Any):
    """
    Strategy class for `mode`, or None if this build cannot open it.

    Every lookup goes through `normalise_mode` because saved projects still
    carry 'fluorescence_2d' (and older ones 'ramified'), and the registry now
    has one entry. Looking up the raw string would return None for those
    projects and report them as unsupported -- the strategy is the same class
    either way, since rank comes from the data.
    """
    return STRATEGY_CLASSES.get(normalise_mode(mode))


def is_supported_mode(mode: Any) -> bool:
    """True if this build can open a config with this mode."""
    return strategy_for(mode) is not None


def unsupported_mode_message(mode: Any, folder: str = "") -> str:
    """Explain an unopenable mode and how to fix it.

    A config carrying a retired mode is not corrupt -- it was written by an older
    HIBACHI whose pipeline has since been replaced. The fix is to apply a current
    config, which preserves the image's dimensions, so the message says so
    rather than leaving the user with a dead project.
    """
    mode_str = str(mode) if mode else "(none)"
    where = f"\n\nFolder:\n{folder}" if folder else ""

    if mode_str in RETIRED_MODES:
        replacement = RETIRED_MODES[mode_str]
        return (
            f"This image is configured for '{mode_str}', which was removed from "
            "HIBACHI and is no longer available.\n\n"
            "To use it again, select it in the project window and choose "
            f"'Set New Channel Config', picking a '{replacement}' config. Your "
            "image dimensions are preserved; only the processing parameters "
            f"change.{where}"
        )

    supported = ", ".join(SUPPORTED_MODES)
    return (
        f"This image's config specifies mode '{mode_str}', which this version of "
        f"HIBACHI cannot open.\n\nSupported modes are: {supported}.\n\n"
        "Use 'Set New Channel Config' in the project window to apply a current "
        f"config (your image dimensions are preserved).{where}"
    )


class UnsupportedModeError(ValueError):
    """A config's mode has no strategy in this build. Carries a usable message."""

    def __init__(self, mode: Any, folder: str = ""):
        self.mode = mode
        super().__init__(unsupported_mode_message(mode, folder))


# =============================================================================
# 1. Output Redirector
# =============================================================================

class OutputStream(QObject):
    """
    Captures stdout/stderr for the GUI log widget, and does NOT touch the GUI.

    This used to emit one Qt signal per `write`, connected straight to the
    widget's insert-and-scroll. `print` issues two writes per line (the text,
    then the newline), and step 4 emits on the order of a million lines on a
    real 2D volume, so that was ~2 M queued cross-thread events each causing a
    text insert and an `ensureCursorVisible()` relayout on the GUI thread. The
    window stopped responding for the duration of the step, and no amount of
    work on the pipeline side fixed it because the cost was in the sink.

    Now `write` only appends to a buffer under a lock -- cheap, and safe from
    any thread -- and the window drains it on a timer. `flush` is a real flush
    of the passthrough rather than a no-op.

    `passthrough` is the stream stdout was pointing at before the redirect, so
    the lines still reach the launcher's pipe and therefore `hibachi-child.log`.
    Previously the redirect swallowed them and the only copy was in the widget,
    which is also the thing that gets cleared between steps.

    `max_chars` bounds what is held while the GUI is behind: past the cap the
    OLDEST buffered text is dropped, with a marker, because a run that printed
    a million lines is not going to be read from the top.
    """
    def __init__(self, passthrough: Any = None, max_chars: int = 1_000_000):
        super().__init__()
        self._passthrough = passthrough
        self._max_chars = int(max_chars)
        self._buf: List[str] = []
        self._chars = 0
        self._dropped = 0
        self._lock = threading.Lock()

    def write(self, text: str) -> None:
        text = str(text)
        if self._passthrough is not None:
            try:
                self._passthrough.write(text)
            except Exception:
                pass
        with self._lock:
            self._buf.append(text)
            self._chars += len(text)
            while self._chars > self._max_chars and len(self._buf) > 1:
                self._chars -= len(self._buf.pop(0))
                self._dropped += 1

    def drain(self) -> str:
        """Everything buffered since the last call, as one string."""
        with self._lock:
            if not self._buf:
                return ""
            out = "".join(self._buf)
            dropped = self._dropped
            self._buf.clear()
            self._chars = 0
            self._dropped = 0
        if dropped:
            out = f"[... {dropped} earlier log chunks dropped ...]\n" + out
        return out

    def flush(self) -> None:
        if self._passthrough is not None:
            try:
                self._passthrough.flush()
            except Exception:
                pass


# =============================================================================
# 2. Background Worker Thread
# =============================================================================

import atexit
import subprocess
from contextlib import contextmanager

# Cancellation lives in `resource_budget` (fluorescence_module) rather than in a
# module of its own: it is the other half of the same question -- a budget says
# how much of the machine a run may use, this says for how long -- and every
# pipeline step already imports that module.
try:
    from ..fluorescence_module.resource_budget import (
        ProcessingCancelled,
        bind_run as _bind_run,
        clear_cancel as _cancel_clear,
        new_run_token as _new_run_token,
        request_cancel as _cancel_request,
        unbind_run as _unbind_run,
    )
except ImportError:  # pragma: no cover - direct script execution
    from resource_budget import (
        ProcessingCancelled,
        bind_run as _bind_run,
        clear_cancel as _cancel_clear,
        new_run_token as _new_run_token,
        request_cancel as _cancel_request,
        unbind_run as _unbind_run,
    )

_orphan_threads = []
_quit_hook_connected = False

def _cleanup_all_orphans():
    """Stop every lingering step at app exit, so no copy of the app stays behind.

    Ask first, kill the step's worker processes, then wait. Never
    `QThread.terminate()`: stopping a thread that is running Python at an
    arbitrary instruction can leave the interpreter lock held, and the process
    then hangs on exit -- the window is gone but the app keeps running in the
    background until it is killed. If a thread still has not stopped after the
    grace period, the process exits hard instead (logs flushed first).
    """
    pending = [w for w in _orphan_threads if w is not None]
    if pending:
        lifecycle("orphan_threads.cleanup", {"count": len(pending)})
    _cancel_request()                        # every run, and code outside one
    for worker in pending:
        tok = getattr(worker, "cancel_token", None)
        if tok is not None:
            _cancel_request(tok)
    try:
        _terminate_new_children(set())       # all of this app's worker processes
    except Exception:
        log.exception("Error stopping worker processes")
    deadline_ms = 10_000
    stuck = []
    for worker in list(pending):
        try:
            if worker.isRunning():
                log.warning("Waiting for orphan worker thread to stop: %r", worker)
                if not worker.wait(deadline_ms):
                    stuck.append(worker)
                # Only the FIRST thread gets the full grace period.
                deadline_ms = 1_000
        except Exception:
            log.exception("Error stopping orphan thread")
    _orphan_threads.clear()
    if stuck:
        log.warning("%d worker thread(s) did not stop; exiting without waiting for them.", len(stuck))
        try:
            import logging as _lg
            _lg.shutdown()
        except Exception:
            pass
        os._exit(0)

def _register_quit_hook():
    global _quit_hook_connected
    if not _quit_hook_connected:
        app = QApplication.instance()
        if app:
            app.aboutToQuit.connect(_cleanup_all_orphans)
        atexit.register(_cleanup_all_orphans)
        _quit_hook_connected = True

def _cleanup_orphan_thread(worker):
    """Safely cleans up an orphaned worker thread after it finishes."""
    try:
        if _orphan_threads is not None and worker in _orphan_threads:
            _orphan_threads.remove(worker)
        if worker is not None:
            worker.deleteLater()
    except Exception:
        pass


def _snapshot_child_pids() -> set:
    """PIDs of every child process this (GUI) process currently owns.

    Captured just before a step starts so we can tell that step's newly-spawned
    workers apart from anything that was already running."""
    try:
        import psutil  # already a project dependency
        return {c.pid for c in psutil.Process().children(recursive=True)}
    except Exception:
        return set()


def _terminate_new_children(baseline_pids: set) -> None:
    """Kill every worker process spawned since ``baseline_pids`` was taken.

    Interactive processing runs in a worker *thread*, but the heavy lifting is
    fanned out to multiprocessing.Pool workers that are child processes of the
    GUI. Killing the thread mid-call is unsafe (it can strand the GIL), so when
    the user leaves the image we instead kill the *processes* it spawned — that
    is what actually stops the computation. Anything already alive at baseline
    (i.e. not part of this run) is left untouched. Mirrors the batch path, which
    likewise cancels by killing processes rather than threads."""
    try:
        import psutil
        me = psutil.Process()
    except Exception:
        return

    victims = []
    try:
        for c in me.children(recursive=True):
            if c.pid not in baseline_pids:
                victims.append(c)
    except Exception:
        return
    if not victims:
        return

    for c in victims:
        try:
            c.terminate()  # SIGTERM first for a clean shutdown
        except Exception:
            pass
    try:
        _, alive = psutil.wait_procs(victims, timeout=1.5)
    except Exception:
        alive = victims
    for c in alive:
        try:
            c.kill()  # hard-kill anything that ignored SIGTERM
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Keeping the machine awake while a run is in progress
# ---------------------------------------------------------------------------
# A multi-hour batch on a laptop, or on a desktop with a default power plan, is
# otherwise suspended once the user stops touching it. That stalls the run and
# can corrupt a step that was mid-write when the OS suspended it.
#
# Usage: wrap the long computation.
#
#     with keep_awake("batch processing"):
#         ...
#
# Reference-counted and process-global, so a batch and an interactive step that
# overlap do not release each other's hold, and safe to call from any thread.
# Callers outside this module (the batch dialog, the setup wizard) import it
# lazily inside the method that uses it: this module pulls in napari, which the
# wizard's pure logic deliberately avoids at import time.
#
# Best-effort by design: if the platform mechanism is missing, processing
# proceeds and the machine simply behaves as before. It blocks IDLE sleep only.
# The display may still turn off, and neither a closed laptop lid nor a manual
# Sleep is overridden -- those are the user's explicit choice, set in the OS
# power settings.
#
# Per platform:
#   Windows  SetThreadExecutionState. The state belongs to the CALLING THREAD
#            and lapses when that thread exits, so a small dedicated daemon
#            thread owns it; acquiring from a Qt worker would otherwise drop
#            the hold the moment that worker finished, or release from a thread
#            that never set it.
#   macOS    `caffeinate -i -w <pid>`; -w ends it if this process dies.
#   Linux    `systemd-inhibit` around a `tail --pid` that ends with this
#            process, so a crash cannot leak the lock. Absent on non-systemd
#            systems, where this quietly does nothing.

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001

_awake_lock = threading.Lock()
_awake_count = 0
_awake_stop: Optional[threading.Event] = None      # Windows keeper thread
_awake_proc: Optional[subprocess.Popen] = None     # macOS / Linux helper


def _win_keeper(stop: threading.Event) -> None:
    """Owns the Windows execution state for exactly as long as `stop` is unset."""
    import ctypes
    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    kernel32.SetThreadExecutionState(_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED)
    stop.wait()
    kernel32.SetThreadExecutionState(_ES_CONTINUOUS)


def _awake_begin(reason: str) -> None:
    global _awake_stop, _awake_proc
    try:
        if sys.platform == "win32":
            _awake_stop = threading.Event()
            threading.Thread(target=_win_keeper, args=(_awake_stop,),
                             name="keep-awake", daemon=True).start()
        elif sys.platform == "darwin":
            _awake_proc = subprocess.Popen(
                ["caffeinate", "-i", "-w", str(os.getpid())],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            exe = shutil.which("systemd-inhibit")
            if exe:
                _awake_proc = subprocess.Popen(
                    [exe, "--what=sleep:idle", "--who=HIBACHI",
                     f"--why={reason}", "--mode=block",
                     "tail", f"--pid={os.getpid()}", "-f", "/dev/null"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as exc:  # never let a power hint break processing
        log.warning("Could not prevent sleep: %s", exc)


def _awake_end() -> None:
    global _awake_stop, _awake_proc
    try:
        if _awake_stop is not None:
            _awake_stop.set()
        if _awake_proc is not None:
            _awake_proc.terminate()
    except Exception:
        pass
    _awake_stop = None
    _awake_proc = None


def acquire_keep_awake(reason: str = "HIBACHI is processing") -> None:
    """Start (or add a holder to) the block on idle sleep. Pair with `release_keep_awake`."""
    global _awake_count
    with _awake_lock:
        _awake_count += 1
        if _awake_count == 1:
            _awake_begin(reason)


def release_keep_awake() -> None:
    """Drop one holder; sleep is allowed again when the last one goes."""
    global _awake_count
    with _awake_lock:
        if _awake_count == 0:
            return
        _awake_count -= 1
        if _awake_count == 0:
            _awake_end()


@contextmanager
def keep_awake(reason: str = "HIBACHI is processing"):
    """Block idle sleep for the duration of the `with` body."""
    acquire_keep_awake(reason)
    try:
        yield
    finally:
        release_keep_awake()


# Safety net for an exit that skips the `finally` above.
atexit.register(_awake_end)


class StepWorker(QThread):
    """
    Executes a processing step in a separate thread to keep the GUI responsive.
    """
    finished_signal = pyqtSignal(bool)
    error_signal = pyqtSignal(str)

    def __init__(
        self,
        strategy: ProcessingStrategy,
        step_index: int,
        image_stack: Optional[np.ndarray],
        params: Dict[str, Any]
    ):
        super().__init__()
        self.strategy = strategy
        self.step_index = step_index
        self.image_stack = image_stack
        self.params = params
        # This run's own cancellation token: stopping it cannot be undone by
        # the next step's launch, and cancelling another run does not touch it.
        self.cancel_token = _new_run_token()

    def run(self) -> None:
        # Held for the life of the step and released however it ends (success,
        # error, cancel). Done here rather than around `start()` so an orphaned
        # worker that keeps running after its window closes is still covered.
        _bind_run(self.cancel_token)
        try:
            with keep_awake("HIBACHI is processing"):
                self._run_step()
        finally:
            _unbind_run()

    def _run_step(self) -> None:
        lifecycle("worker.run.start", {"step": self.step_index})
        try:
            success = self.strategy.execute_step(
                step_index=self.step_index,
                viewer=None,  # Viewer is handled by main thread, not worker
                image_stack_or_none=self.image_stack,
                params=self.params
            )
            lifecycle("worker.run.finish", {"step": self.step_index, "success": bool(success)})
            self.finished_signal.emit(success)
        except ProcessingCancelled:
            # Not a failure: the user closed the window or moved on, and the step
            # stopped at a boundary it chose. Reported separately so it raises no
            # error dialog and writes no crash report. Any partial artifact is
            # removed by `_discard_step_artifact` in the manager, because a step
            # is judged complete by its artifact EXISTING -- a truncated file
            # would be treated as a finished step on the next run.
            lifecycle("worker.run.cancelled", {"step": self.step_index})
            log.info("Step %s cancelled by user request.", self.step_index)
            self.finished_signal.emit(False)
        except Exception as e:
            log.exception("Worker step %s failed", self.step_index)
            self.error_signal.emit(str(e))
            self.finished_signal.emit(False)


# =============================================================================
# 3. Main GUI Manager
# =============================================================================

#: Narrowest the parameter dock may be dragged, in pixels. A floor, not a
#: preference: everything above it belongs to the image.
_DOCK_MIN_WIDTH = 280

#: Widest the dock will OPEN at. It can still be dragged wider; this only
#: stops a step with a wide table from claiming half the window on arrival.
_DOCK_PREFERRED_MAX_WIDTH = 460


class DynamicGUIManager(QObject):
    """
    Manages the Napari GUI state, step navigation, and widget generation.

    It acts as the Controller between the View (Napari/Qt) and the Model
    (ProcessingStrategy). It dynamically builds parameter widgets based on
    the YAML configuration of the current strategy.
    """
    process_started = pyqtSignal()
    process_finished = pyqtSignal()
    # Emitted when a parameter widget value changes, so the navigation buttons
    # (Back / Forward / Process) can re-evaluate the "valid frontier".
    params_edited = pyqtSignal()

    def __init__(
        self,
        viewer: napari.Viewer,
        config: Dict[str, Any],
        image_stack: np.ndarray,
        file_loc: str,
        processing_mode: str,
        roi_name: Optional[str] = None,
        project_manager: Any = None,
    ):
        super().__init__()
        self.viewer = viewer
        # Migrated once, here, before anything reads it. The widgets are built
        # from `self.config` by step key, and a saved project still carries
        # `execute_<step>_fluorescence_2d`; `get_config_key` looks for the
        # unified-suffixed then the bare spelling and finds neither, so the
        # step rendered with NO parameter fields and could not be edited or
        # re-processed. `initial_config` is migrated too, or the dirty check
        # would compare two different schemas and read as permanently dirty.
        config = self._migrate_config(config)
        self.initial_config = config.copy()
        self.config = config.copy()
        self.image_stack = image_stack
        self.file_loc = file_loc
        self.processing_mode = processing_mode
        self.project_manager = project_manager

        # UI State
        self.current_widgets: Dict[QDockWidget, QScrollArea] = {}
        self.current_step = {"value": 0}
        self.parameter_values: Dict[str, Any] = {}
        # Baseline for the currently-shown step: the parameter values the widgets
        # were built from (i.e. the last-committed / last-run values). Compared
        # against live values to tell whether the current step has unsaved edits.
        self._active_config_key: Optional[str] = None
        self._active_baseline: Dict[str, Any] = {}
        self.worker: Optional[StepWorker] = None
        # Snapshot of child PIDs taken right before each step starts, so leaving
        # the image can kill exactly the worker processes this run spawned.
        self._worker_child_baseline: set = set()

        # ROI / sub-region state
        # These are set when the user confirms a polygon crop.
        # _full_* refs allow returning to the full-image session at any time.
        self.roi_active: bool = False
        # Which named ROI session is loaded. None means the full image. Auto-named
        # ("ROI 1", "ROI 2", ...) so several regions can coexist per channel.
        self.active_roi_name: Optional[str] = None
        self._full_contrast_limits: Optional[list] = None
        self._full_image_stack: Optional[np.ndarray] = None
        self._full_processed_dir: Optional[str] = None
        self._full_config: Optional[Dict[str, Any]] = None
        
        # Console Redirection
        self.original_stdout = sys.stdout
        self.original_stderr = sys.stderr
        self.output_stream: Optional[OutputStream] = None
        # The log is drained on a timer rather than written to on every print;
        # see OutputStream. 10 Hz is fast enough to read and slow enough that
        # the GUI thread spends almost none of its time on it.
        self._log_timer = QTimer(self)
        self._log_timer.setInterval(100)
        self._log_timer.timeout.connect(self._drain_log)
        
        # Initialize Persistent Log Widget
        self.log_widget: Optional[QTextEdit] = None
        self._init_persistent_log()
        self._init_label_filter()
        self._init_scale_bar()

        # Project Paths
        self.inputdir = os.path.dirname(self.file_loc)
        basename = os.path.basename(self.file_loc)
        self.basename = os.path.splitext(basename)[0]
        # Prefers `<basename>_processed_fluorescence`, but uses an existing
        # legacy directory when one is there: a project processed before the
        # modes merged has its results under `..._fluorescence_2d`, and building
        # only the new name would orphan them.
        self.processed_dir = find_processed_dir(
            self.inputdir, self.basename,
            log=lambda m: print(m))

        # Spacing
        self.spacing: Union[Tuple[float, float, float], Tuple[float, float]] = (1.0, 1.0, 1.0)
        self.z_scale_factor: float = 1.0
        self._calculate_spacing()

        # Initialize Strategy
        try:
            strategy_class = strategy_for(self.processing_mode)

            if not strategy_class:
                # Callers should validate with is_supported_mode() *before*
                # constructing a viewer -- reaching here means a viewer already
                # exists and its caller must close it (see app_launch).
                raise UnsupportedModeError(self.processing_mode, self.inputdir)

            self.strategy = strategy_class(
                self.config,
                self.processed_dir,
                self.image_stack.shape,
                self.spacing,
                self.z_scale_factor
            )

            self.processing_steps = self.strategy.get_step_names()
            self.num_steps = self.strategy.num_steps
            
            # Prettify step names for display
            self.step_display_names = {
                name: name.replace('execute_', '').replace('_', ' ').title()
                for name in self.processing_steps
            }
            print(f"Initialized strategy '{self.processing_mode}' with "
                  f"{self.num_steps} steps.")

        except Exception as e:
            print(f"FATAL ERROR: {e}")
            traceback.print_exc()
            raise

        self._initialize_layers()
        # Check for a previously confirmed ROI session first.  If found and
        # the user accepts, _try_load_existing_roi_session() handles the
        # checkpoint restore itself; otherwise we fall through to the normal path.
        if not self._try_load_existing_roi_session(roi_name=roi_name):
            self.restore_from_checkpoint()

    def _init_persistent_log(self) -> None:
        """Creates a permanent log widget that isn't destroyed between steps."""
        self.log_widget = QTextEdit()
        self.log_widget.setReadOnly(True)
        # Bounded scrollback. Without this the document grows without limit and
        # every insert gets slower, so a long step degrades as it runs.
        self.log_widget.document().setMaximumBlockCount(5000)
        self.log_widget.setMinimumHeight(150)
        self.log_widget.setMaximumHeight(200)
        self.log_widget.setStyleSheet("font-family: 'Courier New', Courier, monospace; font-size: 11px;")

        # The log shares the right-hand column with the parameter dock, so it
        # must not set a width floor of its own either.
        self.log_widget.setMinimumWidth(_DOCK_MIN_WIDTH)
        self.viewer.window.add_dock_widget(
            self.log_widget, area="right", name="Process Log"
        )

    def _init_scale_bar(self) -> None:
        """Adds 'Scale Bar...' to the Layers menu: a fixed-length white scale bar
        for figures, drawn on the screen so it survives rotation and panning."""
        try:
            from .scale_bar import install_scale_bar_menu
            install_scale_bar_menu(self.viewer, self._um_per_world_unit)
        except Exception as e:  # a missing view helper must never stop the app
            print(f"Scale bar unavailable: {e}")

    def _um_per_world_unit(self) -> float:
        """Micrometres per napari world unit for the layers `_layer_scale`
        produces: in 3D one world unit is one XY pixel (z is scaled by the voxel
        ratio), in 2D layers are scaled in micrometres."""
        return float(self.spacing[2]) if self.image_stack.ndim == 3 else 1.0

    def _init_label_filter(self) -> None:
        """Adds 'Label Filter...' to the Layers menu: a small floating window that
        shows only, or hides, chosen labels of a Labels layer (view only; the
        segmentation is not changed)."""
        try:
            from .label_filter import install_label_filter_menu
            install_label_filter_menu(self.viewer)
        except Exception as e:  # a missing view helper must never stop the app
            print(f"Label filter unavailable: {e}")

    # =========================================================================
    # ROI / SUB-REGION SELECTION
    # =========================================================================

    # --- Shared helpers ---

    def _get_strategy_class(self):
        """Returns the strategy class for the current processing mode."""
        return strategy_for(self.processing_mode)

    def _rebuild_strategy(self) -> None:
        """
        Tears down the current strategy and rebuilds it from the current
        self.config / self.processed_dir / self.image_stack.  Used by both
        the ROI switch-in and switch-out code paths.
        """
        if hasattr(self, 'strategy') and self.strategy is not None:
            try:
                self.strategy.intermediate_state.clear()
            except Exception:
                pass
            self.strategy = None

        self._calculate_spacing()

        strategy_class = self._get_strategy_class()
        if not strategy_class:
            raise ValueError(f"Unsupported mode: {self.processing_mode}")

        self.strategy = strategy_class(
            self.config,
            self.processed_dir,
            self.image_stack.shape,
            self.spacing,
            self.z_scale_factor,
        )
        self.processing_steps = self.strategy.get_step_names()
        self.num_steps = self.strategy.num_steps
        self.step_display_names = {
            name: name.replace('execute_', '').replace('_', ' ').title()
            for name in self.processing_steps
        }

    @staticmethod
    def _build_crop_memmap(
        src: np.ndarray,
        y0: int, x0: int, y1: int, x1: int,
        z_polygons: Dict[int, np.ndarray],
        out_path: str,
        z0_crop: int = 0,
        z1_crop: Optional[int] = None,
    ) -> np.memmap:
        """Thin wrapper over roi_sharing.build_crop_memmap.

        The implementation moved out of this class so batch processing -- which
        runs in a child process with no GUI object -- can build an ROI crop. This
        wrapper stays so existing call sites and any saved user scripts keep
        working, and so there is exactly one implementation.
        """
        from .roi_sharing import build_crop_memmap
        return build_crop_memmap(src, y0, x0, y1, x1, z_polygons, out_path,
                                 z0_crop=z0_crop, z1_crop=z1_crop)

    def _build_roi_config(
        self,
        y0: int, x0: int, y1: int, x1: int,
        base_config: Dict[str, Any],
        z0: int = 0,
        z1: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Thin wrapper over roi_sharing.build_roi_config.

        The implementation moved out of this class for the same reason as the crop
        builder. It previously read the full image shape and the mode off `self`;
        those are now passed explicitly so a batch worker can derive an ROI config
        with no GUI object in existence.
        """
        from .roi_sharing import build_roi_config
        return build_roi_config(
            y0, x0, y1, x1, base_config,
            full_shape=self._full_image_stack.shape,
            mode=self.processing_mode,
            z0=z0, z1=z1,
        )

    # --- Startup: detect an existing ROI session ---

    def _try_load_existing_roi_session(self, roi_name: Optional[str] = None) -> bool:
        """
        Loads a saved ROI (sub-region) session for this image.

        `roi_name` selects one explicitly -- which is how the project view opens a
        particular ROI row, and how a batch worker targets one. Without it this
        does nothing and the caller falls through to the full image: opening a
        channel means opening the channel.

        Regions are looked up with ``available_roi_sessions``, so the ones drawn
        in this sample's OTHER channels are offered here too. A region is a
        polygon in shared full-image coordinates, so one drawn anywhere in the
        sample is meaningful everywhere in it; listing only this channel's own
        records was what made a region drawn next door unreachable. Picking one
        of those adopts it into this channel first -- see `_resolve_region`.

        Handles both the v1 JSON format (single polygon) and the current v2 format
        (dict of Z->polygon entries).

        Returns True if a session was loaded (caller must NOT call
        restore_from_checkpoint again), False otherwise.
        """
        from .roi_sharing import available_roi_sessions

        sample_dir = os.path.dirname(self.processed_dir)
        sessions = available_roi_sessions(sample_dir)

        if roi_name is not None:
            match = next((se for se in sessions if se["name"] == roi_name), None)
            if match is None:
                print(f"[ROI] no region named {roi_name!r} for this sample")
                return False
            roi_dir = self._resolve_region(sample_dir, match, quiet=True)
            if roi_dir is None:
                return False
        else:
            # No `roi_name` means the caller asked for the CHANNEL, so that is
            # what opens. Opening a channel used to interrupt with "a saved
            # region was found -- load it?", or a picker when there were
            # several, which asked about regions at the one moment the answer
            # was already known: a region is opened by picking its row in the
            # project view, which passes `roi_name` and never reaches here.
            #
            # Regions are not hidden by this. They are outlined on the full
            # image by `_show_saved_region_layers`, and 'Open region' steps
            # into one without reopening the viewer.
            return False

        roi_json = os.path.join(roi_dir, "roi_polygon.json")
        if not os.path.exists(roi_json):
            return False

        try:
            with open(roi_json, 'r') as fh:
                roi_data = json.load(fh)

            bbox = roi_data['bbox']
            y0, x0, y1, x1 = bbox['y0'], bbox['x0'], bbox['y1'], bbox['x1']
            z0_crop = bbox.get('z0', 0)
            z1_crop = bbox.get('z1', None)

            # v1: single 'polygon_yx' key → convert to z_polygons dict
            # v2: 'z_polygons' list of {z, polygon_yx} dicts
            if 'z_polygons' in roi_data:
                z_polygons = {
                    int(entry['z']): np.array(entry['polygon_yx'])
                    for entry in roi_data['z_polygons']
                }
            else:
                z_polygons = {0: np.array(roi_data['polygon_yx'])}

            # Save full-image references, including the display range.
            self._remember_full_image_state()

            # Derive crop shape from saved bbox
            src = self._full_image_stack
            is_3d = src.ndim == 3
            crop_h, crop_w = y1 - y0, x1 - x0
            effective_z1 = z1_crop if z1_crop is not None else (src.shape[0] if is_3d else None)
            if is_3d:
                crop_shape = (effective_z1 - z0_crop, crop_h, crop_w)
            else:
                crop_shape = (crop_h, crop_w)

            crop_path = os.path.join(roi_dir, "roi_image_crop.dat")
            if os.path.exists(crop_path):
                crop_mm = np.memmap(crop_path, dtype=src.dtype, mode='r+',
                                    shape=crop_shape)
            else:
                QApplication.setOverrideCursor(Qt.WaitCursor)
                try:
                    crop_mm = self._build_crop_memmap(
                        src, y0, x0, y1, x1, z_polygons, crop_path,
                        z0_crop=z0_crop, z1_crop=z1_crop
                    )
                finally:
                    QApplication.restoreOverrideCursor()

            # Load persisted ROI config, or rebuild it fresh
            # A legacy ROI keeps its own filename; anything new is written
            # under the unified one.
            roi_cfg_path = find_config_path(roi_dir) or os.path.join(
                roi_dir, config_basename()
            )
            if os.path.exists(roi_cfg_path):
                with open(roi_cfg_path, 'r') as fh:
                    roi_config = yaml.safe_load(fh) or {}
            else:
                roi_config = self._build_roi_config(
                    y0, x0, y1, x1, self._full_config,
                    z0=z0_crop, z1=z1_crop
                )

            self._switch_to_roi_mode(crop_mm, roi_dir, roi_config,
                                     call_restore=True, roi_name=roi_name)
            return True

        except Exception as exc:
            print(f"[ROI] Failed to load existing session: {exc}")
            traceback.print_exc()
            return False

    SAVED_REGION_SUFFIX = " (region)"

    def _show_saved_region_layers(self) -> int:
        """Outline every saved region on the full image.

        Opening a channel on the full image used to give no sign that regions
        existed, so they were invisible unless you happened to answer a prompt.
        Each region gets its own read-only layer, named after it, so you can see
        where they are and step into one with 'Open region'.
        """
        if self.roi_active:
            return 0
        from .roi_sharing import list_roi_sessions, load_roi_record, record_polygons

        for layer in [l for l in list(self.viewer.layers)
                      if str(l.name).endswith(self.SAVED_REGION_SUFFIX)]:
            self.viewer.layers.remove(layer.name)

        sample_dir = os.path.dirname(self.processed_dir)
        sessions = [se for se in list_roi_sessions(sample_dir)
                    if se["has_polygon"]]
        if not sessions:
            return 0

        colours = ("cyan", "magenta", "yellow", "lime", "orange", "white")
        is_3d = self.image_stack.ndim == 3
        scale = self._layer_scale()

        for index, session in enumerate(sessions):
            record = load_roi_record(session["roi_dir"])
            if not record:
                continue
            try:
                z_polys = record_polygons(record)
            except Exception:
                continue
            verts = []
            for z, poly in sorted(z_polys.items()):
                arr = np.asarray(poly, dtype=float)
                if is_3d:
                    verts.append(np.hstack(
                        [np.full((arr.shape[0], 1), float(z)), arr]))
                else:
                    verts.append(arr)
            if not verts:
                continue
            try:
                layer = self.viewer.add_shapes(
                    verts, name=f"{session['name']}{self.SAVED_REGION_SUFFIX}",
                    shape_type="polygon", edge_color=colours[index % len(colours)],
                    face_color=[0, 0, 0, 0.0], edge_width=2, scale=scale,
                    # Shapes default to 'translucent', which is depth_test=True:
                    # the polygon still writes to the depth buffer even where it
                    # is fully transparent, so in a 3D view everything BEHIND the
                    # outline is culled. One polygon per z makes a box, and the
                    # segmentation inside it disappeared until the outline was
                    # hidden. 'translucent_no_depth' is the same blending with
                    # depth_test=False, so the outline draws over the labels
                    # without hiding them.
                    blending="translucent_no_depth",
                )
                # Read-only: this shows what is committed to disk, and editing it
                # would imply the change is saved, which it is not.
                layer.mode = "pan_zoom"
                layer.editable = False
            except Exception as exc:
                print(f"  [ROI] could not outline {session['name']}: {exc}")

        print(f"  [ROI] outlined {len(sessions)} saved region(s) on the full image")
        return len(sessions)

    def open_roi_session(self) -> None:
        """Switch from the full image into one of the sample's saved regions.

        Avoids closing and reopening the viewer just to reach a region, which is
        what you had to do before if you dismissed the prompt on open.

        Lists regions via ``available_roi_sessions``, so a region drawn in any
        channel of this sample is offered here, labelled with where it came
        from, and adopted into this channel when picked. That is the point: a
        region is a polygon in shared full-image coordinates, so restricting the
        list to records already written in this channel made a region drawn next
        door unreachable even though it was perfectly valid here.
        """
        from .roi_sharing import available_roi_sessions

        sample_dir = os.path.dirname(
            self._full_processed_dir if self.roi_active else self.processed_dir)
        sessions = available_roi_sessions(sample_dir)
        if not sessions:
            QMessageBox.information(
                None, "No regions",
                "No channel of this sample has a saved region. Draw one and "
                "click Apply.")
            return

        choice = self._pick_roi_session(sessions)
        if choice is None:
            return                                  # cancelled
        if choice is self.FULL_IMAGE:
            if self.roi_active:
                QApplication.setOverrideCursor(Qt.WaitCursor)
                try:
                    self._switch_to_full_image_mode()
                finally:
                    QApplication.restoreOverrideCursor()
            return
        roi_name, _roi_dir = choice
        if self.roi_active and roi_name == self.active_roi_name:
            return                                  # already there

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if self.roi_active:
                # Back to the full image first, so the saved full-image state is
                # restored before a different crop replaces it. call_restore=False
                # because we are only passing through: the full image's restore
                # prompt would be about an image the user is not opening.
                self._switch_to_full_image_mode(call_restore=False)
            if not self._try_load_existing_roi_session(roi_name=roi_name):
                QMessageBox.warning(
                    None, "Could not open region",
                    f"'{roi_name}' could not be loaded. It may be missing its "
                    "polygon file.")
        except Exception as exc:
            print(f"[ROI] open_roi_session failed: {exc}")
            traceback.print_exc()
            QMessageBox.critical(None, "ROI Error", str(exc))
        finally:
            QApplication.restoreOverrideCursor()

    def delete_roi_session(self) -> None:
        """Delete a saved region from disk, with its results.

        Distinct from Clear, which only leaves ROI mode and deliberately keeps the
        region. There was previously no way to remove a region at all from here:
        Clear looked like a delete but wasn't.
        """
        from .roi_sharing import list_roi_sessions, roi_session_dir

        sample_dir = os.path.dirname(
            self._full_processed_dir if self.roi_active else self.processed_dir)
        sessions = [se for se in list_roi_sessions(sample_dir)]
        if not sessions:
            QMessageBox.information(None, "No regions",
                                    "This image has no saved regions to delete.")
            return

        choice = self._pick_roi_session(sessions, prompt="Delete which region?",
                                       include_full=False)
        # include_full=False means the sentinel cannot come back, but unpacking it
        # as a pair would raise, so it is handled rather than assumed away.
        if choice is None or choice is self.FULL_IMAGE:
            return
        roi_name, roi_dir = choice

        try:
            n_files = len([f for f in os.listdir(roi_dir)
                           if f != "roi_polygon.json"])
        except OSError:
            n_files = 0
        reply = QMessageBox.question(
            None, "Delete region",
            f"Delete '{roi_name}' and its {n_files} result file(s)?\n\n"
            "The region outline and anything computed on it are removed from "
            "disk. Full-image results are not affected.\n\nThis cannot be undone.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        was_active = self.roi_active and self.active_roi_name == roi_name
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if was_active:
                # Leave the session before deleting it: the crop memmap is open
                # and the processed_dir points inside the folder being removed.
                self._switch_to_full_image_mode()
            shutil.rmtree(roi_dir)
            print(f"  [ROI] deleted session '{roi_name}'")
            self._show_saved_region_layers()
        except Exception as exc:
            print(f"[ROI] delete_roi_session failed: {exc}")
            traceback.print_exc()
            QMessageBox.critical(None, "ROI Error",
                                 f"Could not delete '{roi_name}':\n{exc}")
        finally:
            QApplication.restoreOverrideCursor()

    # Sentinel for "the user chose the full image", as opposed to None for
    # "the user cancelled".
    FULL_IMAGE = object()

    def _resolve_region(self, sample_dir, entry, quiet: bool = False):
        """Make an offered region openable HERE. Returns its directory, or None.

        A region already in this channel needs nothing. One offered from a
        sibling has to have its record written here first, because everything
        downstream -- the crop builder, the config deriver, the checkpoint
        restore -- works from this channel's own ROI directory.

        The single place adoption happens, so every route into a region (the
        prompt on open, the Open region button, an explicit `roi_name` from the
        project view or a batch worker) adopts identically rather than three
        near-copies drifting apart.
        """
        from .roi_sharing import adopt_roi_session

        if entry.get("local"):
            return entry["roi_dir"]

        error = adopt_roi_session(sample_dir, entry)
        if error:
            if not quiet:
                QMessageBox.warning(
                    None, "Could not open that region",
                    f"'{entry['name']}' was drawn in "
                    f"{entry['source_channel']} but cannot be opened here: "
                    f"{error}")
            print(f"[ROI] could not adopt {entry['name']!r}: {error}")
            return None
        print(f"  [ROI] adopted '{entry['name']}' from "
              f"{entry['source_channel']}")
        return entry["roi_dir"]

    def _pick_roi_session(self, sessions, prompt: str = "",
                          include_full: bool = True):
        """Ask which region to act on. Returns (name, dir), or None.

        "Full image" is a first-class choice rather than a Cancel, because working
        on the whole image is a normal thing to want and should not require
        dismissing a dialog. It is omitted for destructive actions, where "full
        image" would be a meaningless answer.

        Entries offered from another channel are labelled with where they came
        from and adopted on selection, so the list can mix this channel's
        regions with the sample's without the choice being ambiguous. Entries
        that predate ``available_roi_sessions`` (plain ``list_roi_sessions``
        dicts, which have no ``local`` key) are treated as local, so callers
        that still pass those keep working unchanged.
        """
        from PyQt5.QtWidgets import QInputDialog  # type: ignore

        full_label = "Full image (no ROI)"
        labels, by_label = [], {}
        if include_full:
            labels.append(full_label)
        for se in sessions:
            label = se["name"]
            if not se.get("local", True):
                label = f"{se['name']}  (from {se['source_channel']})"
            labels.append(label)
            by_label[label] = se
        if not by_label:
            return None
        label, ok = QInputDialog.getItem(
            None, "Choose a region",
            prompt or (f"This sample has {len(by_label)} saved region(s).\n"
                       "Which would you like to open?"),
            labels, 0, False,
        )
        if not ok:
            return None                      # cancelled: do nothing
        if label == full_label:
            # Distinct from cancelling. Collapsing the two meant picking
            # "Full image" from inside a region did nothing at all, because the
            # caller could not tell the two apart.
            return self.FULL_IMAGE
        entry = by_label.get(label)
        if entry is None:
            return None
        # Adoption happens here rather than in each caller, so picking a
        # sibling's region from any list has the same effect.
        sample_dir = os.path.dirname(
            self._full_processed_dir or self.processed_dir)
        roi_dir = self._resolve_region(sample_dir, entry)
        if roi_dir is None:
            return None
        return entry["name"], roi_dir

    # --- Three user-facing buttons ---

    # --- Live reading of the drawing layer ---------------------------------- #
    # The drawing layer is the single source of truth for GEOMETRY; the only
    # thing this class has to remember separately is which Z slice each polygon
    # was drawn on, because that is not recoverable once the viewer moves.
    #
    # Everything below relies on four properties of napari's Shapes layer,
    # verified against napari 0.4.19:
    #   * a geometry edit (moving, inserting or removing a vertex) fires
    #     events.data with the shape COUNT unchanged,
    #   * a newly completed shape is appended at the END of layer.data,
    #   * deleting a shape leaves every survivor's vertex array byte-identical,
    #   * on a 3D layer the Z column of each vertex array survives edits.

    ROI_LAYER_NAME = "ROI Selection"

    def _roi_reset_drawing_state(self) -> None:
        """Forget the in-progress drawing.

        Removing the layer alone is not enough: the Z tags would survive and a
        later Draw could mis-tag its first polygons against them.
        """
        self._roi_z_tags = []
        self._roi_geometry = []
        self._roi_drawn = []

    def _roi_layer(self):
        """The drawing layer, or None if it isn't present."""
        name = self.ROI_LAYER_NAME
        return self.viewer.layers[name] if name in self.viewer.layers else None

    def _roi_current_z(self, arr: Optional[np.ndarray], is_3d: bool) -> int:
        """Z slice to tag a newly seen shape with.

        Prefers the Z slider, which is what the user was looking at, and falls
        back to the shape's own Z column. In ndisplay=3 neither is trustworthy
        (napari stamps every vertex with the camera focal plane), which is why
        draw_roi forces 2D slice view in the first place.
        """
        if not is_3d:
            return 0
        try:
            if int(self.viewer.dims.ndisplay) == 2:
                return int(self.viewer.dims.current_step[0])
        except Exception:
            pass
        if arr is not None and arr.ndim == 2 and arr.shape[1] == 3:
            return int(round(float(np.median(arr[:, 0]))))
        return 0

    def _sync_roi_tags(self, is_3d: bool) -> None:
        """Re-align the Z tags with the layer after any change to it.

        Called on every data event, which is what makes editing work: the old
        handler returned early unless the shape count had grown, so a vertex
        inserted into an already-closed polygon was never picked up and Apply
        cropped to the shape as it stood when the polygon closed.

        Three cases, distinguished by how the count moved:
          * unchanged -> a geometry edit. Tags stay index-aligned; only the
            snapshot needs refreshing.
          * grown     -> new shapes, appended at the end. Tag those.
          * shrunk    -> a deletion. The survivors' arrays are unchanged, so
            match on them to carry the right tags across, rather than guessing
            which index disappeared.
        """
        layer = self._roi_layer()
        if layer is None:
            return
        data = [np.asarray(a, dtype=float) for a in layer.data]
        tags: List[int] = list(getattr(self, "_roi_z_tags", []))
        previous: List[np.ndarray] = list(getattr(self, "_roi_geometry", []))

        if len(data) > len(tags):
            for arr in data[len(tags):]:
                tags.append(self._roi_current_z(arr, is_3d))
        elif len(data) < len(tags):
            carried: List[int] = []
            claimed = set()
            for arr in data:
                match = None
                for i, old in enumerate(previous):
                    if i in claimed or old.shape != arr.shape:
                        continue
                    if np.array_equal(old, arr):
                        match = i
                        break
                if match is not None and match < len(tags):
                    claimed.add(match)
                    carried.append(tags[match])
                else:
                    # Edited and deleted in one event, or no snapshot to compare
                    # against. Fall back rather than dropping the shape.
                    carried.append(self._roi_current_z(arr, is_3d))
            tags = carried

        self._roi_z_tags = tags[:len(data)]
        self._roi_geometry = [a.copy() for a in data]
        # Kept in sync for anything still reading the old attribute.
        self._roi_drawn = self._read_roi_polygons(is_3d)

    def _read_roi_polygons(self, is_3d: bool) -> List[Tuple[int, np.ndarray]]:
        """Live (z, YX-vertices) for every usable shape in the drawing layer.

        Geometry always comes from the layer, never from a snapshot taken
        earlier, so an edit made after a polygon closed cannot be missed.

        Shapes with fewer than three vertices are skipped: napari can hold a
        half-finished outline, and it describes no region.
        """
        layer = self._roi_layer()
        if layer is None:
            return []
        tags: List[int] = list(getattr(self, "_roi_z_tags", []))

        out: List[Tuple[int, np.ndarray]] = []
        for index, raw in enumerate(layer.data):
            arr = np.asarray(raw, dtype=float)
            if arr.ndim != 2 or arr.shape[0] < 3:
                continue
            # ndisplay=2 still yields (N,3) vertices on a 3D layer.
            yx = arr[:, 1:] if arr.shape[1] > 2 else arr
            z = (tags[index] if index < len(tags)
                 else self._roi_current_z(arr, is_3d))
            out.append((int(z), yx))
        return out

    # napari's Shapes layer controls already provide vertex editing: move
    # (direct), insert, remove, and whole-shape select. HIBACHI does not
    # reimplement any of it -- draw_roi makes the layer active so those controls
    # are on screen, and names them via napari_shortcuts, which reads the live
    # keybindings instead of hard-coding them.

    def draw_roi(self) -> None:
        """
        Adds a Shapes layer in polygon-draw mode and shows instructions.

        Forces Napari into 2D slice view so that:
        - The user can scroll to any Z slice and draw a polygon there.
        - Each completed polygon is tagged with the exact Z slice index
          (read from viewer.dims.current_step[0]) via the shapes data event.

        This is necessary because in 3D perspective mode (ndisplay=3) Napari
        stamps all polygon vertices with the camera's focal Z, making it
        impossible to reliably distinguish polygons drawn on different slices.

        2D:  draw one polygon, confirm.
        3D:  scroll to a slice → draw polygon → scroll to next slice → draw
             polygon → repeat → confirm.  Each polygon is automatically
             assigned the Z slice it was drawn on.  A single polygon is
             extruded through the full Z range.

        The layer is made the active selection so napari's own Shapes controls
        -- which is where vertex editing lives -- are on screen straight away.

        Clicking this with polygons already drawn offers to keep them, because
        the layer used to be removed and recreated unconditionally -- so a
        second click silently discarded the work in progress.
        """
        layer_name = self.ROI_LAYER_NAME
        is_3d = self.image_stack.ndim == 3

        existing = self._roi_layer()
        if existing is not None and len(existing.data):
            reply = QMessageBox.question(
                None, "Keep the Current Drawing?",
                f"There {'is' if len(existing.data) == 1 else 'are'} already "
                f"{len(existing.data)} polygon(s) drawn.\n\n"
                "Yes  -  keep them and carry on drawing\n"
                "No   -  discard them and start over",
                QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
                QMessageBox.Yes,
            )
            if reply == QMessageBox.Cancel:
                return
            if reply == QMessageBox.Yes:
                # Re-arm drawing without touching the layer or the Z tags.
                if is_3d:
                    self.viewer.dims.ndisplay = 2
                self.viewer.layers.selection.active = existing
                existing.mode = 'add_polygon'
                return

        if layer_name in self.viewer.layers:
            self.viewer.layers.remove(layer_name)

        # Force 2D slice mode — the only reliable way to get per-slice Z tags.
        if is_3d:
            self.viewer.dims.ndisplay = 2

        # MUST share the image layer's scale. Without it the layer sits in world
        # space, so for a 2D image (scaled by microns/pixel) napari returns
        # vertices in microns; confirm_roi treats them as pixel indices, and the
        # crop lands offset toward the origin and shrunk by 1/spacing. 3D was
        # unaffected because its y/x scale is 1, which is why this only showed up
        # on 2D data -- and only once real pixel dimensions were imported, since
        # an uncalibrated image has spacing exactly 1.0.
        self.viewer.add_shapes(
            name=layer_name,
            ndim=3 if is_3d else 2,
            shape_type='polygon',
            edge_color='yellow',
            face_color=[1, 1, 0, 0.08],
            edge_width=3,
            scale=self._layer_scale(),
        )
        layer = self.viewer.layers[layer_name]
        # Active, so napari shows this layer's controls (including the vertex
        # insert / remove / direct-select buttons) instead of another layer's.
        self.viewer.layers.selection.active = layer
        layer.mode = 'add_polygon'

        # Reset the Z tags and the geometry snapshot, then connect the data
        # event. Geometry itself is NOT cached for later use -- confirm_roi
        # re-reads the layer -- so the only state here is the per-shape Z tag
        # and the snapshot used to carry tags across a deletion.
        self._roi_z_tags: List[int] = []
        self._roi_geometry: List[np.ndarray] = []
        self._roi_drawn: List[Tuple[int, np.ndarray]] = []

        def _on_shapes_data_changed(event=None):
            """Called whenever the shapes layer data changes.

            Fires on additions, geometry edits AND deletions; all three are
            handled by _sync_roi_tags.
            """
            before = len(getattr(self, "_roi_z_tags", []))
            self._sync_roi_tags(is_3d)
            after = len(self._roi_z_tags)
            usable = len(self._roi_drawn)
            if after > before:
                print(f"  [ROI] Polygon recorded at Z="
                      f"{self._roi_z_tags[-1]} ({usable} usable)")
            elif after < before:
                print(f"  [ROI] Polygon deleted ({usable} usable)")
            else:
                print(f"  [ROI] Polygon edited ({usable} usable)")

        layer.events.data.connect(_on_shapes_data_changed)

        editing = (
            shape_edit_block(
                "Closed a polygon before you meant to? A double-click closes "
                "it.")
            + "\n\n\u2713 Apply always uses the polygon as it currently looks."
        )

        if is_3d:
            msg = (
                "Draw one or more regions. Each polygon is tagged to the Z\n"
                "slice it was drawn on.\n\n"
                "  1. Scroll to a Z slice\n"
                "  2. Click to add vertices, press Escape to close the polygon\n"
                "  3. Repeat for as many regions as you like\n\n"
                "Several polygons on the SAME slice become separate regions.\n"
                "Polygons on DIFFERENT slices are ambiguous, so you will be\n"
                "asked whether they are one region spanning those slices or\n"
                "separate regions. A single polygon extrudes through all Z.\n\n"
                + editing + "\n\n"
                "When finished, click  \u2713 Apply."
            )
        else:
            msg = (
                "Draw one or more regions on the image.\n\n"
                "  \u2022 Click to add vertices\n"
                "  \u2022 Press Escape to close the polygon\n"
                "  \u2022 Repeat for as many regions as you like\n\n"
                "Every polygon becomes its own region, each with its own\n"
                "config and results.\n\n"
                + editing + "\n\n"
                "When finished, click  \u2713 Apply."
            )

        QMessageBox.information(None, "Draw ROI", msg)

    def _roi_spec(self, z_polygons, is_3d: bool, img_h: int, img_w: int):
        """Validate one region's polygons and return its geometry, or None.

        Everything is validated for every region BEFORE any of them is written,
        so a bad third polygon cannot leave two half-created sessions on disk.
        """
        all_yx = np.vstack(list(z_polygons.values()))
        y0 = max(0, int(np.floor(all_yx[:, 0].min())))
        x0 = max(0, int(np.floor(all_yx[:, 1].min())))
        y1 = min(img_h, int(np.ceil(all_yx[:, 0].max())) + 1)
        x1 = min(img_w, int(np.ceil(all_yx[:, 1].max())) + 1)
        crop_h, crop_w = y1 - y0, x1 - x0

        if crop_h < 10 or crop_w < 10:
            QMessageBox.warning(
                None, "ROI Too Small",
                f"One region is too small ({crop_h} \u00d7 {crop_w} px; the "
                "minimum is 10 px per side). Nothing was created.")
            return None

        # A collinear outline encloses nothing, and would write a crop that is
        # entirely zeros. Checked here because _write_roi_session serialises the
        # record itself rather than going through roi_record_from_polygons,
        # which is where the same guard lives for the propagation path.
        from .roi_sharing import polygon_is_degenerate
        for z, poly in z_polygons.items():
            if polygon_is_degenerate(poly):
                QMessageBox.warning(
                    None, "ROI Has No Area",
                    "One outline's vertices are all in a straight line, so it "
                    "encloses no area. Nothing was created.\n\n"
                    + shape_edit_block(
                        "Drag its vertices into a closed shape, then Apply "
                        "again."))
                return None

        # Coordinate-space sanity check. Vertices are expected in image PIXEL
        # indices; an extent far outside the image means the Shapes layer and the
        # image layer are in different spaces, and cropping on those numbers would
        # silently sample the wrong part of the image.
        if (float(all_yx[:, 0].max()) > img_h * 1.5
                or float(all_yx[:, 1].max()) > img_w * 1.5):
            QMessageBox.critical(
                None, "ROI Coordinate Error",
                "A drawn region lies outside the image "
                f"({all_yx[:, 0].max():.0f}, {all_yx[:, 1].max():.0f} vs image "
                f"{img_h} x {img_w}).\n\nThis indicates the ROI layer is not in "
                "the image's coordinate space. Nothing was created. Please "
                "report this.")
            return None

        # A region's crop is a full second copy of the pixels on disk. That is a
        # fine trade for a small sub-region and a bad one for a polygon that
        # traces the whole frame -- which is what selecting an entire coverslip
        # is. Say so before writing tens of GB, and offer the full image, which
        # analyses the same pixels with no crop at all.
        bbox_px = int(crop_h) * int(crop_w)
        frame_px = int(img_h) * int(img_w)
        if is_3d:
            bbox_px *= int(self.image_stack.shape[0])
            frame_px *= int(self.image_stack.shape[0])
        coverage = (bbox_px / frame_px) if frame_px else 0.0
        if coverage >= 0.9:
            gb = bbox_px * int(self.image_stack.dtype.itemsize) / (1024 ** 3)
            reply = QMessageBox.question(
                None, "Region Covers the Whole Image",
                f"This region's bounding box covers {coverage * 100:.0f}% of the "
                f"image, so its crop will be about {gb:.1f} GB on disk -- "
                "effectively a second copy of the image.\n\n"
                "If you meant to analyse everything, working on the full image "
                "does the same thing without the crop. Regions are for "
                "analysing or tuning on a genuine sub-area.\n\n"
                "Create it anyway?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return None

        if is_3d:
            sorted_zs = sorted(z_polygons.keys())
            if len(sorted_zs) == 1:
                z0_crop, z1_crop = 0, self.image_stack.shape[0]
                z_desc = "extruded through all Z"
            else:
                z0_crop = max(0, sorted_zs[0])
                z1_crop = min(self.image_stack.shape[0], sorted_zs[-1] + 1)
                z_desc = (f"Z {z0_crop}\u2013{z1_crop} "
                          f"({len(sorted_zs)} defined levels)")
        else:
            z0_crop, z1_crop = 0, None
            z_desc = "2D"

        return {"z_polygons": z_polygons, "y0": y0, "x0": x0, "y1": y1, "x1": x1,
                "crop_h": crop_h, "crop_w": crop_w,
                "z0": z0_crop, "z1": z1_crop, "z_desc": z_desc}

    def _write_roi_session(self, spec, roi_name: Optional[str] = None):
        """Create one region on disk. Returns (name, dir, crop memmap, config, record).

        `roi_name` is allocated by the caller, against every channel of the
        sample rather than this one alone -- see ``confirm_roi``. It is an
        argument rather than derived here because a name has to be reserved
        before the region is written, so that several regions drawn in one go
        don't all pick the same number.

        The record itself now comes from ``roi_sharing.roi_record_from_polygons``
        instead of being assembled here. The two were the same computation
        written twice, and the sibling channels are given THIS record verbatim --
        so if they ever diverged, a channel's crop would no longer be the region
        the drawing channel is analysing.
        """
        from .roi_sharing import roi_record_from_polygons, roi_session_dir

        sample_dir = os.path.dirname(self._full_processed_dir)
        if roi_name is None:
            from .roi_sharing import next_roi_name
            roi_name = next_roi_name(sample_dir)
        roi_dir = roi_session_dir(sample_dir, roi_name)
        if not roi_dir:
            # describe_channel could not read the folder; fall back to the legacy
            # path rather than refusing to create a region at all.
            roi_dir = self._full_processed_dir + "_roi"
            roi_name = "ROI 1"
        os.makedirs(roi_dir, exist_ok=True)
        print(f"  [ROI] creating session '{roi_name}' in "
              f"{os.path.basename(roi_dir)}")

        y0, x0, y1, x1 = spec["y0"], spec["x0"], spec["y1"], spec["x1"]
        z0_crop, z1_crop = spec["z0"], spec["z1"]
        z_polygons = spec["z_polygons"]

        record = roi_record_from_polygons(z_polygons,
                                          self._full_image_stack.shape)
        with open(os.path.join(roi_dir, "roi_polygon.json"), 'w') as fh:
            json.dump(record, fh, indent=2)

        crop_mm = self._build_crop_memmap(
            self._full_image_stack, y0, x0, y1, x1, z_polygons,
            os.path.join(roi_dir, "roi_image_crop.dat"),
            z0_crop=z0_crop, z1_crop=z1_crop,
        )
        roi_config = self._build_roi_config(
            y0, x0, y1, x1, self._full_config, z0=z0_crop, z1=z1_crop)
        with open(os.path.join(roi_dir, config_basename()), 'w') as fh:
            yaml.safe_dump(roi_config, fh, default_flow_style=False,
                           sort_keys=False)
        return roi_name, roi_dir, crop_mm, roi_config, record

    # --- Sharing a region with the sample's other channels ---

    def _sibling_sample_dirs(self) -> List[str]:
        """This sample's OTHER channel folders, or [] when there are none.

        The drawing channel is dropped from the front of the list: it is written
        by the normal ``_write_roi_session`` path, which also builds its crop and
        config, so including it in the propagation plan would have it flagged
        REPLACE against a directory that was just created.
        """
        from .roi_sharing import sibling_channel_dirs
        sample_dir = os.path.dirname(self._full_processed_dir
                                     or self.processed_dir)
        return sibling_channel_dirs(sample_dir)[1:]

    def _group_drawn_polygons(self, drawn, is_3d: bool):
        """Split drawn polygons into one entry per region.

        The rule is chosen to be predictable rather than clever:

          * one polygon                 -> one region
          * several, all on one Z slice -> one region EACH. This covers all of 2D
            and is what "draw several regions in one go" means.
          * several across >=2 Z slices -> ambiguous, so ask. The default stays
            "one region spanning Z", because that is the documented 3D workflow
            (draw the same structure on several slices) and silently changing it
            would split existing users' regions apart.

        Returns a list of {z: polygon} dicts, or [] if the user cancelled.
        """
        if len(drawn) <= 1:
            return [{z: poly} for z, poly in drawn]

        distinct_z = sorted({z for z, _ in drawn})
        if len(distinct_z) <= 1:
            return [{z: poly} for z, poly in drawn]

        reply = QMessageBox.question(
            None, "Several polygons drawn",
            f"You drew {len(drawn)} polygons across {len(distinct_z)} Z slices.\n\n"
            "Save them as ONE region spanning those slices, or as "
            f"{len(drawn)} SEPARATE regions?\n\n"
            "Yes  -  one region spanning Z\n"
            f"No   -  {len(drawn)} separate regions",
            QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
            QMessageBox.Yes,
        )
        if reply == QMessageBox.Cancel:
            return []
        if reply == QMessageBox.Yes:
            # One region. Where two polygons share a slice only one mask can be
            # applied to it, so say so rather than dropping one silently.
            merged = {}
            collisions = 0
            for z, poly in drawn:
                if z in merged:
                    collisions += 1
                merged[z] = poly
            if collisions:
                QMessageBox.information(
                    None, "Overlapping slices",
                    f"{collisions} polygon(s) shared a Z slice with another. A "
                    "single region uses one outline per slice, so the later "
                    "polygon was kept for those slices.\n\n"
                    "Choose 'separate regions' instead if you meant them to be "
                    "distinct.")
            return [merged]
        return [{z: poly} for z, poly in drawn]

    def confirm_roi(self) -> None:
        """
        Reads all drawn polygons (one per Z level or a single extruded one),
        builds the 3D crop, persists the ROI to disk, and reinitialises the
        pipeline on the sub-region.

        For 3D images: each shape in the layer carries the Z slice it was drawn
        on.  Multiple polygons at different Z levels define a true 3D ROI.
        Slices between defined levels use the nearest polygon (nearest-neighbour
        interpolation).  A single polygon is extruded through the full Z range.
        For 2D images: only the first/only polygon is used.
        """
        layer_name = "ROI Selection"
        if layer_name not in self.viewer.layers:
            QMessageBox.warning(None, "No ROI",
                                "Please draw an ROI first using '✏ Draw ROI'.")
            return

        shapes_layer = self.viewer.layers[layer_name]
        if not shapes_layer.data:
            QMessageBox.warning(None, "Empty ROI",
                                "The ROI layer contains no polygon. "
                                "Please draw one first.")
            return

        is_3d = self.image_stack.ndim == 3
        img_h = self.image_stack.shape[-2]
        img_w = self.image_stack.shape[-1]

        # --- Read the polygons LIVE from the drawing layer --------------------
        # Geometry is never taken from a snapshot recorded when a polygon
        # closed: a vertex inserted afterwards used to be invisible here, so
        # Apply cropped to the shape as it was at the moment of the closing
        # click. Only the Z tags are remembered, since a slice index is not
        # recoverable from the layer once the viewer has moved.
        drawn: List[Tuple[int, np.ndarray]] = self._read_roi_polygons(is_3d)
        if drawn:
            print(f"  [ROI] {len(drawn)} polygon(s) at "
                  f"Z={sorted({z for z, _ in drawn})}, "
                  f"{[len(p) for _, p in drawn]} vertices")
        else:
            # Nothing usable. Either every shape has under three vertices, or
            # the layer was populated without going through Draw.
            for raw in shapes_layer.data:
                arr = np.array(raw, dtype=float)
                if arr.ndim != 2 or arr.shape[0] < 3:
                    continue
                if arr.shape[1] == 3:
                    drawn.append((int(round(float(np.median(arr[:, 0])))),
                                  arr[:, 1:]))
                else:
                    drawn.append((0, arr))

        if not drawn:
            QMessageBox.warning(
                None, "Empty ROI",
                "No usable polygon was found. An outline needs at least three "
                "vertices.\n\n"
                + shape_edit_block(
                    "If a polygon closed before you meant it to, add vertices "
                    "to it, then Apply again."))
            return

        groups = self._group_drawn_polygons(drawn, is_3d)
        if not groups:
            return  # user cancelled the grouping question

        # --- Validate and describe every region before writing anything ---
        specs = []
        for z_polygons in groups:
            spec = self._roi_spec(z_polygons, is_3d, img_h, img_w)
            if spec is None:
                return          # a problem was reported; nothing written
            specs.append(spec)

        full_shape = self.image_stack.shape
        if len(specs) == 1:
            sp = specs[0]
            detail = (f"YX bounding box: rows {sp['y0']}\u2013{sp['y1']}, "
                      f"cols {sp['x0']}\u2013{sp['x1']}\n"
                      f"Crop YX size: {sp['crop_h']} \u00d7 {sp['crop_w']} px  "
                      f"(full image: {full_shape[-2]} \u00d7 {full_shape[-1]})\n"
                      f"Z range: {sp['z_desc']}\n")
        else:
            detail = f"{len(specs)} regions will be created:\n" + "\n".join(
                f"  \u2022 {sp['crop_h']} \u00d7 {sp['crop_w']} px, {sp['z_desc']}"
                for sp in specs) + "\n"

        reply = QMessageBox.question(
            None,
            "Confirm regions" if len(specs) > 1 else "Confirm ROI",
            detail + "\nEach region gets its own config and is processed "
            "independently, starting from Step 1.\n\nContinue?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        # _full_image_stack has to exist before names are allocated: the naming
        # scope reads the full image's folder, and self.image_stack is the crop
        # once a region is open.
        self._remember_full_image_state()

        # --- Name every region against ALL of the sample's channels -------
        # Previously names came from next_roi_name(this channel), so channel A's
        # "ROI 2" and channel B's "ROI 2" could be different regions. That
        # matters more now that a region drawn here is offered in every channel:
        # the name is the identity, so it has to be free everywhere or adopting
        # "ROI 2" next door could collide with a different region of that name.
        # Every cross-channel path keys on it too -- RelationalEngine._find_dat
        # (roi_name=...), regions_common_to_channels.
        #
        # Nothing is written to the other channels here. They pick the region up
        # when it is opened there, via available_roi_sessions. Copying eagerly
        # would mean a dialog on every Apply and regions piling up in channels
        # nobody asked about, and it would do nothing for regions drawn before
        # any of this existed.
        from .roi_sharing import choose_shared_roi_name
        naming_scope = ([os.path.dirname(self._full_processed_dir)]
                        + self._sibling_sample_dirs())
        names: List[str] = []
        for _ in specs:
            names.append(choose_shared_roi_name(naming_scope, reserved=names))

        QApplication.setOverrideCursor(Qt.WaitCursor)
        created = []
        try:
            for spec, name in zip(specs, names):
                created.append(self._write_roi_session(spec, roi_name=name))

            # --- Remove the draw layer before reinitializing ---
            if layer_name in self.viewer.layers:
                self.viewer.layers.remove(layer_name)
            self._roi_reset_drawing_state()

            if len(created) == 1:
                # One region: step into it, as before.
                name, roi_dir, crop_mm, roi_config, _rec = created[0]
                self._switch_to_roi_mode(crop_mm, roi_dir, roi_config,
                                         call_restore=False, roi_name=name)
            else:
                # Several regions: stepping into an arbitrary one would be a
                # guess, so stay on the full image and show them all. Use
                # "Open region" to enter one.
                for _n, _d, crop_mm, _c, _rec in created:
                    del crop_mm
                self._show_saved_region_layers()
                QApplication.restoreOverrideCursor()
                QMessageBox.information(
                    None, "Regions created",
                    f"{len(created)} regions were created:\n\n"
                    + "\n".join(f"  \u2022 {n}" for n, _d, _m, _c, _r in created)
                    + "\n\nThey are outlined on the full image. Use "
                      "'Open region' to work on one, or process them from the "
                      "Project View.")

        except Exception as exc:
            print(f"[ROI] confirm_roi failed: {exc}")
            traceback.print_exc()
            QMessageBox.critical(None, "ROI Error",
                                 f"Failed to set up ROI session:\n{exc}")
        finally:
            QApplication.restoreOverrideCursor()

    def clear_roi(self) -> None:
        """
        Removes the ROI draw layer.  If an ROI session is active, offers to
        return to full-image processing mode.  ROI outputs are kept on disk.
        """
        if self.ROI_LAYER_NAME in self.viewer.layers:
            self.viewer.layers.remove(self.ROI_LAYER_NAME)
        self._roi_reset_drawing_state()

        if not self.roi_active:
            return

        # Name the session being left, now that a channel can hold several.
        which = self.active_roi_name or "this region"
        reply = QMessageBox.question(
            None,
            "Return to Full Image",
            f"Return to full-image processing mode?\n\n"
            f"'{which}' and its outputs are KEPT on disk and can be reopened\n"
            "later. Use 'Delete region' to remove it permanently.",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self._switch_to_full_image_mode()
        except Exception as exc:
            print(f"[ROI] clear_roi failed: {exc}")
            traceback.print_exc()
            QMessageBox.critical(None, "ROI Error",
                                 f"Failed to return to full-image mode:\n{exc}")
        finally:
            QApplication.restoreOverrideCursor()

    # --- Engine: mode switching ---

    def _switch_to_roi_mode(
        self,
        cropped_image: np.ndarray,
        roi_processed_dir: str,
        roi_config: Dict[str, Any],
        call_restore: bool = False,
        roi_name: Optional[str] = None,
    ) -> None:
        """
        Reinitialises the pipeline to operate on *cropped_image*.

        Args:
            cropped_image:     Cropped (and masked) array or memmap.
            roi_processed_dir: The *_roi processed directory path.
            roi_config:        Config with rescaled physical dimensions.
            call_restore:      If True, calls restore_from_checkpoint() at the
                               end (used when loading an existing ROI session).
                               If False (fresh confirm), starts from Step 1.
        """
        self._stop_worker_safely()

        self.roi_active = True
        self.active_roi_name = roi_name
        self.image_stack = cropped_image
        self.processed_dir = extended(roi_processed_dir)
        # Same migration as the full-image path: a region config saved before
        # the modes merged carries the legacy step keys too.
        self.config = self._migrate_config(roi_config)
        self.initial_config = copy.deepcopy(roi_config)

        self._rebuild_strategy()
        self.clear_current_widgets()
        self._initialize_layers()

        if self.log_widget:
            self.log_widget.clear()
            shape = self.image_stack.shape
            self.log_widget.append(
                f"[ROI MODE]  crop shape: {shape}\n"
                f"            dir: {os.path.basename(roi_processed_dir)}"
            )

        self.current_step["value"] = 0
        self.strategy.intermediate_state = {}

        if call_restore:
            self.restore_from_checkpoint()
        else:
            # Fresh start: wipe any stale roi outputs and go to Step 1
            self.delete_all_checkpoint_files()
            self.create_step_widgets(self.processing_steps[0])

        # Notify connected slots (refresh_nav in app_launch) so the Back /
        # Forward / Process buttons reflect the current step index.
        self.process_finished.emit()

        print(f"[ROI] Now in ROI mode — shape {self.image_stack.shape}, "
              f"dir: {os.path.basename(roi_processed_dir)}")

    def _switch_to_full_image_mode(self, call_restore: bool = True) -> None:
        """Tears down the ROI session and reinstates full-image processing.

        `call_restore=False` is for passing THROUGH full-image mode on the way to
        another region. The restore prompt ("all steps complete - view results or
        restart?") describes the full image, so raising it when the user asked for
        a different region was answering a question they had not been asked.
        """
        if self._full_image_stack is None:
            return

        self._stop_worker_safely()

        self.roi_active = False
        self.active_roi_name = None
        # Full image gets its own auto-contrast again.
        self._full_contrast_limits = None
        self.image_stack = self._full_image_stack
        self.processed_dir = self._full_processed_dir
        self.config = copy.deepcopy(self._full_config)
        self.initial_config = copy.deepcopy(self._full_config)

        self._rebuild_strategy()
        self.clear_current_widgets()
        self._initialize_layers()

        if self.log_widget:
            self.log_widget.clear()
            self.log_widget.append("[FULL IMAGE MODE]")

        self.current_step["value"] = 0
        self.strategy.intermediate_state = {}
        if call_restore:
            self.restore_from_checkpoint()

        # Notify connected slots (refresh_nav in app_launch) so the Back /
        # Forward / Process buttons reflect the resumed step index.
        self.process_finished.emit()

        print("[ROI] Returned to full-image mode.")

    def _discard_step_artifact(self) -> None:
        """Delete the output of the step that was just interrupted.

        Best-effort and deliberately narrow: only the artifact named by the
        interrupted step's `StepDefinition`, never a whole directory. Losing a
        cancelled step's partial output is correct; deleting a neighbouring
        completed one would not be.
        """
        idx = getattr(self, "_cancelled_step_index", None)
        strategy = getattr(self, "strategy", None)
        if idx is None or strategy is None:
            return
        try:
            steps = strategy.get_step_definitions()
            if not (0 <= idx < len(steps)):
                return
            key = steps[idx].get("artifact")
            if not key:
                return                      # repeatable step, nothing to undo
            path = strategy.get_checkpoint_files().get(key)
            if path and os.path.exists(path):
                os.remove(path)
                lifecycle("worker.stop.artifact_discarded", {"step": idx, "key": key})
                log.info("Discarded partial artifact for cancelled step %s: %s",
                         idx, path)
        except Exception:
            log.exception("Could not discard the cancelled step's artifact")

    def _stop_worker_safely(self) -> None:
        """Stops a running step: kills the worker processes it spawned, then
        detaches the (now quickly-unwinding) thread so it can't crash the app on
        destruction."""
        if getattr(self, 'worker', None) and self.worker.isRunning():
            lifecycle("worker.stop.begin", {
                "baseline_pids": len(getattr(self, '_worker_child_baseline', set())),
            })
            _register_quit_hook()  # Ensure cleanup happens at shutdown

            # FIRST, ask the step itself to stop.
            #
            # Killing the children is not enough, and the comment below used to
            # claim it was. Steps 2 and 4 are single-threaded and in-process, so
            # they spawn no children: nothing was killed, the thread was
            # detached, and it went on to run the entire step -- holding a core
            # and several GB long after the window was gone. The flag is checked
            # at chunk boundaries, so the step stops somewhere its data is in a
            # known state. The worker's own token is set, so the run stays
            # cancelled even after the next step is launched.
            _cancel_request(getattr(self.worker, "cancel_token", None))
            _cancel_request()

            # Then kill the multiprocessing.Pool workers this step spawned, for
            # the steps that have them. Once they die, the imap loop in the
            # worker thread raises and unwinds on its own.
            try:
                _terminate_new_children(getattr(self, '_worker_child_baseline', set()))
            except Exception:
                pass

            try:
                self.worker.finished_signal.disconnect()
                self.worker.error_signal.disconnect()
            except Exception:
                pass

            # _on_step_finished won't run now (signals are detached), so restore
            # the streams here or stdout stays pointed at a dead log widget.
            try:
                self._log_timer.stop()
            except Exception:
                pass
            try:
                sys.stdout = self.original_stdout
                sys.stderr = self.original_stderr
            except Exception:
                pass

            # PRESERVE data references so the unwinding worker doesn't segfault
            # reading a memmap we might otherwise free.
            self.worker._preserved_strategy = self.strategy
            self.worker._preserved_stack = self.image_stack

            # Remove the artifact of the step being interrupted.
            #
            # A step is judged complete by its artifact EXISTING
            # (`StepDefinition.artifact`), and several steps create their output
            # file at full size before filling it -- step 4 opens
            # `final_seg_path` with mode='w+' and then copies into it. Stopping
            # midway would leave a correctly-sized, partly-written file that the
            # next run reads as a finished step and builds on.
            self._discard_step_artifact()

            self.worker.setParent(None)
            _orphan_threads.append(self.worker)
            self.worker.finished.connect(lambda w=self.worker: _cleanup_orphan_thread(w))
            self.worker = None
            lifecycle("worker.stop.detached", {"orphan_count": len(_orphan_threads)})

    def shutdown_and_cleanup(self) -> None:
        """Forcefully clears all data references and Napari internal buffers."""
        # Check if worker is running BEFORE we stop it
        is_worker_running = getattr(self, 'worker', None) and self.worker.isRunning()
        try:
            n_layers = len(self.viewer.layers) if self.viewer else 0
        except Exception:
            n_layers = "?"
        lifecycle("cleanup.shutdown.begin", {
            "worker_running": bool(is_worker_running),
            "layers": n_layers,
        })
        self._stop_worker_safely()

        # 1. Clear Napari layers and buffers first
        if self.viewer:
            lifecycle("cleanup.layers.clear")
            try:
                self.viewer.layers.clear() 
            except Exception:
                log.exception("Error clearing napari layers")
        
        # 2. Clear strategy and large data references
        if hasattr(self, 'strategy') and self.strategy is not None:
            if hasattr(self.strategy, 'intermediate_state'):
                # CRITICAL FIX: DO NOT clear the dictionary in-place if a worker is running!
                # Doing so rips the memory-mapped file out from under the Loky process pool, causing a crash.
                if not is_worker_running:
                    lifecycle("cleanup.intermediate_state.clear")
                    self.strategy.intermediate_state.clear() 
                else:
                    lifecycle("cleanup.intermediate_state.skip", {"reason": "worker still running"})
            self.strategy = None
        
        lifecycle("cleanup.refs.release")  # dropping image_stack / viewer refs
        self.image_stack = None 
        self.viewer = None 
        
        gc.collect()
        gc.collect()
        lifecycle("cleanup.shutdown.end")
        log.info("Deep cleanup complete. All heavy references released.")

    def _calculate_spacing(self) -> None:
        """Parses spacing from config or defaults to 1.0."""
        from .metadata import require_dimensions

        # Rank comes from the loaded image, not from the mode string, which is
        # the same for every project now. Passing it also lets
        # require_dimensions reject a config whose block disagrees with the
        # image -- the protection the old mode-based key choice provided.
        ndim = len(self.image_stack.shape)
        # No fallback. Defaulting a TOTAL extent to 1.0 made a whole 2916 px axis
        # one micron across, which silently rescaled every physical parameter --
        # a 0.7 um smoothing sigma became a 2084 px blur. An unset extent stops
        # the run instead.
        label = (self.active_roi_name
                 or os.path.basename(os.path.dirname(self.processed_dir))
                 or "this image")
        dim = require_dimensions(self.config, source=label, ndim=ndim)
        tx = dim['x']
        ty = dim['y']
        tz = dim['z'] if 'z' in dim else 1.0

        shape = self.image_stack.shape
        
        if len(shape) == 2:
            # 2D Case
            ys = ty / shape[0] if shape[0] > 0 else 1.0
            xs = tx / shape[1] if shape[1] > 0 else 1.0
            self.spacing = (1.0, ys, xs)  # Z=1.0 for compatibility
            self.z_scale_factor = 1.0
            
        elif len(shape) == 3:
            # 3D Case
            zs = tz / shape[0] if shape[0] > 0 else 1.0
            ys = ty / shape[1] if shape[1] > 0 else 1.0
            xs = tx / shape[2] if shape[2] > 0 else 1.0
            self.spacing = (zs, ys, xs)
            self.z_scale_factor = zs / xs if xs > 1e-9 else 1.0
            
        else:
            self.spacing = (1.0, 1.0, 1.0)
            self.z_scale_factor = 1.0

    def _remember_full_image_state(self) -> None:
        """Snapshot everything needed to return to the full image later.

        ONE place, called by every path that enters a region. There used to be two
        independent copies of this: confirm_roi captured the display range, and the
        session loader did not. Entering a region by drawing it therefore kept the
        full image's brightness while opening a SAVED region did not, so the crop
        came up auto-contrasted against its own mostly-zero array and looked
        thresholded. Adding the fourth line to only one copy is what caused that,
        so there is no second copy to forget.

        Idempotent: does nothing once a region is already active, so passing
        through does not snapshot a crop as if it were the full image.
        """
        if self.roi_active:
            return
        self._full_image_stack = self.image_stack
        self._full_processed_dir = self.processed_dir
        self._full_config = copy.deepcopy(self.config)
        self._full_contrast_limits = self._current_contrast_limits()

    def _current_contrast_limits(self):
        """Contrast limits of the image layer currently on screen, or None."""
        name = f"Original stack ({self.processing_mode} mode)"
        try:
            if name in self.viewer.layers:
                return list(self.viewer.layers[name].contrast_limits)
        except Exception:
            pass
        return None

    def _layer_scale(self) -> tuple:
        """Napari `scale` for layers over the current image.

        Single source of truth so an overlaid layer cannot end up in a different
        world space from the image. That mattered: the ROI Shapes layer used to be
        added unscaled, and because the 2D branch below scales by MICRONS PER
        PIXEL, napari then reported polygon vertices in microns while confirm_roi
        read them as pixel indices -- cropping the wrong part of the image.
        """
        return (
            (self.z_scale_factor, 1, 1) if self.image_stack.ndim == 3
            else (self.spacing[1], self.spacing[2])
        )

    def _display_levels(self):
        """Pyramid levels for the image layer, or None to show it directly.

        Only for the FULL image: an ROI crop is a small `.dat` of its own and
        needs no preview, and `self.image_stack` is then the crop rather than
        the file `self.file_loc` names, so a pyramid built from the latter
        would draw the wrong pixels.

        `self.image_stack` is left untouched either way. Every crop, shape and
        rank check in this class reads it, and the layer is the only thing that
        should ever see a reduced level -- the pyramid exists to draw pixels,
        not to measure them.
        """
        if self.roi_active:
            return None
        try:
            from .display_pyramid import open_levels
            return open_levels(self.file_loc)
        except Exception as exc:
            print(f"  [display] preview unavailable ({exc}); "
                  "showing full resolution")
            return None

    def _initialize_layers(self) -> None:
        """Adds the original image to Napari."""
        self.viewer.layers.clear() 
        layer_name = f"Original stack ({self.processing_mode} mode)"
        if layer_name in self.viewer.layers:
            self.viewer.layers.remove(layer_name)

        levels = self._display_levels()
        source = levels if levels else self.image_stack
        # Explicit limits so napari does not scan pixel data to invent them.
        # That scan is a large part of the time to open one of these images,
        # and it reads a different array once a pyramid is present, which is
        # why the slider handles moved as soon as one appeared.
        # None when no range could be computed: add_image's own default.
        limits = None
        try:
            from .display_pyramid import contrast_limits_for
            computed = contrast_limits_for(source)
            if computed:
                limits = list(computed)
        except Exception:
            limits = None
        layer = self.viewer.add_image(
            source, name=layer_name, scale=self._layer_scale(),
            multiscale=bool(levels), contrast_limits=limits
        )
        # Carry the full image's display range into an ROI session. A crop is
        # bounding-box shaped with everything outside the polygon zeroed, so
        # napari's auto-contrast stretches to that mostly-empty array and the
        # sub-region looks thresholded rather than like the image it came from.
        if getattr(self, "_full_contrast_limits", None):
            try:
                layer.contrast_limits = self._full_contrast_limits
            except Exception:
                pass

        # Outline any saved regions so they are visible from the full image, and
        # reachable via 'Open region', instead of being invisible unless a prompt
        # happened to be answered on open.
        if not self.roi_active:
            try:
                self._show_saved_region_layers()
            except Exception as exc:
                print(f"  [ROI] could not outline saved regions: {exc}")

    def restore_from_checkpoint(self) -> None:
        """
        Load whatever is already on disk and carry on from there.

        This used to prompt Resume/View or Restart on every open. Reopening a
        channel to continue it is the reason for reopening it, so the question
        had an obvious answer, and the destructive alternative does not belong
        in front of the common case. Restart lives in the viewer instead.

        `_confirm_restart` still asks before acting, because that is the
        choice worth interrupting for: it deletes every computed output for
        the channel.
        """

        checkpoint_step = self.strategy.get_last_completed_step()

        if checkpoint_step <= 0:
            self.create_step_widgets(self.processing_steps[0])
            return

        # Load saved config (once, before prompting).
        files = self.strategy.get_checkpoint_files()
        if files.get("config") and os.path.exists(files["config"]):
            try:
                with open(files["config"], 'r') as f:
                    saved = yaml.safe_load(f)
                    if saved:
                        self.config.update(saved)
                        self.strategy.config = self.config
                        # Restore intermediate state (e.g. threshold)
                        if 'saved_state' in self.config:
                            s = self.config['saved_state']
                            if 'segmentation_threshold' in s:
                                self.strategy.intermediate_state['segmentation_threshold'] = \
                                    float(s['segmentation_threshold'])
            except Exception:
                pass

        is_complete = (checkpoint_step == self.num_steps)

        def _accept_existing() -> None:
            """Non-destructive outcome: load what's on disk and settle there."""
            if not is_complete:
                self.strategy.intermediate_state['original_volume_ref'] = self.image_stack
            self.load_checkpoint_data(checkpoint_step)
            self.current_step["value"] = checkpoint_step
            if not is_complete and checkpoint_step < self.num_steps:
                self.create_step_widgets(self.processing_steps[checkpoint_step])

        # Resume, without asking. Reopening a partly-processed channel used to
        # stop on "Resume previous session? / Restart", which asks a question
        # whose answer is obvious: you opened it to carry on. Restart is the
        # rare, destructive one, so it is a button in the viewer rather than a
        # gate in front of the common case.
        #
        # Loading what is on disk is also the outcome the old dialog already
        # defaulted to on Escape or a dismissal, so this is the path that was
        # taken anyway whenever the prompt was waved away.
        if is_complete:
            print("  [Checkpoint] all steps complete; showing saved results.")
        else:
            print(f"  [Checkpoint] resuming from step {checkpoint_step + 1} "
                  f"(found data up to step {checkpoint_step}).")
        _accept_existing()

    def restart_processing(self) -> None:
        """Ask which step to restart from, then delete that step's results and
        every later step's.

        The viewer's entry point for what used to be the Restart button on the
        open prompt. Choosing step 1 is the full restart (`_confirm_restart`):
        every computed output goes and the parameters return to the project's.
        Choosing a later step (`_confirm_restart_from`) keeps the earlier
        steps' results and the current parameters, so one step can be re-run
        without changing a parameter just to invalidate it. Only completed
        steps are offered; the default is the last one.
        """
        last = self.strategy.get_last_completed_step()
        if last <= 0:
            QMessageBox.information(
                None, "Nothing to restart",
                "This channel has no saved results yet.")
            return
        from PyQt5.QtWidgets import QInputDialog  # type: ignore
        labels = [
            f"Step {i + 1}: {self.step_display_names.get(m, m)}"
            for i, m in enumerate(self.processing_steps[:last])
        ]
        label, ok = QInputDialog.getItem(
            self.viewer.window._qt_window, "Restart processing",
            "Restart from which step?\n"
            "Its results and those of every later step are deleted;\n"
            "the results of earlier steps are kept.",
            labels, len(labels) - 1, False,
        )
        if not ok:
            return
        step = labels.index(label) + 1
        if step == 1:
            self._confirm_restart()
        else:
            self._confirm_restart_from(step)

    def _confirm_restart_from(self, step: int) -> bool:
        """Confirm, then delete the results of `step` (1-based) and all later
        steps, keep the earlier ones, and open `step` for processing.

        Uses the same per-step cleanup as a re-run (`cleanup_step`), so exactly
        the files and layers each step owns are removed. The parameters and the
        strategy's intermediate state are kept: that state only holds step 1's
        outputs, which a restart from step 2 or later still needs. Returns True
        if anything was deleted.
        """
        name = self.step_display_names.get(
            self.processing_steps[step - 1], self.processing_steps[step - 1])
        reply = QMessageBox.question(
            self.viewer.window._qt_window,
            "Confirm Restart",
            f"This will delete the results of step {step} ({name}) and of every "
            f"later step.\nThe results of steps 1-{step - 1} are kept.\n"
            "Are you sure?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,   # default, and Escape/close, map to No
        )
        if reply != QMessageBox.Yes:
            return False
        for k in range(step, self.num_steps + 1):
            self.cleanup_step(k)
        self.current_step["value"] = step - 1
        self.create_step_widgets(self.processing_steps[step - 1])
        return True

    def _confirm_restart(self) -> bool:
        """Confirm, then delete old files and restart from Step 1.

        Returns True if the pipeline was actually reset, False if the user
        declined or dismissed the confirmation. This method deliberately does
        NOT re-open the resume/restart prompt itself: the caller decides what to
        do next. Recursing back into restore_from_checkpoint() here is what let a
        repeated/automatic dismissal spawn an unbounded chain of dialogs.
        """
        reply = QMessageBox.question(
            self.viewer.window._qt_window,
            "Confirm Restart",
            "This will delete all existing processing files for this mode.\nAre you sure?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,   # default, and Escape/close, map to No
        )

        if reply != QMessageBox.Yes:
            return False

        self.delete_all_checkpoint_files()
        self.current_step["value"] = 0
        self.strategy.intermediate_state = {}
        self.config = self.initial_config.copy()
        self.strategy.config = self.config
        self._initialize_layers()
        self.create_step_widgets(self.processing_steps[0])
        return True

    def delete_all_checkpoint_files(self) -> None:
        """Helper to clear disk artifacts."""
        for _, path in self.strategy.get_checkpoint_files().items():
            self.strategy._remove_file_safely(path)

    def load_checkpoint_data(self, checkpoint_step: int) -> None:
        """Loads visualization data."""
        self.strategy.load_checkpoint_data(self.viewer, checkpoint_step)

    def cleanup_step(self, step_number: int, keep_layers: bool = False) -> None:
        """Cleans artifacts for a specific step.

        `keep_layers=True` deletes the step's files but leaves its napari layers
        alone. Passing viewer=None is what suppresses layer removal, since
        `_remove_layer_safely` no-ops on a None viewer -- the same path the batch
        processor already uses.

        This exists for the re-process case: destroying the layer for a step that
        is about to re-add it forces napari to free and reallocate the GPU
        texture. Repeating that on every re-run churned the driver, and on at
        least one AMD setup ended in a GPU context loss and a SIGABRT. Updating
        the layer in place (which `_add_layer_safely` does when the layer still
        exists) avoids the churn entirely.
        """
        self.strategy.cleanup_step_artifacts(
            None if keep_layers else self.viewer, step_number)

    # ------------------------------------------------------------------ #
    # Valid frontier + non-destructive navigation
    # ------------------------------------------------------------------ #
    # Model: steps [0, frontier) are "processed and current" (their artifact is
    # on disk and their parameters are unchanged). `frontier` is the first step
    # that is unprocessed OR (for the step currently on screen) has unsaved edits.
    # Because edits are never allowed to survive navigation, only the current
    # step can ever be dirty, so the frontier is fully determined by on-disk
    # artifacts plus the current step's edit state. Navigation (Back/Forward) is
    # non-destructive; only Process deletes downstream results.

    def _params_snapshot(self, config_key: str) -> Dict[str, Any]:
        """Deep-copied {param_name: value} for a step's parameter block."""
        block = self.config.get(config_key, {}) or {}
        params = block.get("parameters", {}) or {}
        return {
            name: copy.deepcopy(pconf.get("value"))
            for name, pconf in params.items()
            if isinstance(pconf, dict)
        }

    def is_current_step_dirty(self) -> bool:
        """True if the on-screen step has parameter values differing from the
        ones its widgets were built from (i.e. unsaved edits)."""
        # No editable step is shown when we're past the last step (e.g. right
        # after processing the final step, which clears the widgets). The stale
        # baseline from the step we just committed must not read as "dirty".
        cur = self.current_step["value"]
        if cur < 0 or cur >= self.num_steps:
            return False
        key = getattr(self, "_active_config_key", None)
        if not key:
            return False
        # The interaction-analysis step is repeatable and not part of the
        # processed segmentation chain, so it never gates navigation.
        if getattr(self, "current_step_method", None) == "execute_interaction_analysis":
            return False
        return self._params_snapshot(key) != getattr(self, "_active_baseline", {})

    def _revert_current_edits(self) -> None:
        """Restore the current step's parameters to their built-from baseline."""
        key = getattr(self, "_active_config_key", None)
        baseline = getattr(self, "_active_baseline", None)
        if not key or baseline is None:
            return
        params = (self.config.get(key, {}) or {}).get("parameters", {}) or {}
        for name, val in baseline.items():
            if isinstance(params.get(name), dict):
                params[name]["value"] = copy.deepcopy(val)

    def valid_frontier(self) -> int:
        """0-based index of the first step that is not processed-and-current."""
        completed = self.strategy.get_last_completed_step()  # count of leading done
        frontier = completed
        cur = self.current_step["value"]
        # Editing an already-processed step collapses the frontier to it: its
        # downstream results are now provisional until it is re-processed.
        if cur < frontier and self.is_current_step_dirty():
            frontier = cur
        return frontier

    def can_go_back(self) -> bool:
        return self.current_step["value"] > 0

    def can_go_forward(self) -> bool:
        """Forward moves into any already-valid position, up to and including the
        terminal 'all steps complete' state (current == num_steps) once every
        step is processed. The valid frontier is the only cap: a config that
        isn't fully processed, or an edited (dirty) current step, stops Forward
        at the right place.
        """
        cur = self.current_step["value"]
        return (cur + 1) <= self.valid_frontier()

    def can_process(self) -> bool:
        """Process is available on the first non-valid step, i.e. the current
        step is either unprocessed or has unsaved edits (which collapse the
        frontier to it). Clean, already-processed steps have nothing to compute."""
        cur = self.current_step["value"]
        if cur >= self.num_steps:
            return False
        return cur == self.valid_frontier()

    def go_forward(self) -> None:
        """Navigate forward without computing anything.

        Advancing past the last step lands on the terminal 'complete' state
        (current == num_steps): no parameter widgets, just the final results
        (the viewer layers persist). This mirrors where processing the last step
        leaves you, so Back/Forward are symmetric at the end.
        """
        if not self.can_go_forward():
            return
        self.current_step["value"] += 1
        idx = self.current_step["value"]
        if idx >= self.num_steps:
            self.clear_current_widgets()
        else:
            self.create_step_widgets(self.processing_steps[idx])

    def go_back(self) -> None:
        """Non-destructive back navigation.

        Results are never deleted by going back. If the current step has unsaved
        edits, the user must resolve them first: discard (revert to the last
        committed values) or process now (compute this step, which clears later
        results). Cancelling leaves everything as-is.
        """
        if not self.can_go_back():
            return

        if self.is_current_step_dirty():
            parent = None
            try:
                parent = self.viewer.window._qt_window
            except Exception:
                parent = None
            box = QMessageBox(parent)
            box.setIcon(QMessageBox.Warning)
            box.setWindowTitle("Unsaved parameter changes")
            box.setText("You changed parameters on this step but haven't processed them.")
            box.setInformativeText(
                "Going back won't keep un-processed edits. Discard them, or "
                "process this step now (which clears any later results and "
                "recomputes)?"
            )
            discard_btn = box.addButton("Discard changes", QMessageBox.DestructiveRole)
            process_btn = box.addButton("Process now", QMessageBox.AcceptRole)
            cancel_btn = box.addButton("Cancel", QMessageBox.RejectRole)
            box.setDefaultButton(cancel_btn)
            box.exec_()
            clicked = box.clickedButton()

            if clicked == cancel_btn:
                return
            if clicked == process_btn:
                # Commit the edits by processing; stay on this step (processing
                # is asynchronous, so we don't also navigate). The user can go
                # back again once it completes.
                self.execute_processing_step()
                return
            # Discard: revert to the committed values, then navigate.
            self._revert_current_edits()

        self.current_step["value"] -= 1
        self.create_step_widgets(self.processing_steps[self.current_step["value"]])

    @staticmethod
    def _migrate_config(config: Dict[str, Any]) -> Dict[str, Any]:
        """Bring a config to the current schema, reporting what changed.

        Logged (unlike the silent migration inside ProcessingStrategy) because
        this runs once per opened image, so the report is useful rather than
        noise -- and because a user who opens an old project should be able to
        see in the log that its keys were translated.
        """
        try:
            from ..fluorescence_module.config_migration import normalise_config
            return normalise_config(config)
        except Exception as exc:
            print(f"[gui] config migration unavailable: {exc}")
            return config

    def _persist_project_config(self) -> bool:
        """Write `self.config` back to the sample's own YAML. True if written.

        `strategy.save_config` writes the RUN PROVENANCE record inside the
        results directory. `app_launch` opens a sample by reading the first
        .yaml in the sample FOLDER, so anything adopted here that is not written
        there is lost the moment the viewer closes: the widened bounds reached
        the provenance file and the editor rebuilt from a config that had never
        heard of the parameter.

        The same gap applies to an accepted reconcile with real parameter
        changes -- the merged config was adopted in memory and recorded in the
        provenance, and the next open reconciled all over again from the stale
        sample config.

        Written to a temporary file and renamed, so an interrupted write cannot
        leave a sample folder with a truncated config -- the one file that makes
        the folder recognisable as a sample.
        """
        # NOT in an ROI session. `self.config` then describes the CROP -- its
        # `dimensions` are the region's physical extent, not the image's -- and
        # `self.inputdir` is still the sample folder, so writing it there
        # replaces the whole image's calibration with a region's. The result is
        # a non-square micron-per-pixel and an image that renders squished,
        # which is exactly what happened: a sample folder ended up with a
        # crop's 499 x 452 um over an 18468 x 17725 image.
        #
        # An ROI session has its own config, written by `_ensure_roi_session`
        # into the ROI directory, and that is the only file its values belong
        # in. There is nothing to persist here.
        if getattr(self, "roi_active", False):
            print("[config] ROI session: leaving the sample config untouched")
            return False

        try:
            names = [f for f in sorted(os.listdir(self.inputdir))
                     if f.lower().endswith((".yaml", ".yml"))]
        except OSError as exc:
            print(f"[config] could not list {self.inputdir}: {exc}")
            return False
        if not names:
            print(f"[config] no config found in {self.inputdir}; nothing to update")
            return False

        target = os.path.join(self.inputdir, names[0])
        partial = target + ".part"
        try:
            with open(partial, "w") as handle:
                yaml.safe_dump(self.config, handle, default_flow_style=False,
                               sort_keys=False)
            os.replace(partial, target)
            return True
        except Exception as exc:
            try:
                if os.path.isfile(partial):
                    os.remove(partial)
            except OSError:
                pass
            print(f"[config] could not update {os.path.basename(target)}: {exc}")
            return False

    def _ensure_config_canonical(self, step_index: int) -> bool:
        """Make the config match the current pipeline before (re)processing.

        Returns True if processing may proceed now (the config was already
        current). Returns False if it must not proceed right now — because the
        user cancelled, a config problem was surfaced, or the config was just
        canonized (in which case the widgets have been rebuilt to the current
        pipeline and the user is asked to review and press Process again).

        This is the ONLY place staleness is enforced. Viewing results and
        cross-channel analysis never reach here, so an old run can always be
        inspected or analysed without reconciling; only actual computation is
        gated. A config that merely holds different-but-valid tuned values
        reconciles clean and is left untouched, so normal use has no friction.
        """
        try:
            from .config_library import reconcile, ConfigLibraryError
            from .reconcile_dialog import confirm_reconcile
        except Exception as exc:
            # Don't silently skip: say so, but don't block processing either.
            print(f"[reconcile] unavailable, proceeding without canonize: {exc}")
            return True

        parent = None
        try:
            parent = self.viewer.window._qt_window
        except Exception:
            parent = None

        try:
            recon = reconcile(self.config)
        except ConfigLibraryError as exc:
            QMessageBox.critical(
                parent, "Config error",
                "This run's config can't be reconciled against the current "
                f"pipeline, so it can't be re-processed:\n\n{exc}"
            )
            return False
        except Exception as exc:
            QMessageBox.critical(parent, "Config error", str(exc))
            return False

        if recon.is_clean:
            return True  # already current — nothing to do

        if not recon.affects_results:
            # Nothing here changes what a re-run produces: definitions that
            # drifted (bounds, labels, descriptions), and parameters the
            # reference gained whose defaults reproduce the behaviour of runs
            # made before they existed. There is nothing to warn about and
            # nothing to invalidate, so adopt it silently.
            #
            # This is what a widened maximum needs. `merged` is a deepcopy of
            # the reference with the source's values carried over, so it has
            # been correct all along; `is_clean` used to report True whenever
            # nothing value-affecting had changed, and the caller discarded it.
            # A project set up before a bound moved could therefore never see
            # the new range.
            self.config = recon.merged
            self.initial_config = copy.deepcopy(recon.merged)
            self.strategy.config = self.config
            # BOTH files: the provenance record, and the sample's own config,
            # which is what app_launch reads when the sample is next opened.
            try:
                self.strategy.save_config(self.config)
            except Exception as exc:
                print(f"[config] could not record refreshed definitions: {exc}")
            self._persist_project_config()
            for line in recon.summary_lines():
                print(f"[config] {line}")
            if self.current_step_method:
                self.create_step_widgets(self.current_step_method)
            return True

        # Did the user have un-processed edits on the current step when they hit
        # Process? If so, once we canonize we can run those edits straight away
        # instead of forcing a second Process click (the reported friction: the
        # rebuild below resets the step's baseline, so the pending edit would
        # otherwise stop reading as "dirty" and the Process button would grey
        # out until the user re-typed the same change).
        was_dirty = self.is_current_step_dirty()

        # Work out which *already-computed* results this reconcile invalidates.
        # A step is stale if its parameters changed (clamped / reset / type
        # changed / a param added or removed) or the step itself was added by the
        # current pipeline. Everything from the earliest such step onward depends
        # on it, so those results must go — otherwise old outputs would look like
        # they came from the new parameters. (Steps the reference dropped aren't
        # current-pipeline steps, so they don't map to a result to invalidate.)
        changed_keys = {c.step for c in recon.param_changes} | set(recon.added_steps)
        step_keys = [self.strategy.get_config_key(s["method"])
                     for s in self.strategy.steps]
        changed_indices = [i for i, k in enumerate(step_keys) if k in changed_keys]
        earliest = min(changed_indices) if changed_indices else None

        completed = self.strategy.get_last_completed_step()  # count of leading done
        # Only completed steps have results to lose; the affected, data-bearing
        # steps run from `earliest` up to the last completed step.
        affected = []
        if earliest is not None and earliest < completed:
            for i in range(earliest, completed):
                method = self.processing_steps[i]
                affected.append(
                    f"Step {i + 1}: {self.step_display_names.get(method, method)}"
                )

        # Stale: show the diff (and, if results will be lost, warn explicitly).
        if not confirm_reconcile(parent, recon, context="Re-processing this run",
                                 impact_lines=affected or None):
            return False  # user cancelled — leave the config and results untouched

        # Adopt the reconciled config and persist it.
        self.config = recon.merged
        self.initial_config = copy.deepcopy(recon.merged)
        self.strategy.config = self.config
        # Write it back to the sample's own config as well, not only to the run
        # provenance: `app_launch` reads the sample folder's YAML, so a config
        # adopted here but not written there means the next open reconciles the
        # same stale file again and re-asks a question already answered.
        self._persist_project_config()

        # Delete the now-invalid results (the earliest changed step and every
        # step after it), so nothing on disk claims to come from the new params.
        if affected:
            for i in range(earliest, self.num_steps):
                self.cleanup_step(i + 1)  # cleanup_step_artifacts is 1-based
            # Land on the first step that must be recomputed so Process is
            # enabled there (frontier == cursor == earliest after the cleanup).
            self.current_step["value"] = earliest

        try:
            self.strategy.save_config(self.config)
        except Exception as exc:
            print(f"[reconcile] could not persist canonized config: {exc}")

        idx = self.current_step["value"]
        if idx < self.num_steps:
            self.create_step_widgets(self.processing_steps[idx])
        else:
            self.clear_current_widgets()
        self.params_edited.emit()  # let the nav buttons re-evaluate

        if affected:
            QMessageBox.information(
                parent, "Config updated \u2014 stale results cleared",
                "This run was tuned on a different pipeline version, so its config "
                "was updated to match the current one and the now-outdated results "
                f"for {len(affected)} step(s) were cleared. Your tuned values were "
                "kept wherever they still apply. Review the parameters, then press "
                "Process to recompute from the first cleared step."
            )
            return False  # results were lost — make the user review + click again

        if was_dirty:
            # The user was mid-tune and pressed Process; they've now approved the
            # config diff, and their edits survived into the canonical config.
            # Run them now rather than forcing another click.
            return True

        QMessageBox.information(
            parent, "Config updated to current pipeline",
            "This run was tuned on a different pipeline version, so its config "
            "was updated to match the current one. Your tuned values were kept "
            "wherever they still apply. No completed results were affected. "
            "Review the parameters, then press Process to run."
        )
        return False

    # --- Step Execution ---

    def execute_processing_step(self) -> None:
        """
        Triggers execution of the current step in a background thread.
        Handles UI locking, log redirection, and parameter validation.
        """
        # ---> NEW: Prevent overwriting an active thread (Double-click protection)
        if getattr(self, 'worker', None) and self.worker.isRunning():
            print("A processing step is already running. Ignoring click.")
            return

        step_index = self.current_step["value"]
        if step_index >= self.num_steps:
            return

        logical_step = self.processing_steps[step_index]
        step_display = self.step_display_names.get(
            logical_step, f"Step {step_index + 1}"
        )

        # Before computing, ensure a stale config is brought up to the current
        # pipeline (interaction analysis is exempt — repeatable, not in the
        # canonical chain). If this canonizes or is cancelled, don't process now.
        if logical_step != "execute_interaction_analysis":
            if not self._ensure_config_canonical(step_index):
                return

        current_values = self.get_current_values()
        
        # Validation for Interaction Step
        if logical_step == "execute_interaction_analysis":
            if not current_values.get("target_channel_folder"):
                QMessageBox.warning(
                    None, "Missing Input",
                    "Please select a Reference Channel folder first."
                )
                return

        # Prepare Execution
        self.strategy.save_config(self.config)
        
        # Clear results this run invalidates.
        #
        # `step_index` is 0-based and cleanup_step is 1-based, so `step_index + 1`
        # is THIS step, not the next one -- the old loop started there and so
        # removed the current step's own layer moments before re-adding it. Its
        # files are still deleted (a step that fails partway must not leave a
        # previous run's artifact behind, which would make resume think it
        # succeeded), but its layers are kept so the re-add updates in place.
        self.cleanup_step(step_index + 1, keep_layers=True)
        for i in range(step_index + 2, self.num_steps + 1):
            self.cleanup_step(i)
        
        # Ensure state has image reference
        if 'original_volume_ref' not in self.strategy.intermediate_state:
            self.strategy.intermediate_state['original_volume_ref'] = self.image_stack

        # Setup UI
        # ONLY clear log here, when starting a new run explicitly
        if self.log_widget:
            self.log_widget.clear()
            self.log_widget.append(f"--- Starting {step_display} ---\n")
        
        self._set_ui_busy(True)
        self.process_started.emit()

        # Redirect Stdout
        self.output_stream = OutputStream(passthrough=self.original_stdout)
        sys.stdout = self.output_stream
        sys.stderr = self.output_stream
        self._log_timer.start()

        # Start Worker
        # Record existing children first so _stop_worker_safely can later kill
        # only the pool workers *this* step spawns.
        self._worker_child_baseline = _snapshot_child_pids()
        # Cleared here rather than when a step ENDS: a step that ended by being
        # cancelled must leave the flag set, or anything queued behind it would
        # start with a stale request already pending.
        _cancel_clear()
        self._cancelled_step_index = step_index
        lifecycle("worker.start", {
            "step": step_index,
            "baseline_children": len(self._worker_child_baseline),
        })
        self.worker = StepWorker(
            self.strategy, step_index, self.image_stack, current_values
        )
        self.worker.setParent(self)
        self.worker.finished_signal.connect(self._on_step_finished)
        self.worker.start()

    def _drain_log(self) -> None:
        """Moves whatever the pipeline has printed into the log widget.

        Called on a timer, on the GUI thread, so one insert covers a hundred
        milliseconds of output instead of one insert per `print`.
        """
        stream = self.output_stream
        if stream is None:
            return
        text = stream.drain()
        if not text:
            return
        self._append_log(text)

    def _append_log(self, text: str) -> None:
        """Appends text to the GUI log widget."""
        if not self.log_widget:
            return

        try:
            # C++ check: might raise RuntimeError if wrapped object deleted
            bar = self.log_widget.verticalScrollBar()
            at_bottom = bar.value() >= bar.maximum() - 4
            cursor = self.log_widget.textCursor()
            cursor.movePosition(QTextCursor.End)
            cursor.insertText(text)
            # Only follow the tail if the user was already at the tail.
            # `ensureCursorVisible` forces a relayout, and doing it while
            # someone is scrolled up also yanks the view away from them.
            if at_bottom:
                self.log_widget.setTextCursor(cursor)
                bar.setValue(bar.maximum())
        except RuntimeError:
            self.log_widget = None

    def _on_step_finished(self, success: bool) -> None:
        """Callback when the worker thread finishes."""
        # Drain what the step printed last before detaching the stream, or the
        # tail of the log -- which is where the summary lines are -- is lost.
        try:
            self._log_timer.stop()
            self._drain_log()
        except Exception:
            pass

        # Restore Stdout immediately
        sys.stdout = self.original_stdout
        sys.stderr = self.original_stderr
        
        if self.worker is not None:
            self.worker.deleteLater()
            self.worker = None
        
        try:
            self._set_ui_busy(False)
        except RuntimeError:
            return
        
        step_index = self.current_step["value"]
        logical_step = self.processing_steps[step_index]
        step_display = self.step_display_names.get(
            logical_step, f"Step {step_index + 1}"
        )

        if success:
            try:
                if self.log_widget:
                    self.log_widget.append(f"\n--- {step_display} COMPLETED ---")
            except RuntimeError:
                pass
            
            # Visualization Phase (Main Thread)
            try: 
                self.strategy.load_checkpoint_data(self.viewer, step_index + 1)
            except Exception as e:
                err_msg = f"\n!!! Visualization Failed !!!\n{str(e)}"
                try:
                    if self.log_widget:
                        self.log_widget.append(err_msg)
                except RuntimeError:
                    pass
                print(f"Viz Error: {e}")
                traceback.print_exc()

            self.strategy.save_config(self.config)
            
            if logical_step == "execute_interaction_analysis":
                try:
                    QMessageBox.information(
                        None, "Analysis Complete",
                        "Interaction analysis finished.\n"
                        "You can select another channel to compare against."
                    )
                except Exception:
                    pass
            else:
                self.current_step["value"] += 1
                # Pass-through steps (their artifact was just written by this
                # one) are shown and stepped over rather than waiting to be
                # processed.
                skipped = set(self.strategy.skipped_steps())
                while (self.current_step["value"] < self.num_steps
                       and self.current_step["value"] in skipped):
                    try:
                        self.strategy.load_checkpoint_data(
                            self.viewer, self.current_step["value"] + 1)
                    except Exception:
                        log.exception("Could not show a skipped step's result")
                    self.current_step["value"] += 1
                if self.current_step["value"] < self.num_steps:
                    next_step = self.processing_steps[self.current_step["value"]]
                    self.create_step_widgets(next_step)
                else:
                    self.clear_current_widgets()
                    try:
                        QMessageBox.information(None, "Complete", "All steps finished.")
                    except Exception:
                        pass
        else:
            try:
                if self.log_widget:
                    self.log_widget.append(f"\n!!! {step_display} FAILED !!!")
                QMessageBox.warning(None, "Step Failed", "Check log for details.")
            except Exception:
                pass
        
        self.process_finished.emit()

    def _set_ui_busy(self, is_busy: bool) -> None:
        """Disables/Enables parameter widgets during processing."""
        if not self.current_widgets:
            return
        
        for dock in list(self.current_widgets.keys()):
            try:
                if dock.widget():
                    dock.widget().setEnabled(not is_busy)
            except RuntimeError:
                continue

    def clear_current_widgets(self) -> None:
        """Removes current parameter widgets from the viewer."""
        for dock in list(self.current_widgets.keys()):
            try:
                self.viewer.window.remove_dock_widget(dock)
            except Exception:
                pass
        self.current_widgets.clear()
        # No step is on screen now, so there is no baseline to compare against.
        # (create_step_widgets calls this first, then sets a fresh baseline; the
        # end-of-processing path calls it alone, and this keeps dirty == False.)
        self._active_config_key = None
        self._active_baseline = {}

    # --- Widget Creation ---

    def _reference_config(self) -> Dict[str, Any]:
        """The built-in reference config, loaded once per session.

        Cached because `_param_applies` is called for every parameter of every
        step and this reads a file from disk.
        """
        if getattr(self, "_ref_cache", None) is None:
            try:
                from .config_library import MODE, builtin_reference
                self._ref_cache = builtin_reference(MODE) or {}
            except Exception as exc:
                print(f"[gui] reference config unavailable: {exc}")
                self._ref_cache = {}
        return self._ref_cache

    def _reference_param(self, config_key: str, pname: str):
        """A parameter's DEFINITION from the built-in reference, or None.

        Definitions belong to the reference and values to the project. A
        project's config is a snapshot of the reference as it stood when the
        project was set up, so anything added since is absent from it -- and
        `_ensure_config_canonical` only reconciles when something is
        processed, deliberately, so viewing an old run stays frictionless.
        That leaves the reference as the only place to ask whether a parameter
        exists at all.
        """
        ref = self._reference_config()
        block = (ref.get(config_key) or {}).get("parameters") or {}
        pconf = block.get(pname)
        return pconf if isinstance(pconf, dict) else None

    def _param_defined(self, config_key: str, pname: str,
                       parameters: Any = None) -> bool:
        """Whether this parameter exists in the project's config or the reference."""
        if isinstance(parameters, dict) and isinstance(parameters.get(pname), dict):
            return True
        return self._reference_param(config_key, pname) is not None

    def _param_applies(self, config_key: str, pname: str, pconf: Any) -> bool:
        """Whether a parameter is meaningful at this image's rank.

        Rank comes from the ARRAY, not the config's mode or dimension block:
        the array is what the step will actually be handed.

        The `ndim` annotation is looked up in the PROJECT's config first and
        then in the built-in reference. The reference matters because that is
        where the annotation lives: a saved project's config was written before
        `ndim` existed, so consulting only `pconf` meant every existing project
        still showed the control -- the annotation was on disk with nothing able
        to see it. Definitions belong to the reference and values to the
        project, and this is the one piece of definition read at render time.

        A parameter annotated in neither applies at every rank, so this stays
        opt-in and an un-annotated parameter behaves exactly as before.
        """
        want = pconf.get("ndim") if isinstance(pconf, dict) else None
        if want is None:
            ref = self._reference_config()
            ref_block = (ref.get(config_key) or {}).get("parameters") or {}
            ref_pconf = ref_block.get(pname)
            if isinstance(ref_pconf, dict):
                want = ref_pconf.get("ndim")
        if want is None:
            return True
        try:
            return int(want) == int(getattr(self.image_stack, "ndim", 0))
        except (TypeError, ValueError):
            return True     # unreadable annotation: show it rather than hide it

    def _add_soma_source_widget(self, layout, config_key: str,
                                parameters: dict) -> bool:
        """Add the soma-source controls. True if a source is currently set.

        Two dropdowns: which channel, and which of that channel's label images
        to seed from. Both are lists of real candidates rather than free text,
        because the only valid answers are combinations that exist on disk, and
        naming one that does not would produce a run that fails at step 3 with
        nothing to show for the wait.

        The second dropdown is offered only when a channel is chosen, and lists
        only the kinds THAT channel has. A channel that reached soma extraction
        but not cell separation can seed from its cores and not from its cells;
        showing both and failing later would be the same trap as free text.

        Failing to build the controls leaves the parameters unset and every
        normal parameter visible, so a project whose layout this cannot read
        behaves exactly as it did before.
        """
        from PyQt5.QtWidgets import QComboBox, QLabel  # type: ignore

        from .soma_source import (DEFAULT_SOURCE_KIND, SOURCE_KINDS,
                                  kind_label, normalise_kind)

        pconf = parameters.get("soma_source_channel")
        if not isinstance(pconf, dict):
            pconf = self._reference_param(config_key, "soma_source_channel") or {}
        current = str(pconf.get("value") or "").strip()

        aconf = parameters.get("soma_source_artifact")
        if not isinstance(aconf, dict):
            aconf = self._reference_param(config_key, "soma_source_artifact") or {}
        current_kind = normalise_kind(aconf.get("value"))

        try:
            from .soma_source import candidate_channels
            available = dict(candidate_channels(self.processed_dir))
        except Exception as exc:
            print(f"[gui] could not list soma source channels: {exc}")
            available = {}
        candidates = sorted(available)

        if not candidates and not current:
            return False

        label = QLabel(str(pconf.get("label") or "Take somas from"))
        label.setStyleSheet("font-weight: bold;")
        layout.addWidget(label)

        box = QComboBox()
        box.addItem("Find somas in this channel", "")
        for name in candidates:
            box.addItem(name, name)
        # A channel recorded in the config but no longer offering results is
        # kept in the list and selected, so the run's provenance stays visible
        # instead of silently reverting to local extraction.
        if current and current not in available:
            box.addItem(f"{current}  (no results found)", current)
        index = box.findData(current)
        box.setCurrentIndex(index if index >= 0 else 0)
        layout.addWidget(box)

        # ---- which of that channel's label images ------------------------- #
        kind_box = None
        if current:
            kinds = available.get(current) or {}
            kind_label_widget = QLabel(str(aconf.get("label") or "Seed from"))
            kind_label_widget.setStyleSheet("font-weight: bold;")
            layout.addWidget(kind_label_widget)

            kind_box = QComboBox()
            # SOURCE_KINDS order, not the dict's, so the list reads the same
            # way every time regardless of what happens to be on disk.
            for kind in SOURCE_KINDS:
                if kind in kinds:
                    kind_box.addItem(kind_label(kind), kind)
            if not kind_box.count():
                # The channel is recorded but its results are gone. Keep the
                # configured choice visible rather than dropping to a default
                # that would quietly change what the run does.
                kind_box.addItem(f"{kind_label(current_kind)}  "
                                 "(no results found)", current_kind)
            elif current_kind not in kinds:
                # It has results, but not the kind this config asks for. Said
                # out loud: silently selecting the other kind would change the
                # seeds without changing the config.
                kind_box.addItem(f"{kind_label(current_kind)}  "
                                 "(not available in that channel)",
                                 current_kind)
            kind_index = kind_box.findData(current_kind)
            kind_box.setCurrentIndex(kind_index if kind_index >= 0 else 0)
            layout.addWidget(kind_box)

        chosen_kind = (kind_box.currentData() if kind_box is not None
                       else DEFAULT_SOURCE_KIND) or DEFAULT_SOURCE_KIND
        if current:
            note_text = (
                f"Seeds come from {current}'s "
                f"{kind_label(chosen_kind).lower()} for this same image, "
                "keeping only those inside this channel's cells. The "
                "parameters below are unused while a channel is chosen."
            )
        elif candidates:
            note_text = (
                "Cell bodies come from the chosen channel's segmentation of "
                "this same image, keeping only those inside this channel's "
                "cells. The parameters below are unused while a channel is "
                "chosen."
            )
        else:
            note_text = ("No other channel has reached soma extraction for "
                         "this image yet.")
        note = QLabel(note_text)
        note.setWordWrap(True)
        note.setStyleSheet("color: #666; font-style: italic;")
        layout.addWidget(note)

        def _changed(_index: int, key=config_key) -> None:
            self.parameter_changed(key, "soma_source_channel",
                                   box.currentData() or "")
            # Rebuild so the parameters below appear or disappear with the
            # choice, matching how the absolute-threshold switch behaves. It
            # also rebuilds the kind dropdown against the new channel's
            # available artifacts.
            self._rebuild_step_widgets_later()

        def _kind_changed(_index: int, key=config_key) -> None:
            self.parameter_changed(
                key, "soma_source_artifact",
                kind_box.currentData() or DEFAULT_SOURCE_KIND)
            # Rebuilt for the note line, which names the chosen artifact.
            self._rebuild_step_widgets_later()

        box.currentIndexChanged.connect(_changed)
        if kind_box is not None:
            kind_box.currentIndexChanged.connect(_kind_changed)
        return bool(current)

    #: Step 3 parameters that elongated soma mode does not read. Hidden while it
    #: is selected, for the same reason parameters are hidden when seeding from
    #: another channel: an editable control that cannot affect the result
    #: invites tuning it.
    _ELONGATED_HIDDEN = (
        "min_fragment_size",
        "ratios_to_process", "intensity_percentiles_to_process",
        "intensity_smooth_um", "intensity_weight",
        "min_physical_peak_separation", "absolute_min_thickness_um",
        "absolute_max_thickness_um", "max_allowed_core_aspect_ratio",
    )

    #: Step 4 parameters the elongated track reads. In that track they are the
    #: only ones shown (the watershed's are inert there); in the watershed
    #: track they are hidden, for the same reason as `_ELONGATED_HIDDEN`.
    _ELONGATED_SPLIT_PARAMS = (
        "elongated_assign_probability", "elongated_grow_probability",
        "elongated_none_percentile",
    )

    def _split_step_track(self, config_key: str) -> Optional[str]:
        """For the cell-separation step, the track step 3's soma shape selects
        ('elongated' or 'watershed'); None for every other step.

        Read from the live config, with the reference as fallback, like the
        soma-shape dropdown -- the strategy's own copy is only re-synced
        before a step runs, so it can lag behind a change made in step 3."""
        strat = getattr(self, "strategy", None)
        if strat is None or not hasattr(strat, "_soma_shape"):
            return None
        try:
            if config_key != strat.get_config_key("execute_cell_separation"):
                return None
            key = strat.get_config_key("execute_soma_extraction")
        except Exception:
            return None
        pconf = ((self.config.get(key) or {}).get("parameters") or {}).get("soma_shape")
        if not isinstance(pconf, dict):
            pconf = self._reference_param(key, "soma_shape") or {}
        value = pconf.get("value") if isinstance(pconf, dict) else pconf
        return "elongated" if str(value or "compact") == "elongated" else "watershed"

    def _add_soma_shape_widget(self, layout, config_key: str,
                               parameters: Dict[str, Any]) -> str:
        """The soma-shape dropdown. Returns the selected shape.

        Built like the soma-source dropdown: the definition may exist only in
        the reference (a project set up before the parameter existed), in
        which case the control shows the neutral default, 'compact'.
        """
        from PyQt5.QtWidgets import QComboBox, QLabel  # type: ignore

        pconf = parameters.get("soma_shape")
        if not isinstance(pconf, dict):
            pconf = self._reference_param(config_key, "soma_shape") or {}
        options = [str(o) for o in (pconf.get("options") or ["compact", "elongated"])]
        current = str(pconf.get("value") or "compact")
        if current not in options:
            options.append(current)

        label = QLabel(str(pconf.get("label") or "Soma shape"))
        label.setStyleSheet("font-weight: bold;")
        layout.addWidget(label)
        box = QComboBox()
        for o in options:
            box.addItem(o, o)
        box.setCurrentIndex(max(0, box.findData(current)))
        if pconf.get("description"):
            box.setToolTip(str(pconf["description"]))
        layout.addWidget(box)

        def _changed(_index: int, key=config_key) -> None:
            self.parameter_changed(key, "soma_shape", box.currentData() or "compact")
            self._rebuild_step_widgets_later()

        box.currentIndexChanged.connect(_changed)
        return current

    def _rebuild_step_widgets_later(self) -> None:
        """Rebuild the parameter panel on the next event-loop turn.

        For controls whose change alters which parameters are shown. Rebuilding
        removes the dock holding the control, so doing it inside the control's
        own signal deletes the sender mid-emission and Qt segfaults on return.
        Deferred for the same reason as the absolute-threshold switch."""
        QTimer.singleShot(0, lambda: self.current_step_method and
                          self.create_step_widgets(self.current_step_method))

    def create_step_widgets(self, step_method_name: str) -> None:
        """Generates parameter widgets for the given step."""
        # Temporarily lock the window size to prevent macOS from shrinking 
        # the window when the old parameter dock is removed.
        #
        # Two guards, because this lock could otherwise make an oversized
        # window permanent (buttons below the screen edge that resizing cannot
        # reach): the lock is capped at the screen's available size, and a
        # rebuild that starts while another's lock is still pending keeps the
        # ORIGINAL minimum rather than saving the lock as the value to restore.
        try:
            qt_win = self.viewer.window._qt_window
            if getattr(self, "_saved_min_size", None) is None:
                self._saved_min_size = qt_win.minimumSize()
            lock = qt_win.size()
            screen = qt_win.screen()
            if screen is not None:
                avail = screen.availableGeometry().size()
                chrome = max(0, qt_win.frameGeometry().height() - qt_win.height())
                avail.setHeight(max(0, avail.height() - chrome))
                lock = lock.boundedTo(avail)
            qt_win.setMinimumSize(lock)
        except Exception:
            qt_win = None

        self.clear_current_widgets()
        self.parameter_values = {}
        self.current_step_method = step_method_name # Store for dynamic refresh
        
        config_key = self.strategy.get_config_key(step_method_name)
        step_display = self.step_display_names.get(step_method_name, step_method_name)

        # Record the values these widgets are built from. Because edits are never
        # allowed to survive navigation (see go_back), this baseline is always the
        # last-committed state of the step, so "live vs baseline" is a reliable
        # dirty check.
        self._active_config_key = config_key
        self._active_baseline = self._params_snapshot(config_key)
        
        # Special Case: Interaction Analysis
        if step_method_name == "execute_interaction_analysis":
            self.create_interaction_widgets(step_display, config_key)
            return

        # Generic Case: Params from Config
        step_config = self.config.get(config_key, {})
        parameters = step_config.get("parameters", {}) if isinstance(step_config, dict) else {}

        scroll_w = QWidget()
        scroll_l = QVBoxLayout(scroll_w)
        lbl = QLabel(f"Parameters: {step_display}")
        lbl.setStyleSheet("font-weight: bold;")
        scroll_l.addWidget(lbl)

        # Somas can be taken from another channel instead of found in this
        # one's signal. The control is a dropdown of channels whose MATCHING
        # segment -- this same full image, or this same region -- has reached
        # soma extraction, because a channel that has not been processed
        # cannot seed one that is being processed now.
        # VALUES come from the config, not from whichever widgets are rendered.
        # `get_current_values()` is what a step is handed, and it used to be
        # populated inside the render loop -- so every display filter below
        # silently removed a parameter from the run. Hiding the soma parameters
        # while seeding from another channel made step 3 fail with
        # "required parameter 'min_fragment_size' is missing from the step
        # config", and the rank filter has the same latent flaw for any hidden
        # parameter a step requires. Showing and supplying are separate
        # decisions; only the first is made below.
        if isinstance(parameters, dict):
            for _pname, _pconf in parameters.items():
                if isinstance(_pconf, dict):
                    self.parameter_values[_pname] = _pconf.get("value")

        #
        # Whether the control belongs here is answered by the REFERENCE as well
        # as the project's own config. A definition lives in the reference and a
        # value in the project, so a project set up before this parameter
        # existed has no trace of it -- and its config is only reconciled when
        # something is processed, which is far too late for a control that
        # decides how step 3 runs. Same shape as the `ndim` annotation, which
        # had to be read from the reference for the same reason.
        seeded_externally = False
        if self._param_defined(config_key, "soma_source_channel", parameters):
            seeded_externally = self._add_soma_source_widget(
                scroll_l, config_key, parameters)
        # Soma shape only matters when this channel finds its own somas.
        soma_shape = "compact"
        if (not seeded_externally
                and self._param_defined(config_key, "soma_shape", parameters)):
            soma_shape = self._add_soma_shape_widget(
                scroll_l, config_key, parameters)

        split_track = self._split_step_track(config_key)

        if isinstance(parameters, dict):
            # Check if Absolute mode is enabled
            is_absolute = False
            if "use_absolute_thresholds" in parameters:
                is_absolute = bool(parameters["use_absolute_thresholds"].get("value", False))

            for pname, pconf in parameters.items():
                # The two dropdowns above are these parameters' controls.
                # soma_source_artifact has to be skipped unconditionally, not
                # only when seeded_externally: with no channel chosen the
                # dropdown is not built, and falling through would render the
                # raw key as an editable text box.
                if pname in ("soma_source_channel", "soma_source_artifact",
                             "soma_shape"):
                    continue
                # Seeding from another channel makes every soma-finding
                # parameter here unused: nothing in this step reads them. They
                # are hidden rather than left editable and inert, for the same
                # reason rank-inapplicable parameters are -- an editable
                # control that cannot affect the result invites tuning it.
                if seeded_externally:
                    continue
                if soma_shape == "none":
                    continue  # no parameter of this step applies
                if soma_shape == "elongated" and pname in self._ELONGATED_HIDDEN:
                    continue
                if split_track is not None and (
                        (pname in self._ELONGATED_SPLIT_PARAMS) != (split_track == "elongated")):
                    continue
                # Mutually exclusive parameter filtering
                if pname in["scale_profiles", "scale_profiles_percentile"] and is_absolute:
                    continue
                if pname == "scale_profiles_absolute" and not is_absolute:
                    continue
                # Rank filtering: a parameter declaring `ndim:` in the config is
                # shown only at that rank. There is one default config for both
                # ranks, so it necessarily contains parameters that mean nothing
                # at the other one -- Z-anisotropy erosion on a single plane, for
                # example. They stay IN the file (the 3D path still needs their
                # values, and convention 7 keeps rank-varying settings in the
                # YAML where they are visible) but showing them invites tuning a
                # control that cannot affect the result.
                if not self._param_applies(config_key, pname, pconf):
                    continue

                try:
                    cb = lambda val, k=config_key, p=pname: self.parameter_changed(k, p, val)
                    w = create_parameter_widget(pname, pconf, cb)
                    if w: 
                        scroll_l.addWidget(w.native)
                        self.parameter_values[pname] = pconf.get('value')
                except Exception:
                    pass

        self._dock_widget(scroll_w, step_display)
        
        # Release the minimum size lock on the next event loop tick
        if qt_win:
            QTimer.singleShot(0, lambda: self._release_min_size(qt_win))

    def _release_min_size(self, qt_win) -> None:
        """Undo create_step_widgets' size lock, once, restoring the original."""
        saved = getattr(self, "_saved_min_size", None)
        if saved is None:
            return
        self._saved_min_size = None
        try:
            qt_win.setMinimumSize(saved)
        except Exception:
            pass

    def create_interaction_widgets(self, step_display: str, config_key: str) -> None:
        """Creates specialized widgets for the Interaction Analysis step."""
        scroll_w = QWidget()
        layout = QVBoxLayout(scroll_w)
        
        lbl = QLabel(f"{step_display}")
        lbl.setStyleSheet("font-weight: bold; font-size: 14px;")
        layout.addWidget(lbl)
        
        desc = QLabel(
            "Select a processed project folder for another channel (e.g. Plaques/Vessels)."
        )
        desc.setWordWrap(True)
        layout.addWidget(desc)

        # File Selection Button
        self.btn_select_ref = QPushButton("Analyze with Other Channels...")
        self.btn_select_ref.setStyleSheet("padding: 8px; font-weight: bold;")
        self.btn_select_ref.clicked.connect(self.select_reference_channel)
        layout.addWidget(self.btn_select_ref)
        
        self.lbl_ref_path = QLabel("No reference selected")
        self.lbl_ref_path.setStyleSheet("color: #666; font-style: italic; margin-bottom: 10px;")
        self.lbl_ref_path.setWordWrap(True)
        layout.addWidget(self.lbl_ref_path)

        # Other parameters (bools)
        step_config = self.config.get(config_key, {})
        parameters = step_config.get("parameters", {})
        
        if isinstance(parameters, dict):
            for pname, pconf in parameters.items():
                if pname == "target_channel_folder":
                    continue
                try:
                    cb = lambda val, k=config_key, p=pname: self.parameter_changed(k, p, val)
                    w = create_parameter_widget(pname, pconf, cb)
                    if w: 
                        layout.addWidget(w.native)
                        self.parameter_values[pname] = pconf.get('value')
                except Exception:
                    pass

        self._dock_widget(scroll_w, step_display)

    def select_reference_channel(self) -> None:
        """Opens dialog to select reference project folder."""
        start_dir = os.path.dirname(self.inputdir)
        folder = QFileDialog.getExistingDirectory(
            None, "Select Reference Channel Project", start_dir
        )
        
        if folder:
            self.parameter_values['target_channel_folder'] = folder
            display_name = os.path.basename(folder)
            self.lbl_ref_path.setText(f"Selected: {display_name}")
            self.lbl_ref_path.setStyleSheet("color: #2E8B57; font-weight: bold;")

    def _dock_widget(self, widget: QWidget, name: str) -> None:
        """Docks the given widget into the Napari window."""
        # Keep the parameter panel at its natural height and scroll when the
        # dock is short, instead of compressing the controls. SetMinimumSize
        # ties the content's minimum to its contents so the scroll area shows a
        # scrollbar rather than squishing; the trailing stretch soaks up extra
        # space when the dock is tall so the widgets don't splay out either.
        lay = widget.layout()
        if isinstance(lay, QVBoxLayout):
            lay.addStretch(1)
            lay.setSizeConstraint(QLayout.SetMinimumSize)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(widget)

        # A small MINIMUM, and a preferred INITIAL width applied afterwards.
        #
        # This used to set the minimum to the widest content, up to 720px. A
        # minimum is a floor the user cannot get below, so a step with a
        # multi-column table permanently claimed a fifth of the window and the
        # image canvas could not be given it back however the splitter was
        # dragged. The content's own minimum hint made it worse by including
        # the table's summed header widths.
        #
        # What was wanted was "open at a sensible width", which is
        # `resizeDocks`, not a minimum. The panel now opens wide enough to read
        # and can be dragged down to `_DOCK_MIN_WIDTH` afterwards.
        scroll.setMinimumWidth(_DOCK_MIN_WIDTH)
        dock = self.viewer.window.add_dock_widget(
            scroll, area="right", name=f"Step: {name}"
        )
        try:
            want = max(widget.sizeHint().width() + 36, _DOCK_MIN_WIDTH)
            want = min(want, _DOCK_PREFERRED_MAX_WIDTH)
            main = getattr(self.viewer.window, "_qt_window", None)
            if main is not None:
                main.resizeDocks([dock], [int(want)], Qt.Horizontal)
        except Exception:
            # Private napari attribute: if it moves, the dock simply opens at
            # Qt's default width instead, which is a cosmetic loss only.
            pass
        self.current_widgets[dock] = scroll

    def parameter_changed(
        self, config_key: str, param_name: str, value: Any
    ) -> None:
        """Updates internal config when UI widgets change."""
        try:
            # A parameter added to the reference after this project was set up
            # is not in its config, and the assignment below would raise into
            # the bare `except` -- the control would look live and change
            # nothing. Seed the definition from the reference first. An empty
            # default means the previous behaviour, so seeding decides nothing.
            block = (self.config.setdefault(config_key, {})
                     .setdefault("parameters", {}))
            if not isinstance(block.get(param_name), dict):
                seed = self._reference_param(config_key, param_name)
                block[param_name] = dict(seed) if seed else {"value": value}
            self.config[config_key]["parameters"][param_name]["value"] = value
            self.parameter_values[param_name] = value

            # If the threshold mode toggle was flipped, trigger a deferred redraw 
            # to swap the tables without crashing the PyQT event loop
            if param_name == "use_absolute_thresholds":
                QTimer.singleShot(0, lambda: self.create_step_widgets(self.current_step_method))
        except Exception:
            pass
        # Let the navigation controls re-evaluate (this step may now be "dirty").
        self.params_edited.emit()

    def get_current_values(self) -> Dict[str, Any]:
        """Returns the current state of parameters."""
        return self.parameter_values.copy()