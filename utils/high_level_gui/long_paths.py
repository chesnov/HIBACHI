"""
long_paths: Windows extended-length paths for the app's results folders.

Windows refuses most file operations on a path longer than 260 characters
(MAX_PATH) and reports it as "The system cannot find the path specified"
(WinError 3), unless long paths are enabled machine-wide. HIBACHI's results
folders repeat the sample name (``<sample>/<sample>_processed_<mode>``), and
samples from multi-image files (LIF, slides) carry long names, so a project in
an ordinary folder can cross the limit: a user's step 1 failed creating
``.../<72-char name>/<95-char name>_processed_fluorescence/temp_artifacts/...``
at 263 characters.

The fix is applied where results folders are made, not where projects are
recorded: `config_migration.find_processed_dir` returns the extended form, so
every artifact and temporary folder built inside a results folder inherits it,
while project files keep their ordinary, portable paths.

  * `extended(path)`: on Windows the ``\\\\?\\C:\\...`` (or ``\\\\?\\UNC\\...``)
    form, which Windows' file APIs accept up to ~32,767 characters; unchanged
    elsewhere and for paths already extended.
  * `plain(path)`: the ordinary form again, for the shell, Explorer and Qt,
    which do not reliably accept extended paths.
  * `glob_in(folder, pattern)`: glob that matches only below ``folder``. The
    extended prefix contains ``?``, a glob wildcard, so a pattern built by
    joining an extended folder with a wildcard must not be handed to
    ``glob.glob`` whole.

The prefix is only valid on absolute, normalised paths: ``extended`` makes the
path absolute and normalises it (no ``/``, ``.`` or ``..`` left) before adding
it.
"""

from __future__ import annotations

import glob as _glob
import ntpath
import os
from typing import List

_PREFIX = "\\\\?\\"
_UNC_PREFIX = "\\\\?\\UNC\\"


def _is_windows() -> bool:
    return os.name == "nt"


def _extend_nt(path: str, cwd: str = "") -> str:
    """The extended form of a Windows path (pure string logic, testable on
    any platform). ``cwd`` resolves a relative path."""
    if path.startswith(_PREFIX):
        return path
    if not ntpath.isabs(path):
        path = ntpath.join(cwd, path)
    path = ntpath.normpath(path)
    if path.startswith("\\\\"):
        return _UNC_PREFIX + path[2:]
    return _PREFIX + path


def _plain_nt(path: str) -> str:
    if path.startswith(_UNC_PREFIX):
        return "\\\\" + path[len(_UNC_PREFIX):]
    if path.startswith(_PREFIX):
        return path[len(_PREFIX):]
    return path


def extended(path: str) -> str:
    """``path`` in Windows extended-length form; unchanged off Windows, for
    empty values, and for paths already extended."""
    if not path or not _is_windows():
        return path
    return _extend_nt(os.fspath(path), os.getcwd())


def plain(path: str) -> str:
    """``path`` without the extended-length prefix (for the shell, Explorer
    and Qt); unchanged off Windows."""
    if not path or not _is_windows():
        return path
    return _plain_nt(os.fspath(path))


def zarr_store(path: str, read_only: bool = False):
    """What to give zarr / dask for the zarr folder at ``path``.

    zarr 3 turns a path STRING into an fsspec store, which rewrites
    ``\\\\?\\C:\\...`` as ``//?/C:/...``; an extended-length path is only valid with
    backslashes, so the store then cannot find (or silently misplaces) its
    files. For an extended path this returns zarr's own LocalStore on a Windows
    pathlib path, which keeps it intact. Anything else is returned unchanged,
    so behaviour off Windows, and for ordinary paths, is exactly as before.
    """
    if not path or not (_is_windows() and os.fspath(path).startswith(_PREFIX)):
        return path
    from pathlib import Path
    from zarr.storage import LocalStore
    return LocalStore(Path(os.fspath(path)), read_only=read_only)


def glob_in(folder: str, pattern: str) -> List[str]:
    """Paths below ``folder`` matching ``pattern`` (which may contain path
    separators, e.g. ``"*/name"``), joined onto ``folder`` as given. Matching
    happens only below ``folder``, so an extended prefix is never read as a
    wildcard."""
    try:
        names = _glob.glob(pattern, root_dir=folder)
    except (FileNotFoundError, NotADirectoryError):
        return []
    return [os.path.join(folder, n) for n in names]