"""Files the operating system leaves in folders, and listing folders without them.

A project can live on a disk shared between machines (an external SSD
formatted exFAT, a network share). There the operating systems add files of
their own next to cloudet's:

- macOS writes an AppleDouble file ``._<name>`` beside every file whose
  extended attributes the file system cannot hold (``._scan_5.ply`` is
  4 KB of metadata, not a cloud), and ``.DS_Store`` in folders it shows;
- Windows writes ``Thumbs.db`` / ``desktop.ini``, and folders such as
  ``$RECYCLE.BIN`` and ``System Volume Information`` at a volume's root.

Cloudet never reads, copies or counts them: every place that lists a folder
goes through :func:`list_dir` / :func:`glob_files` (or checks
:func:`is_os_junk`).
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Iterator
from pathlib import Path

__all__ = ["is_os_junk", "list_dir", "glob_files", "copy_tree", "OS_JUNK_NAMES"]

# Compared in lower case: Windows names are case-insensitive.
OS_JUNK_NAMES = frozenset(
    n.lower()
    for n in (
        ".DS_Store",
        ".localized",
        ".Spotlight-V100",
        ".Trashes",
        ".fseventsd",
        ".TemporaryItems",
        ".DocumentRevisions-V100",
        ".apdisk",
        "Icon\r",
        "Thumbs.db",
        "ehthumbs.db",
        "desktop.ini",
        "$RECYCLE.BIN",
        "System Volume Information",
    )
)


def is_os_junk(path: str | Path) -> bool:
    """True for a file or folder the operating system made (by its name)."""
    name = Path(path).name
    return name.startswith("._") or name.lower() in OS_JUNK_NAMES


def list_dir(folder: str | Path) -> list[Path]:
    """The entries of ``folder`` without the operating system's, sorted by name."""
    return sorted(p for p in Path(folder).iterdir() if not is_os_junk(p))


def glob_files(folder: str | Path, pattern: str) -> Iterator[Path]:
    """``Path(folder).glob(pattern)`` without the operating system's entries."""
    return (p for p in Path(folder).glob(pattern) if not is_os_junk(p))


def copy_tree(src: str | Path, dst: str | Path, *, copy_function: Callable = shutil.copy2,
              dirs_exist_ok: bool = False) -> Path:
    """``shutil.copytree`` without the operating system's entries (at any depth)."""
    return Path(shutil.copytree(  # os-junk-ok
        src, dst, copy_function=copy_function, dirs_exist_ok=dirs_exist_ok,
        ignore=lambda _d, names: [n for n in names if is_os_junk(n)],
    ))
