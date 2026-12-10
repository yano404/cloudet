"""Prepare missing Review blocks without requiring permission to read a face."""

from errno import ENOSPC

from cloudet.data.block_cache import build_blocks, load_blocks
from cloudet.data.files import ProjectWriteBusy


class ReviewBlocks:
    """Try to prepare missing blocks and collect one status message per Review."""

    def __init__(self, writable, cancelled=None):
        self._writable = writable
        self._cancelled = cancelled or (lambda: False)
        self._unavailable = {}

    def prepare(self, root, scan, path):
        """Build with the same source coordinates and index format as overlap calculation."""
        if not self._writable:
            self._unavailable.setdefault("project is read-only", []).append(scan)
            return None
        try:
            blocks = load_blocks(root, scan, path, exact=True)
            if blocks is None:
                blocks = build_blocks(root, scan, path, should_stop=self._cancelled, reuse_source_read=True)
            if blocks is not None or self._cancelled():
                return blocks
            reason = "another operation is building blocks"
        except ProjectWriteBusy:
            reason = "another operation is writing the project"
        except OSError as error:
            reason = "not enough free space" if error.errno == ENOSPC else str(error)
        except ValueError as error:
            reason = str(error)
        self._unavailable.setdefault(reason, []).append(scan)
        return None

    def notice(self) -> str:
        """Explain which scans fell back to reading their point files."""
        if not self._unavailable:
            return ""
        details = "; ".join(f"{', '.join(scans)} ({reason})" for reason, scans in self._unavailable.items())
        return f" Read point files without blocks for {details}."
