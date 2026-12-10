"""Isolate the former background cache queue for its two worker tests."""

from pathlib import Path

from PySide6.QtCore import Signal

from cloudet.gui.common.workers import Worker


class _BlocksWorker(Worker):
    """Build one scan's block cache off the UI thread (the one worker of this kind); always reports once."""

    built = Signal(object, str)  # job (root, scan, path), error text ("" when built, "stopped")

    def __init__(self, job, parent=None):
        super().__init__(parent)
        self.job = job
        self._stop = False

    def stop(self) -> None:
        """Asks the build to end after the chunk it is on (it leaves nothing behind)."""
        self._stop = True

    def run(self) -> None:
        from cloudet.data.block_cache import build_blocks

        root, scan, path = self.job
        try:
            done = build_blocks(root, scan, path, should_stop=lambda: self._stop)
            error = "" if done is not None else "stopped"
        except Exception as e:  # reported on the UI thread
            error = f"{type(e).__name__}: {e}"
        self.built.emit(self.job, error)


def _stat(path) -> tuple | None:
    try:
        st = Path(path).stat()
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return None


class ReviewBlockQueue:
    """Provide just the cache queue exercised by the tests."""

    def __init__(self, window):
        self.win = window
        self._root = None
        self._blocks_queue = []
        self._blocks_worker = None
        self._blocks_failed = {}

    def _check_project(self):
        root = self.win.project_root
        if root != self._root:
            self._root = root
            self._blocks_queue = []
            if self._blocks_worker is not None:
                self._blocks_worker.stop()

    def _queue_blocks(self, root: Path, scans) -> None:
        """Scans read through their whole cloud: build their block caches in the background, one at
        a time, so the next pick reads only the blocks it needs."""
        from cloudet.data.scans import scan_cloud_path

        for s in scans:
            try:
                job = (root, s, scan_cloud_path(root, s))
            except (KeyError, OSError):
                continue
            running = self._blocks_worker.job if self._blocks_worker is not None else None
            if job in self._blocks_failed and self._blocks_failed[job] == _stat(job[2]):
                continue  # it failed on this very cloud: not again until the cloud changes
            if job != running and job not in self._blocks_queue:
                self._blocks_queue.append(job)
        self._start_blocks()

    def _start_blocks(self) -> None:
        if self._blocks_worker is not None or not self._blocks_queue or self.win.closed:
            return
        job = self._blocks_queue.pop(0)
        worker = _BlocksWorker(job, parent=self.win)
        worker.built.connect(self._on_blocks_built)
        worker.finished.connect(worker.deleteLater)
        self._blocks_worker = worker
        self.win.status(f"{job[1]}: building its block cache in the background (picks read faster after) ...")
        worker.start()

    def _on_blocks_built(self, job, error: str) -> None:
        self._blocks_worker = None
        if error and error != "stopped":
            self._blocks_failed[job] = _stat(job[2])
            self.win.status(f"{job[1]}: block cache not built: {error}")
        elif not error:
            self.win.status(f"{job[1]}: block cache built")
        self._start_blocks()
