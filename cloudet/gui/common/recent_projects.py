"""Remember projects opened by the user in the window's local settings."""

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path

from . import docks

_RECENT_KEY = "recentProjects"
_RECENT_LIMIT = 10  # Entries shown on the welcome screen and in the Project menu.


@dataclass(frozen=True)
class RecentProject:
    """A folder and the last time it was successfully opened."""

    folder: Path
    opened: datetime

    @property
    def available(self):
        """Whether the folder currently exists, including on a removable disk."""
        return self.folder.is_dir()


class RecentProjects:
    """Read and update the same list from the welcome window and Project menu."""

    def entries(self):
        """Return the newest entries first, retaining folders that are unavailable."""
        stored = docks.layout_settings().value(_RECENT_KEY, "[]", type=str)
        try:
            rows = json.loads(stored)
        except ValueError:
            return ()
        if not isinstance(rows, list):
            return ()
        entries = []
        for row in rows[:_RECENT_LIMIT]:
            try:
                folder = Path(row["folder"])
                opened = datetime.fromisoformat(row["opened"])
            except (KeyError, TypeError, ValueError):
                continue
            if folder.is_absolute():
                entries.append(RecentProject(folder, opened))
        return tuple(entries)

    def record(self, folder):
        """Move the successfully opened folder to the front."""
        folder = Path(folder).resolve()
        prior = [entry for entry in self.entries() if entry.folder != folder]
        self._write([RecentProject(folder, datetime.now(timezone.utc)), *prior])

    def remove(self, folder):
        """Forget a recent entry while leaving its folder untouched."""
        self._write([entry for entry in self.entries() if entry.folder != folder])

    @staticmethod
    def _write(entries):
        data = [{"folder": str(entry.folder), "opened": entry.opened.isoformat()} for entry in entries[:_RECENT_LIMIT]]
        docks.layout_settings().setValue(_RECENT_KEY, json.dumps(data))


def populate_recent_menu(menu, recent, open_project):
    """Show the same recent projects in the menu each time it opens."""
    menu.clear()
    entries = recent.entries()
    if not entries:
        menu.addAction("No recent projects").setEnabled(False)
    names = [entry.folder.name or str(entry.folder) for entry in entries]
    counts = Counter(names)
    labels = [f"{name} ({entry.folder.parent.name or entry.folder.parent})" if counts[name] > 1 else name
              for entry, name in zip(entries, names)]
    label_counts = Counter(labels)
    for entry, label in zip(entries, labels):
        available = entry.available
        if label_counts[label] > 1:
            label = str(entry.folder)
        action = menu.addAction(label if available else f"{label} · folder not found")
        action.setToolTip(str(entry.folder) if available else f"{entry.folder} · folder not found")
        action.triggered.connect(lambda _checked=False, folder=entry.folder: open_project(folder))
