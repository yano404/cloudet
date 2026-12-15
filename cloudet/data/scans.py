"""``scans.json``: the list of point clouds (scans) that make up a project.

Each scan is one point-cloud file (PLY) acquired from one arm position. The
file is written by the app (or by :func:`scan_set_from_files`) and can also be
edited by hand; nothing else in the project needs to be authored manually.

Layout::

    <project>/
      scans.json

Format (version 1)::

    {
      "version": 1,
      "units": "mm",
      "scans": [
        {"id": "scan_1", "cloud": "ply/scan_1.ply", "label": "Position 1",
         "fixed": true},
        {"id": "scan_16", "cloud": "ply/scan_16.ply", "enabled": false}
      ]
    }

* ``id``: short stable identifier, unique within the project. Letters, digits,
  ``_``, ``.`` and ``-`` only (it is used to name files). Other files, e.g.
  ``registration/markers.json``, refer to scans by this id.
* ``cloud``: path of the point cloud, relative to the project directory
  (written with ``/``; a ``\\`` typed on Windows is read as a separator
  too), so a project and its clouds moved together keep working on any
  machine. An absolute path (``/...``, ``C:/...``, ``\\\\server\\...``) is
  accepted and never joined to the project.
* ``label``: free text (e.g. the arm position name in the survey software).
* ``fixed``: this scan defines the reference frame and is never moved.
* ``enabled``: ``false`` leaves the scan out of registration and display.

Coordinates of every scan are in the frame the file was exported in; the
registration result (``registration/transforms.json``) maps them into one
common frame. ``scans.json`` itself stores no transforms.
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from uuid import NAMESPACE_URL, uuid4, uuid5
from pathlib import Path, PurePath
from typing import Iterable, Sequence
from unicodedata import decimal

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.records import UnsupportedRecord
from cloudet.data.formats import SCANS, load_payload, store_payload

__all__ = [
    "SCANS_FILE",
    "SCANS_VERSION",
    "DevicePosition",
    "PositionMembership",
    "Scan",
    "ScanSet",
    "cloud_path_for_record",
    "is_valid_scan_id",
    "load_scans",
    "require_known_positions",
    "resolve_cloud_path",
    "save_scans",
    "scan_cloud_path",
    "scan_set_from_files",
    "scans_path",
]

SCANS_FILE = "scans.json"
SCANS_VERSION = 1

_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")
_LAST_NUMBER_RE = re.compile(r"(\d+)(?=\D*$)")


def is_valid_scan_id(scan_id: str) -> bool:
    """True for a non-empty id made of letters, digits, ``_``, ``.``, ``-``."""
    return isinstance(scan_id, str) and bool(_ID_RE.match(scan_id))


@dataclass(frozen=True)
class DevicePosition:
    """An equipment setup identified independently of its display name."""

    id: str
    name: str
    history: tuple[dict, ...] = ()
    legacy_name: str = ""

    def __post_init__(self):
        if not is_valid_scan_id(self.id) or not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("A device position needs a valid ID and a name")
        object.__setattr__(self, "history", tuple(self.history))

    @classmethod
    def create(cls, name, event, *, actor="default accepted", legacy=False):
        """Create a position and record how its starting name was chosen."""
        position_id = legacy_position_id(name) if legacy else "pos-" + uuid4().hex
        return cls(position_id, name, (position_event(event, actor),), name if legacy else "")


def legacy_position_id(name: str) -> str:
    """Return the stable ID assigned to a position stored by name."""
    return "pos-" + uuid5(NAMESPACE_URL, "cloudet:device-position:" + name).hex


def position_event(event, actor="edited"):
    """Record a position decision with its actor and time."""
    return {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": event, "decided_by": actor}


class PositionMembership:
    """Identify a scan or observation's optional device position."""

    position: str
    position_id: str

    @property
    def position_key(self) -> str:
        """Prefer the recorded ID, falling back to the name in older records."""
        return self.position_id or self.position


@dataclass(frozen=True)
class Scan(PositionMembership):
    """One point-cloud file and how it takes part in registration."""

    id: str
    cloud: str
    label: str = ""
    fixed: bool = False
    enabled: bool = True
    n_points: int | None = None
    position: str = ""  # legacy input
    position_id: str = ""

    def __post_init__(self) -> None:
        if not is_valid_scan_id(self.id):
            raise ValueError(
                f"invalid scan id {self.id!r}: use letters, digits, '_', '.', '-'"
            )
        if not isinstance(self.cloud, str) or not self.cloud.strip():
            raise ValueError(f"scan {self.id!r}: 'cloud' must be a non-empty path")
        if self.n_points is not None and self.n_points < 0:
            raise ValueError(f"scan {self.id!r}: n_points must be >= 0")
        if not isinstance(self.position, str):
            raise ValueError(f"scan {self.id!r}: position must be a string")
        object.__setattr__(self, "position", self.position.strip())


@dataclass
class ScanSet:
    """Ordered collection of scans (the order is the display / index order)."""

    scans: list[Scan] = field(default_factory=list)
    positions: tuple[DevicePosition, ...] = ()

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for scan in self.scans:
            if scan.id in seen:
                raise ValueError(f"duplicate scan id {scan.id!r}")
            seen.add(scan.id)

    def __len__(self) -> int:
        return len(self.scans)

    def __iter__(self):
        return iter(self.scans)

    def ids(self) -> list[str]:
        """Return the scan IDs in catalogue order."""
        return [scan.id for scan in self.scans]

    def get(self, scan_id: str) -> Scan:
        """Return the scan for an ID, raising KeyError if it is absent."""
        for scan in self.scans:
            if scan.id == scan_id:
                return scan
        raise KeyError(scan_id)

    def __contains__(self, scan_id: object) -> bool:
        return any(s.id == scan_id for s in self.scans)

    def enabled(self) -> list[Scan]:
        """Return the scans included in registration and display."""
        return [s for s in self.scans if s.enabled]

    def position_name(self, key):
        """Resolve a position ID to its display name."""
        return next((pos.name for pos in self.positions if pos.id == key), key)

    def members(self, key):
        """Return the scans assigned to the requested position."""
        return [s for s in self if key and s.position_key == key]

    def position_bindings(self):
        """Return the position identifiers of assigned scans."""
        return {s.id: s.position_key for s in self if s.position_key}

    def matches_position_bindings(self, saved):
        """Compare the assignments, resolving position names in older records."""
        aliases = {p.legacy_name: p.id for p in self.positions if p.legacy_name}
        return self.position_bindings() == {sid: aliases.get(key, key) for sid, key in (saved or {}).items()}

    def position_representatives(self) -> dict[str, str]:
        """Map each enabled scan to the scan used to label its shared pose."""
        groups = {}
        enabled = self.enabled()
        for scan in enabled:
            key = scan.position_key
            if key and (key not in groups or scan.fixed and not groups[key].fixed):
                groups[key] = scan
        return {scan.id: groups[scan.position_key].id if scan.position_key else scan.id for scan in enabled}

    def fixed(self) -> list[Scan]:
        """Return the scans marked as fixed references."""
        return [s for s in self.scans if s.fixed]


def scans_path(project_dir: str | Path) -> Path:
    """``<project>/scans.json``."""
    return Path(project_dir) / SCANS_FILE


_DRIVE = re.compile(r"[A-Za-z]:/")


def cloud_is_absolute(cloud: str) -> bool:
    """``/...``, ``C:/...`` or ``//server/...`` (either separator), on any machine."""
    normalized = cloud.replace("\\", "/")
    return normalized.startswith("/") or _DRIVE.match(normalized) is not None


def resolve_cloud_path(project_dir: str | Path, scan: Scan, *, path_type: type[PurePath] = Path) -> PurePath:
    """The cloud file of ``scan``: a relative ``cloud`` under ``project_dir``,
    an absolute one as written. ``path_type`` is the machine's path class
    (``Path``; ``PureWindowsPath`` lets tests read a project as Windows does)."""
    if cloud_is_absolute(scan.cloud):
        return path_type(scan.cloud)
    parts = [p for p in scan.cloud.replace("\\", "/").split("/") if p not in ("", ".")]
    return path_type(project_dir).joinpath(*parts)


def _scan_to_json(scan: Scan) -> dict:
    payload: dict = {"id": scan.id, "cloud": scan.cloud}
    if scan.label:
        payload["label"] = scan.label
    if scan.fixed:
        payload["fixed"] = True
    if not scan.enabled:
        payload["enabled"] = False
    if scan.n_points is not None:
        payload["n_points"] = int(scan.n_points)
    if scan.position_id:
        payload["position_id"] = scan.position_id
    elif scan.position:
        payload["position"] = scan.position
    return payload


def _scan_from_json(payload: dict, index: int) -> Scan:
    if not isinstance(payload, dict):
        raise ValueError(f"scans[{index}] must be an object")
    for key in ("id", "cloud"):
        if key not in payload:
            raise ValueError(f"scans[{index}] is missing '{key}'")
    n_points = payload.get("n_points")
    return Scan(
        id=str(payload["id"]),
        cloud=str(payload["cloud"]),
        label=str(payload.get("label", "")),
        fixed=payload.get("fixed", False),
        enabled=payload.get("enabled", True),
        n_points=None if n_points is None else int(n_points),
        position=payload.get("position", ""),
        position_id=payload.get("position_id", ""),
    )


def scans_payload(scans: ScanSet) -> dict:
    """Encode the scan catalogue and its stable position links."""
    payload = {
        "version": SCANS_VERSION,
        "units": "mm",
        "scans": [_scan_to_json(scan) for scan in scans.scans],
    }
    if scans.positions:
        payload["positions"] = [asdict(position) for position in scans.positions]
    return payload


def save_scans(project_dir: str | Path, scans: ScanSet) -> Path:
    """Publish the scans, keeping the stored catalogue if only the scans were supplied."""
    payload = scans_payload(scans)
    if not scans.positions and any(scan.position_id for scan in scans):
        saved = load_scans(project_dir)
        if saved is not None and saved.positions:
            payload["positions"] = [asdict(position) for position in saved.positions]
    return store_payload(scans_path(project_dir), SCANS, payload, root=project_dir)


def load_scans(project_dir: str | Path) -> ScanSet | None:
    """Read ``<project>/scans.json``; ``None`` when the file does not exist.

    Raises ``ValueError`` for a malformed file or an unsupported version.
    """
    path = scans_path(project_dir)
    if not path.is_file():
        return None
    try:
        payload = load_payload(path, SCANS)
    except UnsupportedRecord as error:
        raise UnsupportedRecord(f"{path}: unsupported scans version or format ({error})") from error
    return scans_from_payload(path, payload)


def require_known_positions(
    root: str | Path, position_ids: Iterable[str | None], *, scans: ScanSet | None = None,
) -> None:
    """Ensure that position IDs on observations exist in the project's catalog."""
    requested = {position_id for position_id in position_ids if position_id}
    if not requested:
        return
    scans = load_scans(root) if scans is None else scans
    known = {position.id for position in scans.positions} if scans is not None else set()
    if unknown := requested - known:
        raise CalculationRefused(f"observations name unknown positions: {', '.join(sorted(unknown))}")


def scans_from_payload(path: Path, doc: dict) -> ScanSet:
    """Read the scan catalogue from already decoded record values."""
    units = doc.get("units", "mm")
    if units != "mm":
        raise ValueError(f"{path}: unsupported units {units!r} (only 'mm')")
    scan_rows = doc.get("scans")
    if not isinstance(scan_rows, list):
        raise ValueError(f"{path}: 'scans' must be a list")
    return ScanSet([_scan_from_json(row, index) for index, row in enumerate(scan_rows)],
                   tuple(DevicePosition(**position) for position in doc.get("positions", ())))


def cloud_path_for_record(project_dir: str | Path, cloud: str | Path, *, pathmod=os.path) -> str:
    """Store a project-relative cloud path with slashes, or keep another drive's path."""
    try:
        relative_path = pathmod.relpath(str(cloud), str(project_dir))
    except ValueError:  # different drive on Windows: keep the path as given
        relative_path = str(cloud)
    return relative_path.replace(pathmod.sep, "/")


def _auto_ids(stems: Sequence[str]) -> list[str]:
    """Short ids from file stems: ``..._12`` -> ``scan_12`` when unambiguous."""
    numbers = []
    for stem in stems:
        match = _LAST_NUMBER_RE.search(stem)
        numbers.append(match.group(1).lstrip("0") or "0" if match else None)
    use_numbers = all(n is not None for n in numbers) and len(set(numbers)) == len(
        numbers
    )
    ids: list[str] = []
    used: set[str] = set()
    for stem, number in zip(stems, numbers):
        base = f"scan_{number}" if use_numbers else re.sub(r"[^A-Za-z0-9_.\-]", "_", stem)
        base = base.strip("_") or "scan"
        candidate, suffix = base, 2
        while candidate in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate)
        ids.append(candidate)
    return ids


def natural_key(value: PurePath | str):
    """Sort file names or display labels with their numeric parts in order."""
    label = value.name if isinstance(value, PurePath) else value
    order = []
    for index, part in enumerate(re.split(r"(\d+)", label)):
        if index % 2 == 0:
            order.append(part.lower())
        else:
            digits = part if part.isascii() else "".join(str(decimal(character)) for character in part)
            digits = digits.lstrip("0")
            order.append((len(digits), digits))
    return order


def scan_set_from_files(
    project_dir: str | Path,
    cloud_files: Iterable[str | Path],
    *,
    fixed_first: bool = True,
    sort: bool = True,
) -> ScanSet:
    """Build a :class:`ScanSet` from point-cloud files (e.g. a file dialog).

    Ids come from the file names: when every name ends in a distinct number,
    ``surface_scan_12.ply`` becomes ``scan_12``; otherwise the
    (sanitised) file stem is used. Files are ordered naturally (``scan_2``
    before ``scan_10``) unless ``sort=False``. With ``fixed_first`` the first
    scan is marked as the reference frame.
    """
    project_dir = Path(project_dir)
    files = [Path(f) for f in cloud_files]
    if not files:
        raise ValueError("no point cloud files given")
    if len({f.resolve() for f in files}) != len(files):
        raise ValueError("the same point cloud file was given more than once")
    if sort:
        files = sorted(files, key=natural_key)
    ids = _auto_ids([f.stem for f in files])
    scans = [
        Scan(
            id=scan_id,
            cloud=cloud_path_for_record(project_dir, cloud_file),
            fixed=bool(fixed_first and index == 0),
        )
        for index, (scan_id, cloud_file) in enumerate(zip(ids, files))
    ]
    return ScanSet(scans)


def scan_cloud_path(root, scan_id: str) -> Path:
    """The source cloud of scan ``scan_id`` of the project at ``root`` (scans.json), resolved."""
    scan = next((entry for entry in load_scans(root).scans if entry.id == scan_id), None)
    if scan is None:
        raise KeyError(f"{scan_id} is not a scan of this project")
    return resolve_cloud_path(root, scan)


def known_scan_ids(scans) -> list[str]:
    """The scans a hand-entered observation may name: every scan of scans.json, enabled or not (a scan left out
    of registration keeps its observations). The one definition, for markers.json and the reference points."""
    return [] if scans is None else [s.id for s in scans.scans]
