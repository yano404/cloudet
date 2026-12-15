"""Identify Mark plane records and their generation attachments."""

from dataclasses import dataclass
from pathlib import Path
import re


PLANE_CONVERSION_ORIGIN = "plane_before_conversion"  # Origin of a plane whose attachments did not change.
_RECORD = re.compile(r"plane_(?P<id>\d{3,})\.json")
_ATTACHMENT = re.compile(r"plane_(?P<id>\d{3,})_s(?P<gen>[1-9]\d*)"
                         r"(?P<suffix>\.ply|_indices\.npy|_plane_indices\.npy|_cir(?P<circle>\d+)_indices\.npy"
                         r"|\.json\.tmp|\.deleted)")
_SUFFIX = {"ply": ".ply", "indices": "_indices.npy", "plane": "_plane_indices.npy",
           "tmp": ".json.tmp", "deleted": ".deleted"}
_ROLE = {suffix: role for role, suffix in _SUFFIX.items()}


@dataclass(frozen=True)
class Name:
    """The owner and generation of one of the plane's files."""

    plane_id: int
    gen: int  # The stable JSON record has no generation in its name.
    role: str
    index: int | None = None  # Circle number for a circle's inliers.

    @property
    def file(self) -> str:
        """Return the filename for this plane, generation and attachment role."""
        return file_name(self.plane_id, self.gen, self.role, self.index)


def planes_dir(scan: Path) -> Path:
    """Return the directory of a scan's marked planes."""
    return scan / "planes"


def plane_record_name(plane_id: int) -> str:
    """Return the name of the record that points at the current generation."""
    return f"plane_{plane_id:03d}.json"


def is_saved_plane_record(path: Path) -> bool:
    """Identify a committed plane record by its directory and filename."""
    return path.parent == planes_dir(path.parent.parent) and _RECORD.fullmatch(path.name) is not None


def file_name(plane_id, generation, role, index=None) -> str:
    """Name the live record or a file attached to one save generation."""
    if role == "json":
        return plane_record_name(plane_id)
    suffix = f"_cir{index}_indices.npy" if role == "cir" else _SUFFIX[role]
    return f"plane_{plane_id:03d}_s{generation}{suffix}"


def parse_name(name: str) -> Name | None:
    """Recognize only project-owned files named in their canonical form."""
    stable = _RECORD.fullmatch(name)
    if stable is not None:
        plane_id = int(stable["id"])
        return Name(plane_id, 0, "json") if plane_record_name(plane_id) == name else None
    attachment = _ATTACHMENT.fullmatch(name)
    if attachment is None:
        return None
    circle = attachment["circle"]
    role = "cir" if circle is not None else _ROLE[attachment["suffix"]]
    result = Name(int(attachment["id"]), int(attachment["gen"]), role, None if circle is None else int(circle))
    return result if result.file == name else None
