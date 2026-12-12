"""Group file names."""

from __future__ import annotations

import re
from dataclasses import dataclass


_LEGACY = re.compile(r"group_(\d{3,})(\.json|\.ply|_indices\.npy|_(p|cyl|cir)(\d+)_indices\.npy)")


_GEN = re.compile(r"group_(\d{3,})_s([1-9]\d*)(\.ply|_indices\.npy|_(p|cyl|cir)(\d+)_indices\.npy|\.json\.tmp|\.deleted)")


_ROLE = {".json": "json", ".ply": "ply", "_indices.npy": "indices", ".json.tmp": "tmp", ".deleted": "deleted"}


@dataclass(frozen=True)
class Name:
    """A file name that belongs to cloudet."""

    gid: int
    gen: int  # 0: no generation (older files, the json)
    role: str  # json / ply / indices / p / cyl / cir / tmp / deleted
    index: int | None = None  # entity index of p / cyl / cir

    @property
    def file(self) -> str:
        return file_name(self.gid, self.gen, self.role, self.index)


def parse_name(name: str) -> Name | None:
    """The cloudet file ``name`` stands for (canonical names only), else None."""
    m, gen = _GEN.fullmatch(name), None
    if m is not None:
        gid_s, gen, rest, kind, idx = m.group(1), int(m.group(2)), m.group(3), m.group(4), m.group(5)
    else:
        m = _LEGACY.fullmatch(name)
        if m is None:
            return None
        gid_s, gen, rest, kind, idx = m.group(1), 0, m.group(2), m.group(3), m.group(4)
    gid = int(gid_s)
    if gid_s != f"{gid:03d}":
        return None
    if kind is not None:
        if idx != str(int(idx)):
            return None
        return Name(gid, gen, kind, int(idx))
    return Name(gid, gen, _ROLE[rest])


def group_json_name(gid: int) -> str:
    return f"group_{gid:03d}.json"


def file_name(gid: int, gen: int, role: str, index: int | None = None) -> str:
    """The name of a group's file (``gen`` 0: the older fixed names)."""
    if role == "json":
        return group_json_name(gid)
    stem = f"group_{gid:03d}" + (f"_s{gen}" if gen else "")
    if role in ("p", "cyl", "cir"):
        return f"{stem}_{role}{index}_indices.npy"
    return stem + {"ply": ".ply", "indices": "_indices.npy", "tmp": ".json.tmp", "deleted": ".deleted"}[role]
