"""Group record reader."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from cloudet.data.schema import (
    circle_from_json,
    migrate_group_doc,
    plane_from_json,
)
from cloudet.data.formats import GROUP, load_payload
from cloudet.data.group_file_names import (group_json_name, file_name, parse_name)


FILES_VERSION = 2


EDITABLE_FIT_KEYS = frozenset({"planes", "circles"})


KINDS = (("planes", "p", "plane_index", plane_from_json),
         ("circles", "cir", "circle_index", circle_from_json))


@dataclass(frozen=True)
class GroupFiles:
    """One readable group: its document and the files it names."""

    gid: int
    doc: dict  # migrated; the entities' ``inlier_indices_file`` removed (disk names stay here)
    source: Path  # the json (or the .json.tmp of a stopped commit)
    gen: int  # generation of its files (0: older names)
    ply: Path | None
    indices: Path | None
    inliers: Mapping[tuple[str, int], Path] = field(default_factory=dict)  # (kind, entity index) -> file

    @property
    def names(self) -> set[str]:
        """Every file of the group, the json included."""
        out = {group_json_name(self.gid)}
        out.update(p.name for p in (self.ply, self.indices) if p is not None)
        out.update(p.name for p in self.inliers.values())
        return out


def _check_fit(fit) -> None:
    if fit is None:
        return
    if not isinstance(fit, dict):
        raise ValueError("fit is not a JSON object")
    for kind, _tok, _key, parse in KINDS:
        entries = fit.get(kind)
        if entries is None:
            continue
        if not isinstance(entries, list):
            raise ValueError(f"fit.{kind} is not a list")
        for k, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise ValueError(f"fit.{kind}[{k}] is not a JSON object")
            try:
                parse(entry)
            except Exception as e:
                raise ValueError(f"fit.{kind}[{k}] cannot be read ({type(e).__name__}: {e})") from e


def _npy_length(path: Path) -> int:
    """Length of a 1-D integer npy (header and payload size checked)."""
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        shape, _fortran, dtype = np.lib.format._read_array_header(f, version)
        offset = f.tell()
    if len(shape) != 1 or dtype.kind not in "iu":
        raise ValueError(f"{path.name} holds {dtype} {shape}, not integers")
    if path.stat().st_size < offset + shape[0] * dtype.itemsize:
        raise ValueError(f"{path.name} is truncated")
    return int(shape[0])


def _named(gdir: Path, gid: int, value, role: str, index: int | None, gen: int | None) -> Path | None:
    """The file a json names for ``role``; raises unless it is the group's own name of that role."""
    if value is None:
        return None
    if not isinstance(value, str) or "/" in value or "\\" in value or value != Path(value).name:
        raise ValueError(f"names {value!r}, not a file of the group")
    n = parse_name(value)
    if n is None or n.gid != gid or n.role != role or n.index != index:
        raise ValueError(f"names {value!r}, not its own {role} file")
    if gen is not None and n.gen != gen:
        raise ValueError(f"names {value!r}, not of generation {gen}")
    path = gdir / value
    if not path.is_file():
        raise ValueError(f"{value} is missing")
    return path


def _entities(fit) -> Iterable[tuple[str, str, int, dict]]:
    """(kind, token, entity index, entry) of every entity of ``fit``."""
    if not isinstance(fit, dict):
        return
    for kind, tok, key, _parse in KINDS:
        for k, entry in enumerate(fit.get(kind) or []):
            if isinstance(entry, dict):
                yield kind, tok, int(entry.get(key, k)), entry


def _retained_cylinder_indices(
    folder: Path, group_id: int, rows: object, generation: int,
) -> dict[tuple[str, int], Path]:
    """Find owned cylinder attachments for retention without loading the fits."""
    retained = {}
    if not isinstance(rows, list):
        return retained
    for offset, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        try:
            index = int(row.get("cylinder_index", offset))
        except (TypeError, ValueError, OverflowError):
            continue
        if index < 0:
            continue
        default = file_name(group_id, 0, "cyl", index) if generation == 0 else None
        name = row.get("inlier_indices_file", default)
        if name != file_name(group_id, generation, "cyl", index):
            continue
        path = folder / name
        if path.is_file() and path.resolve().parent == folder.resolve():
            retained[("cylinders", index)] = path
    return retained


def read_group(gdir: Path, gid: int, source: Path | None = None, *, editable: bool = False,
               infer_missing_id: bool = False) -> GroupFiles:
    """Group ``gid`` of folder ``gdir`` from ``source`` (default: its json); raises ValueError
    (or OSError) with the reason when it is not readable. A legacy file being
    preserved can take its group ID from its filename when the record omits it."""
    try:
        return _read_group(Path(gdir), gid, source, editable, infer_missing_id)
    except (KeyError, TypeError, AttributeError, IndexError) as e:  # a document of unexpected shape
        raise ValueError(f"cannot be read ({type(e).__name__}: {e})") from e


def _read_group(gdir: Path, gid: int, source: Path | None, editable: bool, infer_missing_id: bool) -> GroupFiles:
    source = Path(source) if source is not None else gdir / group_json_name(gid)
    raw = load_payload(source, GROUP)
    if not isinstance(raw, dict):
        raise ValueError("not a JSON object")
    doc = migrate_group_doc(raw)
    if infer_missing_id and doc.get("files") != FILES_VERSION:
        doc.setdefault("group_id", gid)
    try:
        if int(doc["group_id"]) != gid:
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"names group {doc.get('group_id')!r}") from None
    new = doc.get("files") == FILES_VERSION
    tmp = parse_name(source.name)
    if tmp is not None and tmp.role == "tmp" and not new:
        raise ValueError("an unfinished save")
    fit = doc.get("fit")
    saved_cylinders = fit.pop("cylinders", None) if isinstance(fit, dict) else None
    _check_fit(fit)
    if editable and isinstance(fit, dict) and set(fit) - EDITABLE_FIT_KEYS:
        extra = ", ".join(sorted(set(fit) - EDITABLE_FIT_KEYS))
        raise ValueError(f"fit holds {extra} (an older or foreign layout): not editable here")

    gen = 0
    if new:
        named = [doc.get("ply_file"), doc.get("indices_file")]
        named += [e.get("inlier_indices_file") for *_k, e in _entities(fit)]
        gens = {parse_name(v).gen for v in named if isinstance(v, str) and parse_name(v) is not None}
        if len(gens) > 1:
            raise ValueError("names files of different generations")
        gen = gens.pop() if gens else 0
        if tmp is not None and tmp.role == "tmp" and gens is not None and gen and tmp.gen != gen:
            raise ValueError("an unfinished save of another generation")

    def value(d: dict, key: str, role: str, index: int | None = None):
        if key in d or new:
            return d.get(key)
        name = file_name(gid, 0, role, index)  # older json: the fixed name, when that file exists
        return name if (gdir / name).is_file() else None

    ply = _named(gdir, gid, value(doc, "ply_file", "ply"), "ply", None, gen)
    indices = _named(gdir, gid, value(doc, "indices_file", "indices"), "indices", None, gen)
    n_points = doc.get("num_points")
    if indices is not None:
        n = _npy_length(indices)
        if isinstance(n_points, int) and n != n_points:
            raise ValueError(f"{indices.name} holds {n} indices, the group {n_points} points")
    elif editable:
        raise ValueError("point indices file is missing (written without points: not editable here)")
    if ply is not None:
        from cloudet.core.plyio import check_ply

        n = check_ply(ply)
        if isinstance(n_points, int) and n != n_points:
            raise ValueError(f"{ply.name} holds {n} points, the group {n_points}")

    inliers = _retained_cylinder_indices(gdir, gid, saved_cylinders, gen)
    if isinstance(fit, dict):
        fit = {k: ([dict(e) if isinstance(e, dict) else e for e in v] if isinstance(v, list) else v)
               for k, v in fit.items()}
        for kind, tok, idx, entry in _entities(fit):
            path = _named(gdir, gid, value(entry, "inlier_indices_file", tok, idx), tok, idx, gen)
            entry.pop("inlier_indices_file", None)
            if path is not None:
                _npy_length(path)
                if (kind, idx) in inliers:
                    raise ValueError(f"two {kind} with index {idx}")
                inliers[(kind, idx)] = path
        doc["fit"] = fit
    return GroupFiles(gid, doc, source, gen, ply, indices, inliers)
