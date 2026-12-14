"""Upgrade legacy named position links while retaining the original input files."""

from dataclasses import replace
from pathlib import Path

from cloudet.data.files import copy_atomic, project_reader, project_writer
from cloudet.data.project_updates import project_update
from cloudet.data.references import references_path
from cloudet.data.references import load_references, save_references
from cloudet.data.markers import load_markers, markers_path, save_markers
from cloudet.data.scans import DevicePosition, load_scans, save_scans, scans_path


def resolve_position(scans, row):
    """Use the stable catalog ID for an older row with a named position."""
    if row.position:
        if row.position_id:
            return replace(row, position="")
        for position in scans.positions:
            if position.legacy_name == row.position:
                return replace(row, position_id=position.id, position="")
    return row


def position_catalog(scans, markers, refs):
    """Resolve legacy positions from the supplied scans and observations."""
    if scans is None:
        return None
    observations = list(markers or ())
    reference_rows = [o for p in refs.points for o in p.observations] if refs else []
    names = dict.fromkeys(o.position for o in [*scans, *observations, *reference_rows] if o.position)
    if not names:
        return scans
    existing = {p.legacy_name for p in scans.positions}
    catalog = (*scans.positions, *(DevicePosition.create(name, "migrated named position",
                actor="migration", legacy=True) for name in names if name not in existing))
    scans = replace(scans, positions=catalog)
    return replace(scans, scans=[resolve_position(scans, scan) for scan in scans])


def load_position_catalog(root: str | Path):
    """Read the position catalog and its legacy links together."""
    with project_reader(root):
        scans = load_scans(root)
        return None if scans is None else position_catalog(
            scans, load_markers(root, scans=scans), load_references(root, scans=scans)
        )


def position_record_paths(root: str | Path) -> tuple[Path, ...]:
    """Records sharing the device-position catalog."""
    return scans_path(root), markers_path(root), references_path(root)


def migrate_positions(root: str | Path, *, dry_run: bool = False, read_positions=None) -> tuple[Path, ...]:
    """Plan or persist the position catalog and its references as one update."""
    root = Path(root)
    access = project_reader if dry_run else project_writer
    with access(root):
        if read_positions is None:
            scans = load_scans(root)
            if scans is None:
                return ()
            markers, refs = load_markers(root), load_references(root)
        else:
            scans, markers, refs = read_positions(root)
            if scans is None:
                return ()
        return _migrate_positions(root, scans, markers, refs, dry_run=dry_run)


def _migrate_positions(root: Path, scans, markers, refs, *, dry_run: bool) -> tuple[Path, ...]:
    observations = list(markers or ())
    upgraded = position_catalog(scans, markers, refs)
    if upgraded is scans:
        return ()
    scans = upgraded
    rows = [resolve_position(scans, o) for o in observations]
    markers_changed = any(after is not before for before, after in zip(observations, rows))
    points = [replace(point, observations=[resolve_position(scans, row) for row in point.observations])
              for point in refs.points] if refs is not None else []
    references_changed = refs is not None and any(
        after is not before
        for current, converted in zip(refs.points, points)
        for before, after in zip(current.observations, converted.observations)
    )
    targets = [scans_path(root)]
    if markers_changed:
        targets.append(markers_path(root))
    if references_changed:
        targets.append(references_path(root))
    if dry_run:
        return tuple(targets)
    with project_update(root, tuple(targets)):
        for original in targets:
            if original.is_file():
                backup = original.with_name(original.name + ".before-positions")
                if not backup.exists():
                    copy_atomic(original, backup)

        save_scans(root, scans)
        if references_changed:
            save_references(root, replace(refs, points=points))
        if markers_changed:
            save_markers(root, replace(markers, observations=rows))
    return tuple(targets)
