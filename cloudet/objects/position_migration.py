"""Upgrade legacy named position links while retaining the original input files."""

from dataclasses import replace
from pathlib import Path

from cloudet.objects.references import references_path
from cloudet.objects.references import load_references, save_references
from cloudet.registration.markers import load_markers, manual_digest, markers_path, save_markers
from cloudet.registration.scans import DevicePosition, load_scans, save_scans, scans_path


def resolve_position(scans, row):
    """Use the stable catalog ID for an older row with a named position."""
    if row.position and not row.position_id:
        for position in scans.positions:
            if position.legacy_name == row.position:
                return replace(row, position_id=position.id, position="")
    return row


def _position_catalog(scans, markers, refs):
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


def read_position_catalog(root, scans):
    """Resolve the legacy position catalog for display without writing it."""
    if scans is None:
        return None
    return _position_catalog(scans, load_markers(root), load_references(root))


def migrate_positions(root):
    root = Path(root)
    scans = load_scans(root)
    if scans is None:
        return False
    markers = load_markers(root)
    refs = load_references(root)
    observations = list(markers or ())
    upgraded = _position_catalog(scans, markers, refs)
    if upgraded is scans:
        return False
    scans = upgraded
    rows = [resolve_position(scans, o) for o in observations]
    before = manual_digest([o for o in observations if o.kind != "sticker"])
    after = manual_digest([o for o in rows if o.kind != "sticker"])
    if refs and refs.sync:
        sync = refs.sync
        if before == sync.get("before") and before != sync.get("after"):
            raise ValueError("Finish the pending cone save in Edit table… before migrating positions.")
        refs = replace(refs, sync={key: after if value == before else value for key, value in sync.items()})
    for original in (scans_path(root), markers_path(root), references_path(root)):
        if original.is_file():
            backup = original.with_name(original.name + ".before-positions")
            if not backup.exists():
                with backup.open("xb") as output:
                    output.write(original.read_bytes())

    # Write the catalog first so mixed legacy and ID rows can be upgraded on retry.
    save_scans(root, scans)
    if refs:
        for point in refs.points:
            point.observations = [resolve_position(scans, o) for o in point.observations]
        save_references(root, refs)
    if markers is not None:
        save_markers(root, replace(markers, observations=rows))
    return True
