"""Synthetic object layouts and photogrammetry for project tests."""

import numpy as np

from cloudet.data.object_faces import Face, Obj
from cloudet.data.objects import Objects
from cloudet.data.records import edit_entry
from cloudet.data.rules import RuleValues
from cloudet.surfaces.level_proposals import level_proposals


def square_points(name0: str, centre, u, v, n=4, size=200.0):
    """``n`` photogrammetry points on a square face: name0 + 1…n."""
    c, u, v = (np.asarray(x, float) for x in (centre, u, v))
    off = [(-1, -1), (1, -1), (1, 1), (-1, 1), (0, 0.5), (0.5, 0)]
    return {f"{name0}{k + 1}": c + size / 2 * (a * u + b * v) for k, (a, b) in enumerate(off[:n])}


def named_photo_points():
    """BOX left (x = 0) and upstream (z = 0) faces, Block One downstream with two levels 24 mm apart (z = 1000 and
    1024; face numbers 1 and 2 as written), and the FRAME (written FR)."""
    p = {}
    p.update(square_points("ZBOXL1", (0, 0, 500), (0, 1, 0), (0, 0, 1)))
    p.update(square_points("ZBOXU1", (300, 0, 0), (1, 0, 0), (0, 1, 0)))
    p.update(square_points("ZBL1D1", (300, 0, 1000), (1, 0, 0), (0, 1, 0), n=5))
    p.update(square_points("ZBL1D2", (300, 0, 1024), (1, 0, 0), (0, 1, 0), size=80.0))
    p.update(square_points("ZFRD1", (900, 0, 2000), (1, 0, 0), (0, 1, 0)))
    return p


def sample_objects(points):
    """Assign the sample names to objects and faces for editing tests."""
    layouts = (
        ("BL1", "Block", (("D", "end", "ZBL1D"),)),
        ("BOX", "Box", (("L", "left", "ZBOXL"), ("U", "upstream", "ZBOXU"))),
        ("FRAME", "Frame", (("D", "end", "ZFRD"),)),
    )
    objects = Objects(objects=[Obj(oid, label, faces=[
        Face(f"{oid}_{fid}", name, direction=fid, photo=tuple(p for p in points if p.startswith(prefix)))
        for fid, name, prefix in faces
    ]) for oid, label, faces in layouts])
    objects.proposals = list(level_proposals(objects, points, RuleValues()).values())
    return objects


def stored_photo_split(objects, identity, photo_groups):
    """Build a fixture whose split is recorded in the catalogue's editing table."""
    parts = objects.photo_split_parts(identity, photo_groups)
    receipt = objects.split_receipt(identity, parts, objects.split_regions, picks_to=parts[0].id)
    objects.install_split_parts(identity, parts)
    objects.edits.append(edit_entry("split face", identity, receipt["before"], receipt["after"], "saved"))
    return parts
