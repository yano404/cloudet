"""Build the catalogue tree from saved objects and their current measurements.

Use the project's matching distance and near-limit warning settings. Distances
in the tree describe the active alignment; the match record retains the values
recorded when the pairs were made.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from stat import S_ISDIR
from pathlib import Path

import numpy as np

__all__ = [
    "NEAR_LIMIT_MM", "Node", "ObjectsBrowser", "TreeSummary", "load_objects_browser",
    "objects_tree", "proposal_words", "catalogue_label_changes", "NO_PHOTOGRAMMETRY",
]

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.surfaces.face_links import sticker_faces
from cloudet.data.catalogue_record_rules import require_current_level_proposal
from cloudet.data.constants import PHOTO_NEAR_MM as NEAR_LIMIT_MM, PHOTO_MATCH_MM
from cloudet.data.files import FileVersion, project_reader
from cloudet.data.mark_planes.catalogue import SavedMarkPlane
from cloudet.data.mark_planes.paths import parse_name, planes_dir
from cloudet.data.layout import SCANS_SUBDIR, scan_dir
from cloudet.data.markers import MarkerSet, load_markers, markers_path
from cloudet.data.objects import Objects
from cloudet.data.object_storage import load_objects, objects_path
from cloudet.data.osfiles import list_dir
from cloudet.data.photo_matches import current_matches, MatchPair, MatchResult, load_matches, matches_path
from cloudet.data.photogrammetry import PhotoSet, load_photogrammetry, photogrammetry_path
from cloudet.data.references import references_path
from cloudet.data.registration_files import (
    load_registration, photogrammetry_placement, transforms_from_registration, transforms_path,
)
from cloudet.data.rules import RuleValues
from cloudet.data.scans import load_scans, scans_path
from cloudet.data.settings import load_settings
from cloudet.data.mark_assignment import assign_mark_planes, mark_links
from cloudet.surfaces.mark_guides import read_mark_guides
from cloudet.register.match_layout import MatchLayout, match_layout
from cloudet.surfaces.mark_surfaces import read_mark_surfaces, surfaces_from_marks
from cloudet.surfaces.level_proposals import largest_level_angle, level_proposals
from cloudet.register.reference_points import ReferenceState, reference_points_from_markers


NO_PHOTOGRAMMETRY = "(no photogrammetry)"


@dataclass
class Node:
    label: str
    info: str = ""  # the second column
    flag: str = ""  # "near limit" | "no sticker" | "excluded" | "proposed" | "" …
    tip: str = ""
    data: tuple | None = None  # ("object", id) | ("face", id) | ("photo", name, marker | None) | ("obs", scan, marker)
    children: list = field(default_factory=list)
    scan: str | None = None
    proposal: dict | None = None


@dataclass
class TreeSummary:
    points: int = 0
    matched: int = 0
    unmatched: int = 0
    near_limit: int = 0
    excluded: int = 0
    proposed: int = 0

    def text(self) -> str:
        """Summarize the matching and proposed splits in the displayed tree."""
        return (f"Photogrammetry: {self.matched} of {self.points} points matched · {self.unmatched} without a "
                f"sticker · {self.near_limit} near the limit · {self.excluded} excluded · {self.proposed} split(s) "
                "proposed")


def catalogue_label_changes(previous, current):
    """Return the named rows to update when labels are the only tree changes."""
    if len(previous) != len(current):
        return None
    changes = []
    for earlier, item in zip(previous, current):
        if replace(earlier, label=item.label, children=[]) != replace(item, children=[]):
            return None
        if earlier.label != item.label:
            if not item.data or item.data[0] not in ("object", "face"):
                return None
            if NO_PHOTOGRAMMETRY in (earlier.label, item.label):
                return None
            changes.append(item)
        children = catalogue_label_changes(earlier.children, item.children)
        if children is None:
            return None
        changes.extend(children)
    return changes


def proposal_words(pr: dict) -> tuple[str, str]:
    """Describe a proposed split and list the photo points in each level."""
    require_current_level_proposal(pr)
    levels = pr.get("levels", [])
    offsets = [level["offset_mm"] for level in levels]
    separation = max(offsets) - min(offsets) if offsets else 0.0
    angle = largest_level_angle(levels)
    if angle is None:
        text = f"{len(offsets)} levels proposed ({separation:.1f} mm, tilt unavailable)"
    elif pr.get("parallel"):
        text = f"{len(offsets)} levels proposed ({separation:.1f} mm)"
    else:
        text = f"split proposed: not parallel ({angle:.1f}°)"
    tip = "; ".join(f"level at {level['offset_mm']:+.1f} mm: {', '.join(level['photo'])}" for level in levels)
    if "follows_name_rules" in pr:
        tip += f". Follows the project's face rules: {'yes' if pr['follows_name_rules'] else 'no'}."
    tip += ". A person applies a split."
    return text, tip


@dataclass(frozen=True)
class _PhotoRows:
    used: dict[str, MatchPair]
    excluded: dict[str, MatchPair]
    seen: dict[str, list[str]]
    layout: MatchLayout | None
    unmatched: frozenset[str]
    near_mm: float
    match_mm: float
    summary: TreeSummary

    def node(self, name: str) -> Node:
        self.summary.points += 1
        if name in self.used:
            pair = self.used[name]
            self.summary.matched += 1
            scans = sorted(set(self.seen.get(pair.marker, [])), key=lambda scan: (len(scan), scan))
            segment = self.layout.segments.get(name) if self.layout is not None else None
            distance_mm = None if segment is None else segment.distance_mm
            near = distance_mm is not None and distance_mm > self.near_mm
            self.summary.near_limit += near
            node = Node(
                f"{name} ↔ {pair.marker}", ", ".join(scans) or "no scan", "near limit" if near else "",
                f"matched to sticker {pair.marker}"
                + (f", {distance_mm:.2f} mm apart" if distance_mm is not None else "")
                + (f" (near the {self.match_mm:g} mm limit)" if near else ""),
                ("photo", name, pair.marker),
            )
            if near:
                node.info = f"⚠ {distance_mm:.2f} mm · " + node.info
            node.children = [Node(scan, "observation (scan frame)", data=("obs", scan, pair.marker), scan=scan)
                             for scan in scans]
            return node
        if name in self.excluded:
            self.summary.excluded += 1
            pair = self.excluded[name]
            return Node(f"{name} — excluded", f"sticker {pair.marker}", "excluded",
                        f"the pair {name}–{pair.marker} is excluded in photogrammetry_matches.json", ("photo", name, None))
        self.summary.unmatched += 1
        hit = self.layout.nearest(name) if self.layout is not None and name in self.unmatched else None
        info = f"nearest {hit[1]:.0f} mm ({hit[0]})" if hit else "nearest: — (no registration or matching)"
        return Node(f"{name} — no marked sticker", info, "no sticker",
                    "no marked sticker within the match limit in any scan; information only", ("photo", name, None))


def objects_tree(objects, photos, *, assigned_sources=None, matches=None, markers=None, pairing=None,
                 show_unassigned_photo=False, near_mm=NEAR_LIMIT_MM, match_mm=PHOTO_MATCH_MM,
                 proposals=None, assigned_stickers=None) -> tuple[list[Node], TreeSummary]:
    """Build the objects and photogrammetry rows from their current inputs."""
    used = {pair.photo: pair for pair in (matches.used_pairs() if matches is not None else [])}
    excluded = {pair.photo: pair for pair in (matches.pairs if matches is not None else []) if pair.excluded}
    seen: dict[str, list[str]] = {}
    for observation in markers.used() if markers is not None else ():
        seen.setdefault(observation.marker, []).append(observation.scan)
    proposed = level_proposals(objects, photos, RuleValues()) if proposals is None else proposals
    scans_by_face = {}
    for face_id, sources in (assigned_sources or {}).items():
        scans_by_face[face_id] = sorted({source.scan for source in sources}, key=lambda scan: (len(scan), scan))
    summary = TreeSummary(proposed=len(proposed))
    unmatched = frozenset(matches.unmatched_photo) if matches is not None else frozenset()
    photo_rows = _PhotoRows(used, excluded, seen, pairing, unmatched, near_mm, match_mm, summary)
    assigned_stickers = {} if assigned_stickers is None else assigned_stickers

    def face_node(face) -> Node:
        node = Node(face.name, "", data=("face", face.id))
        scans = scans_by_face.get(face.id, [])
        node.info = ("Mark: " + ", ".join(scans)) if scans else ""
        if face.id in proposed:
            node.flag, node.proposal = "proposed", proposed[face.id]
            text, node.tip = proposal_words(proposed[face.id])
            node.info = text + (" · " + node.info if node.info else "")
        elif (face.made or {}).get("by") == "split":
            node.info = f"split of {face.made.get('of')}" + (" · " + node.info if node.info else "")
        node.children = [photo_rows.node(name) for name in face.photo]
        shown_stickers = {used[name].marker for name in face.photo if name in used}
        remaining_stickers = assigned_stickers.get(face.id, set()) - shown_stickers
        node.children.extend(_sticker_node(name, face.id, seen) for name in sorted(remaining_stickers))
        if not node.children:
            node.children = [Node(NO_PHOTOGRAMMETRY, "", data=("face", face.id))]
        return node

    top = []
    for scope in objects.scopes():
        if scope.owner is None:
            info = f"{len(scope.faces)} faces"
        else:
            photos_in_scope = [name for face in scope.faces for name in face.photo]
            matched = sum(name in used for name in photos_in_scope)
            info = f"{matched} of {len(photos_in_scope)} matched"
        node = Node(scope.name, info, data=("object", scope.identity))
        node.children = [face_node(face) for face in scope.faces]
        top.append(node)
    if show_unassigned_photo:
        assigned = {name for _, face in objects.faces() for name in face.photo}
        names = sorted(photos.keys() - assigned, key=lambda name: (len(name), name))
        if names:
            top.append(Node("Unassigned photogrammetry", f"{len(names)} points", data=("unassigned photo",),
                            children=[photo_rows.node(name) for name in names]))
    return top, summary


def _sticker_node(name, face_id, seen):
    scans = sorted(set(seen.get(name, ())))
    children = [Node(scan, "observation (scan frame)", data=("obs", scan, name), scan=scan) for scan in scans]
    return Node(name, ", ".join(scans) or "not used", tip="Sticker linked by a Mark plane",
                data=("sticker", face_id, name), children=children)


@dataclass(frozen=True)
class ObjectsBrowser:
    """The tree and the records its rows refer to, from the same input revisions."""

    root: Path
    tree: list[Node]
    summary: TreeSummary
    objects: Objects
    photo: PhotoSet | None
    markers: MarkerSet | None
    matches: MatchResult | None
    references: ReferenceState | None
    reference_error: str
    scans: tuple[str, ...]
    versions: tuple[tuple[Path, FileVersion | None], ...]
    surfaces: tuple
    guides: tuple
    mark_links: dict
    placed_photo: dict
    pairing: MatchLayout | None


def _file_version(path: Path) -> FileVersion | None:
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    # Unassigned files in the folder do not change the displayed tree.
    return FileVersion.from_stat(info, identity_only=S_ISDIR(info.st_mode))


def _browser_versions(root, scans):
    objects_file = objects_path(root)
    paths = [objects_file, photogrammetry_path(root), markers_path(root), matches_path(root),
             references_path(root), transforms_path(root), scans_path(root), root / "settings.json"]
    picks = objects_file.parent / "picks"
    if objects_file.is_file() and picks.is_dir():
        paths.extend(path for path in list_dir(picks) if path.suffix == ".npy")
    for scan in scans:
        folder = planes_dir(scan_dir(root, scan))
        paths.append(folder)
        for path in list_dir(folder) if folder.is_dir() else ():
            name = parse_name(path.name)
            if name is not None:
                paths.append(path)
    return tuple((path, _file_version(path)) for path in paths)


@dataclass(frozen=True)
class ObjectDisplayRecords:
    """The saved records used to derive the Objects tree and scene."""

    objects: Objects | None
    photo: PhotoSet | None
    markers: MarkerSet | None
    matches: MatchResult | None
    settings: object
    transforms: dict | None
    similarity: tuple | None
    mark_planes: tuple[SavedMarkPlane, ...] | None = None
    references: ReferenceState | None = None
    reference_error: str = ""

def load_objects_browser(root: str | Path, previous: ObjectsBrowser | None = None, *,
                         records: ObjectDisplayRecords | None = None, catalog=None) -> ObjectsBrowser:
    """Read each browser input once and reuse the previous view while its inputs match."""
    root = Path(root).resolve()
    with project_reader(root):
        if (records is None and previous is not None and previous.root == root
                and _browser_versions(root, previous.scans) == previous.versions):
            return previous
        if records is None:
            records = _load_display_records(root)
            catalog = load_scans(root)
        scans = tuple(scan.id for scan in catalog.enabled()) if catalog is not None else ()
        versions = _browser_versions(root, scans)
        if previous is not None and previous.root != root:
            previous = None
        result = _derive_objects_browser(root, records, catalog, scans, versions, previous)
        if _browser_versions(root, scans) != versions:
            raise CalculationRefused("The objects changed while being read. Open the Objects tab again.")
        return result


def require_browser_inputs(browser):
    """Refuse an edit when the inputs used to display its selected geometry changed."""
    if _browser_versions(browser.root, browser.scans) != browser.versions:
        raise CalculationRefused("The object scene changed. Open Objects and choose the geometry again.")


def _same_plane_inputs(root, before, after, *, include):
    locations = {scans_path(root), *include}
    scans = root / SCANS_SUBDIR

    def relevant(versions):
        return tuple((path, version) for path, version in versions if path in locations or path.is_relative_to(scans))

    return relevant(before) == relevant(after)


def _load_display_records(root):
    try:
        registration = load_registration(root)
        transforms = transforms_from_registration(registration)
    except (OSError, ValueError, KeyError):
        registration, transforms = None, None
    return ObjectDisplayRecords(load_objects(root), load_photogrammetry(root), load_markers(root), load_matches(root),
                                load_settings(root), transforms, photogrammetry_placement(registration) if transforms else None)


def _derive_objects_browser(root, records, catalog, scans, versions, previous):
    objects = records.objects or Objects()
    photo, markers, matches = records.photo, records.markers, records.matches
    verified_matches = current_matches(matches, photo, markers)
    settings, transforms, similarity = records.settings, records.transforms, records.similarity
    coordinates = {} if photo is None else {point.name: np.asarray(point.xyz, float) for point in photo.points}
    reused_surfaces = previous is not None and _same_plane_inputs(
        root, previous.versions, versions, include=(markers_path(root), matches_path(root), photogrammetry_path(root), root / "settings.json"))
    if records.mark_planes is not None:
        surfaces = tuple(surfaces_from_marks(records.mark_planes, markers, verified_matches, settings.rules))
    elif reused_surfaces:
        surfaces = previous.surfaces
    else:
        surfaces = tuple(read_mark_surfaces(root, markers, verified_matches, settings.rules, scans=catalog)) if scans else ()
    marks = tuple(surface.mark for surface in surfaces)
    hand = assign_mark_planes(objects, marks).given
    automatic, _ = mark_links(objects, marks)
    links = {mark.key: face_id for face_id, marks in automatic.items() for mark in marks}
    links.update({key: face_id for key, face_id in hand.items()
                  if key not in objects.face(face_id).decisions.excluded_marks})
    if records.mark_planes is not None:
        guides = ()
    elif previous is not None and _same_plane_inputs(root, previous.versions, versions, include=(transforms_path(root),)):
        guides = previous.guides
    else:
        guides = read_mark_guides(root, transforms, surfaces=surfaces) if transforms else ()
    if similarity is not None:
        linear, offset = similarity
        placed_photo = {name: linear @ point + offset for name, point in coordinates.items()}
    else:
        placed_photo = {} if transforms else coordinates
    references, reference_error = records.references, records.reference_error
    if records.mark_planes is None:
        try:
            references = reference_points_from_markers(root, markers)
        except (OSError, ValueError) as error:
            reference_error = f"Reference points cannot be read: {error}"
    proposals = level_proposals(objects, coordinates, settings.rules, name_rules=settings.name_rules)
    pairing = match_layout(photo, markers, matches, transforms, similarity)
    pairs = {pair.marker: pair.photo for pair in verified_matches.used_pairs()} if verified_matches is not None else {}
    assigned_stickers = {}
    for name, owners in sticker_faces(objects, marks, links, pairs).items():
        if len(owners) == 1:
            owner, = owners
            assigned_stickers.setdefault(owner, set()).add(name)
    tree, summary = objects_tree(objects, coordinates, matches=matches,
                                 markers=markers, pairing=pairing, show_unassigned_photo=True,
                                 near_mm=settings.rules.photo_near_mm, match_mm=settings.registration.photogrammetry_match_mm,
                                 proposals=proposals, assigned_stickers=assigned_stickers)
    return ObjectsBrowser(root, tree, summary, objects, photo, markers, matches, references,
                          reference_error, scans, versions, surfaces, guides, links, placed_photo,
                          pairing)
