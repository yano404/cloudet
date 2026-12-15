"""Present registration evidence alongside the saved object catalogue."""

from collections import Counter
from dataclasses import dataclass

from PySide6.QtGui import QColor

from cloudet.data.observation_ownership import observation_owner
from cloudet.gui.common.appearance import CAUTION_COLOUR
from cloudet.gui.common.catalogue_rows import CatalogueNote, RegisteredRow
from cloudet.gui.project_selection import FaceInputKey, FaceKey, MarkerKey, ObjectKey, PhotoPointKey, ReferenceConeKey
from cloudet.gui.register.object_scene import link_counts
from cloudet.gui.register.objects_ops import proposal_flag
from cloudet.gui.register.reference_cone_view import cone_location
from cloudet.gui.register.sticker_pair_scene import LONG_LINK_COLOUR, pair_description
from cloudet.register.match_layout import LONG_PAIR_MM
from cloudet.register.object_tree import NO_PHOTOGRAMMETRY, proposal_words
from cloudet.register.reference_points import point_sigma_text

ORANGE, GREY, PURPLE = QColor(CAUTION_COLOUR), QColor(140, 140, 140), QColor("#7c3aed")
MISSING_MEASUREMENTS = QColor("#a52626")  # Highlight faces that still lack the measurements needed to fit.
FLAG_COLOURS = {"near limit": ORANGE, "no sticker": GREY, "excluded": GREY, "proposed": PURPLE}


@dataclass(frozen=True)
class ObjectRows:
    """The visible rows and the proposals referenced by their face cards."""

    rows: tuple[RegisteredRow, ...]
    levels: dict
    reference_notes: str


def registration_rows(browser, scans, scan_colour):
    """Format the available registration evidence without reading project files."""
    counts = link_counts(browser.mark_links)
    levels = {}

    def branch(nodes, parent_identity=None):
        occurrences = Counter()
        rows = []
        for node in nodes:
            selection = _selection_key(node.data)
            canonical = isinstance(selection, (ObjectKey, FaceKey)) and node.label != NO_PHOTOGRAMMETRY
            if canonical or isinstance(selection, PhotoPointKey):
                identity = selection
            else:
                identity = (parent_identity, selection, occurrences[selection])
                occurrences[selection] += 1
            if node.proposal is not None:
                levels[node.proposal["face"]] = node.proposal
            name, detail = _node_cells(node, browser, counts, canonical)
            rows.append(RegisteredRow(identity, selection, node.data, name, detail,
                                      scan_colour(node.scan) if node.scan else None, branch(node.children, identity)))
        return tuple(rows)

    reference_rows = () if browser.reference_error else _reference_rows(browser.references, scans, scan_colour)
    notes = browser.reference_error or ("\n".join(browser.references.notes) if browser.references is not None else "")
    return ObjectRows(branch(browser.tree) + reference_rows, levels, notes)


def _selection_key(data):
    if not data:
        return None
    kind, *identity = data
    match kind:
        case "object":
            return ObjectKey(*identity)
        case "face":
            return FaceKey(*identity)
        case "source" | "photogrammetry":
            return FaceInputKey(*identity)
        case "photo" | "unassigned photo":
            return PhotoPointKey(identity[0] if identity else None)
        case "cones" | "cone" | "cone_obs":
            return ReferenceConeKey(*identity)
        case "obs":
            scan, marker = identity
            return MarkerKey(marker, scan=scan)
        case "sticker":
            face, marker = identity
            return MarkerKey(marker, face=face)
    return None


def _node_cells(node, browser, counts, canonical):
    info = node.info
    if node.proposal is not None:
        label = proposal_words(node.proposal)[0]
        if info.startswith(label):
            info = proposal_flag(node.proposal) + info[len(label):]
    few_points, pairing, measured = False, None, None
    if canonical and node.data[0] == "face":
        face = browser.objects.face(node.data[1])
        measured = counts.get(face.id, 0)
        info = f"Mark planes in {measured} {'scan' if measured == 1 else 'scans'}" if measured else "No Mark plane · click one in 3D"
        few_points = len(face.photo) < 3
        if browser.pairing is not None and face.photo:
            pairing = browser.pairing.summary(face.photo)
        if few_points:
            info = f"{len(face.photo)} photo points · {info}"

    colour = FLAG_COLOURS.get(node.flag)
    name = CatalogueNote("" if canonical else node.label, node.tip or ("" if canonical else node.label),
                         MISSING_MEASUREMENTS if few_points else colour)
    if pairing is None:
        detail = CatalogueNote(info, node.tip or info,
                               MISSING_MEASUREMENTS if few_points or measured == 0 else colour, measured)
    else:
        display = pair_description(pairing)
        long_pairs = f" · {pairing.long_count} longer than {LONG_PAIR_MM:g} mm" if pairing.long_count else ""
        detail = CatalogueNote(display, f"{display}{long_pairs}\n{info}",
                               QColor(LONG_LINK_COLOUR) if pairing.long_count else colour)
    return name, detail


def _reference_rows(references, scans, scan_colour):
    if references is None:
        return ()
    points = references.references.points
    scan_ids = set(scans.ids())
    names = [point.name for point in points]
    name_span = f"{names[0]}…{names[-1]}" if len(names) > 1 else (names[0] if names else "none")
    worlds = sum(point.world is not None for point in points)
    children = tuple(_reference_point_row(point, scans, scan_ids, scan_colour) for point in points)
    key = ReferenceConeKey()
    group = RegisteredRow(key, key, ("cones",), CatalogueNote(f"Cones {name_span}"),
                          CatalogueNote(f"{len(points)} · world: {worlds or 'none'}"), children=children)
    header = RegisteredRow(("reference heading",), None, None, CatalogueNote("REFERENCE POINTS", colour=GREY))
    return header, group


def _reference_point_row(point, scans, scan_ids, scan_colour):
    key = ReferenceConeKey(point.name)
    children, locations = [], []
    for sequence, observation in enumerate(point.observations):
        owner = observation_owner(scans, observation, marker=point.name)
        location = cone_location(owner)
        locations.append(location)
        sigma = point_sigma_text(observation.covariance)
        detail = ("" if observation.use else "not used · ") + (f"σ {sigma}" if sigma else "σ: file default")
        row_key = ReferenceConeKey(point.name, observation.scan)
        children.append(RegisteredRow((row_key, sequence), row_key, ("cone_obs", point.name, observation.scan),
                                      CatalogueNote(f"{location} · probe", colour=None if observation.use else GREY),
                                      CatalogueNote(detail), scan_colour(location) if location in scan_ids else None))
    locations_text = " · ".join(locations)
    detail = locations_text if point.world is None else f"world: {point.world.use} · {locations_text}"
    return RegisteredRow(key, key, ("cone", point.name), CatalogueNote(point.name), CatalogueNote(detail),
                         children=tuple(children))
