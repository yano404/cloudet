"""The saved catalogue records shared by the workspaces of one project."""

from dataclasses import dataclass, replace

from cloudet.data.files import capture_reads, content_digest, project_reader
from cloudet.data.mark_planes.catalogue import SavedMarkPlane, saved_mark_planes
from cloudet.data.markers import STICKER_CLASS, MarkerSet, load_markers, markers_path
from cloudet.data.object_storage import load_objects, objects_path, objects_version
from cloudet.data.objects import Objects
from cloudet.data.photo_matches import MatchResult, load_matches, matches_path
from cloudet.data.photogrammetry import PhotoSet, load_photogrammetry, photogrammetry_path
from cloudet.data.position_migration import position_catalog
from cloudet.data.references import references_path
from cloudet.data.scans import ScanSet, load_scans
from cloudet.register.reference_points import ReferenceState, read_reference_snapshot


@dataclass(frozen=True, eq=False)
class ProjectCatalogue:
    """Saved objects and observations, adopted together across the window."""

    objects: Objects | None = None
    photo: PhotoSet | None = None
    photo_digest: str = ""
    markers: MarkerSet | None = None
    matches: MatchResult | None = None
    mark_planes: tuple[SavedMarkPlane, ...] = ()
    references: ReferenceState | None = None
    reference_error: str = ""

    def changed_records(self, other):
        """Identify which saved records changed, independently of displayed rows."""
        names = (*CATALOGUE_RECORDS, "mark_planes", "references")
        return frozenset(name for name in names if getattr(self, name) is not getattr(other, name))

    def with_sticker_export(self, markers):
        """Adopt Mark's export, whose manual reference observations are preserved."""
        references = self.references
        if references is not None:
            names = frozenset(obs.marker for obs in markers if obs.kind == STICKER_CLASS)
            references = replace(references, sticker_names=names, default_sigma_mm=markers.sigma_mm)
        return replace(self, markers=markers, references=references)


CATALOGUE_RECORDS = {
    "objects": ("Objects", load_objects, objects_path),
    "photo": ("photogrammetry.json", load_photogrammetry, photogrammetry_path),
    "markers": ("markers.json", load_markers, markers_path),
    "matches": ("photogrammetry_matches.json", load_matches, matches_path),
}


def catalogue_records_written(root, paths):
    """Find the shared records affected by files published during an edit."""
    records = {name for name, (_, _, path) in CATALOGUE_RECORDS.items() if path(root).resolve() in paths}
    if references_path(root).resolve() in paths:
        records.add("markers")
    return records


def read_open_catalogue(root, read_for_view, note_read_problem):
    """Read the project's shared records, resolving positions from those observations."""
    with project_reader(root):
        scans = read_for_view("scans.json", lambda: load_scans(root))
        scans = ScanSet() if scans is None else scans
        markers = read_for_view("markers.json", lambda: load_markers(root, scans=scans), keep_last=False)
        original, reference_state, error = _reference_records(root, markers, scans=scans)
        note_read_problem("references.json", error)
        scans = position_catalog(scans, markers, original)
        catalogue = ProjectCatalogue(markers=markers, references=reference_state,
                                     reference_error=_reference_error(error), mark_planes=saved_mark_planes(root, scans))
        catalogue = read_project_catalogue(root, read_for_view, catalogue, CATALOGUE_RECORDS.keys() - {"markers"})
    return scans, catalogue


def read_project_catalogue(root, read_for_view, previous, records):
    """Read the requested records under a single shared project lock."""
    with project_reader(root):
        with capture_reads() as reads:
            values = {name: read_for_view(label, lambda: read(root), default=getattr(previous, name), keep_last=False,
                                         blocks_adjust=name != "objects")
                      for name, (label, read, _) in CATALOGUE_RECORDS.items() if name in records}
        if "photo" in values:
            payload = reads.get(photogrammetry_path(root).resolve())
            values["photo_digest"] = "" if payload is None else content_digest(payload)
        catalogue = replace(previous, **values)
        if "markers" in values:
            _, reference_state, error = _reference_records(root, catalogue.markers)
            catalogue = replace(catalogue, references=reference_state, reference_error=_reference_error(error))
    return catalogue


def _reference_records(root, markers, *, scans=None):
    try:
        original, reference_state = read_reference_snapshot(root, markers, scans=scans)
    except (OSError, ValueError) as error:
        return None, None, error
    return original, reference_state, None


def _reference_error(error):
    return "" if error is None else f"Reference points cannot be read: {error}"


def require_object_version(root, objects):
    """Refuse editing assignments whose displayed revision is no longer saved."""
    version = None if objects is None else objects.saved_version
    if objects_version(root) != version:
        raise ValueError("The object list changed. Open the project again before editing.")
    return version
