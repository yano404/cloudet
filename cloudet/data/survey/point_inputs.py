"""Identify the resolved point files used by a survey action."""

from dataclasses import asdict, dataclass
from pathlib import Path
from re import fullmatch

from cloudet.data.cache_paths import scan_cache_dir
from cloudet.data.cloud_identity import CloudSource, capture_cloud_source, prepare_cloud_identity
from cloudet.data.files import capture_reads, json_digest
from cloudet.data.pose_files import active_adjustment_id, lone_scan
from cloudet.data.records import InvalidRecord
from cloudet.data.registration_files import load_registration
from cloudet.data.scans import SCANS_FILE, load_scans, resolve_cloud_path
from cloudet.data.survey.measurement_errors import InvalidMeasurement


POINT_CONTENT_RECEIPT = "content"
POINT_RECEIPT_MISSING = "source cloud versions were not recorded"
POINT_FILES_CHANGED = "scan point files changed"
_POINT_RECEIPT_FIELDS = {"scan_input_version", "scan_version_kind", "placed_scans"}


class PointReceiptMissing(InvalidRecord):
    """A result or operation expected a record of its points and has none."""


def point_file_receipt(root, sources):
    """Record the scans and the content fingerprint of the points they supplied."""
    version = point_content_version(root, sources)
    return _content_receipt([source.scan for source in sources], version)


def _content_receipt(scans, version):
    return {"scan_input_version": version, "scan_version_kind": POINT_CONTENT_RECEIPT, "placed_scans": scans}


def records_survey_points(entry):
    """Identify provenance expected to carry the survey's scan point receipt."""
    return bool(_POINT_RECEIPT_FIELDS & entry.keys()) or (
        entry.get("path") == SCANS_FILE and entry.get("present", True))


def survey_point_receipt(inputs, *, required=False):
    """Validate and reconcile all point receipts for one saved result or operation."""
    if not isinstance(inputs, (list, tuple)):
        raise InvalidRecord("invalid source cloud records")
    receipt = None
    missing = False
    for entry in inputs:
        if not isinstance(entry, dict):
            raise InvalidRecord("invalid source cloud records")
        if not records_survey_points(entry):
            if not entry:
                missing = True
            elif not ("path" in entry and "role" in entry):
                raise InvalidRecord("invalid source cloud records")
            continue
        if not (_POINT_RECEIPT_FIELDS & entry.keys()):
            missing = True
            continue
        if not _POINT_RECEIPT_FIELDS <= entry.keys():
            raise InvalidRecord("incomplete source cloud version record")
        kind = entry["scan_version_kind"]
        if kind in ("file", "project-files"):
            raise InvalidRecord("the older point-file receipt cannot verify the contents of the scans")
        if kind != POINT_CONTENT_RECEIPT:
            raise InvalidRecord("invalid source cloud version kind")
        scans, version = entry["placed_scans"], entry["scan_input_version"]
        if not _valid_receipt_scans(scans):
            raise InvalidRecord("invalid list of source scans")
        if not _valid_point_version(version):
            raise InvalidRecord("invalid source point content version")
        candidate = _content_receipt(scans, version)
        if receipt is not None and candidate != receipt:
            raise InvalidRecord("conflicting records of source points")
        receipt = candidate
    if missing or (receipt is None and required):
        raise PointReceiptMissing(POINT_RECEIPT_MISSING)
    return receipt


def _valid_receipt_scans(scans):
    return (isinstance(scans, list) and all(isinstance(scan, str) and scan.strip() for scan in scans)
            and len(scans) == len(set(scans)))


def _valid_point_version(version):
    return isinstance(version, str) and fullmatch(r"[0-9a-f]{64}", version) is not None


def point_placement(root, suffix, *, registration=None):
    """Get the scans placed by an available adjustment without loading its covariance."""
    if registration is None and suffix is not None:
        registration = load_registration(root, suffix)
    if registration is not None and "transforms" in registration:
        return registration["transforms"]
    fixed = lone_scan(root) if suffix == "" else None
    return (fixed,) if fixed is not None else None


def point_receipt_matches(root, receipt, *, ordered=False, placed=None, required=(), all_placed=False):
    """Compare a validated receipt against the selected scans' current point content."""
    scans = load_scans(root)
    if scans is None:
        return False
    identities = receipt["placed_scans"]
    recorded = set(identities)
    if not recorded.issuperset(required):
        raise InvalidRecord("source scan list omits scans used by the measurement")
    if placed is not None:
        available = {scan.id for scan in scans.enabled() if scan.id in placed}
        if not recorded <= available or (all_placed and recorded != available):
            raise InvalidRecord("source scan list does not match the saved adjustment")
    sources = capture_point_files(root, scans, recorded)
    actual = [source.scan for source in sources]
    if set(actual) != recorded:
        raise InvalidRecord("source scan list does not match the available scans")
    return ((not ordered or actual == identities)
            and receipt["scan_input_version"] == point_content_version(root, sources))


def find_point_receipt(values, *, allow_unrecorded=False):
    """Validate a Find's ordered source receipt without reading or changing its point files."""
    if not {"scans", "scan_inputs", "survey_inputs"} & values.keys():
        if allow_unrecorded:
            return None
        raise InvalidRecord("The Find operation does not record the source scans and point content version.")
    scans, version = values.get("scans"), values.get("scan_inputs")
    if not _valid_receipt_scans(scans):
        raise InvalidRecord("The Find operation has no valid ordered list of source scans.")
    if not _valid_point_version(version):
        raise InvalidRecord("The Find operation has no valid source point content version.")
    receipt = _content_receipt(scans.copy(), version)
    if "survey_inputs" in values:
        additional = values["survey_inputs"]
        if not isinstance(additional, list) or any(not isinstance(record, dict) for record in additional):
            raise InvalidRecord("The Find operation has invalid survey input records.")
        for record in additional:
            if receipt.keys() & record.keys() and any(record.get(key) != value for key, value in receipt.items()):
                raise InvalidRecord("The Find operation has conflicting records of its source points.")
    return receipt


@dataclass(frozen=True)
class PointFile(CloudSource):
    """An adjustment's captured point file with its scan label."""

    scan: str

    def require_same_point_version(self, action):
        """Refuse to publish numbers read from a different source file."""
        if not self.matches_point_file():
            raise InvalidMeasurement(f"{self.scan}: scan points changed during {action}; its result was not saved.")


def capture_point_files(root, scans, placed):
    """Resolve each enabled, placed scan once without reading point data."""
    sources = []
    for scan in scans:
        if scan.enabled and scan.id in placed:
            source = capture_cloud_source(resolve_cloud_path(root, scan))
            sources.append(PointFile(source.selected, source.path, source.version, scan.id))
    return tuple(sources)


def point_files_version(sources, *, project=None):
    """Fingerprint point files, using project-relative paths when requested."""
    root = Path(project).resolve() if project is not None else None
    entries = []
    for source in sources:
        path = source.path.relative_to(root) if root is not None and source.path.is_relative_to(root) else source.path
        entries.append((source.scan, str(path), asdict(source.version) if source.version else None))
    return json_digest(entries)


def point_content_version(root, sources, *, cancelled=None, remember=False, require_readable=False):
    """Identify each scan's point data independently of its path and file metadata."""
    identities = []
    for source in sources:
        if cancelled is not None and cancelled():
            raise InterruptedError("Point cloud verification was stopped")
        if source.version is None and require_readable:
            raise InvalidMeasurement(f"{source.scan}: the point file cannot be read for conversion.")
        identity = None
        if source.version is not None:
            memo = scan_cache_dir(root, source.scan)
            with capture_reads(isolated=True):
                try:
                    prepared = prepare_cloud_identity(source.path, memo_dir=memo, should_stop=cancelled)
                except InterruptedError:
                    raise
                except OSError:
                    if require_readable:
                        raise
                    # An unreadable scan is a measured input state.
                    source.require_same_point_version("point cloud verification")
                else:
                    source.require_same_point_version("point cloud verification")
                    if remember:
                        prepared.remember()
                    identity = prepared.identity
        identities.append((source.scan, identity))
    return json_digest(identities)


def placed_point_inputs(root):
    """Record every point file that can contribute when replaying a catalogue action."""
    registration = load_registration(root)
    scans = load_scans(root)
    adjustment = active_adjustment_id(root, registration, scans)
    if adjustment is None:
        return {}
    versions = {"adjustment": adjustment}
    if scans is not None:
        placed = registration["transforms"] if registration is not None else (lone_scan(root, scans),)
        files = capture_point_files(root, scans, placed)
        versions["survey_inputs"] = [point_file_receipt(root, files)]
    return versions
