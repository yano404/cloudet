"""Retain saved overlap values when their source clouds and attachments can be verified."""

from itertools import combinations
from pathlib import Path
from zipfile import BadZipFile

from cloudet.data.cache_paths import scan_cache_dir
from cloudet.data.cloud_identity import prepare_cloud_identity
from cloudet.data.files import capture_reads, content_digest, json_digest, read_bytes
from cloudet.data.formats import EDGES, SCANS, validate_payload
from cloudet.data.overlap_files import (
    OVERLAP_CONVERSION_SOURCE, RETAINED_OVERLAP_INDEX_PREFIX, overlap_attachment_versions,
    overlap_generation_ready, previous_overlap_name_counts, read_indexed_overlap,
)
from cloudet.data.records import conversion_origin, record_inputs
from cloudet.data.registration_files import edges_dir
from cloudet.data.scans import resolve_cloud_path, scans_from_payload, scans_path
from cloudet.migrate.record_conversion import decode_conversion_record, load_conversion_payload, publish_conversion


def migrate_overlap_generation(root: Path, *, dry_run: bool, warn=None) -> tuple[Path, ...]:
    """Keep the overlap index and bind its original values to the verified attachments."""
    path = edges_dir(root) / "index.json"
    if not path.is_file() or not scans_path(root).is_file():
        return ()
    if path.resolve() != path:
        raise ValueError("The overlap index points outside its record location.")
    original = read_bytes(path)
    document, version = decode_conversion_record(EDGES, original, path)
    index = validate_payload(path, EDGES, document["body"], units=document["units"], version=document["version"])
    if overlap_generation_ready(index):
        return ()

    try:
        sources = _verify_sources(root, index)
        with capture_reads() as reads:
            _verify_pairs(root, path.parent, index, document)
        if not all(source.matches_source() for source in sources.values()):
            raise ValueError("a point file changed during conversion")
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as error:
        if warn is not None:
            warn(f"Saved overlaps could not be kept: {error}. Compute overlaps again to use them in a new Adjust.")
        return ()
    if not dry_run:
        attachments = record_inputs(root, reads)
        attachment_paths = {entry["path"] for entry in attachments}
        body = {
            **document["body"],
            "generation": RETAINED_OVERLAP_INDEX_PREFIX + content_digest(original),
            "scans": {scan: source.identity for scan, source in sources.items()},
        }
        origin = conversion_origin(OVERLAP_CONVERSION_SOURCE, path, body, original)
        ancestors = sorted(verified_overlap_origins(document) - {origin["digest"]})
        inputs = [entry for entry in document["inputs"]
                  if entry["path"] not in attachment_paths and entry["role"] != OVERLAP_CONVERSION_SOURCE]
        origins = [origin, *({**origin, "digest": digest} for digest in ancestors)]
        publish_conversion(path, EDGES, {**document, "body": body, "inputs": [*inputs, *attachments, *origins]}, version)
    return (path,)


def verified_overlap_origins(document):
    """Return earlier index versions whose conversion evidence still matches the saved body."""
    body_digest = json_digest(document["body"])
    return {entry["digest"] for entry in document["inputs"]
            if entry["role"] == OVERLAP_CONVERSION_SOURCE and entry.get("body_digest") == body_digest}


def _verify_sources(root, index):
    path = scans_path(root)
    scans = scans_from_payload(path, load_conversion_payload(path, SCANS)).enabled()
    scan_ids = [scan.id for scan in scans]
    if set(scan_ids) != index["scans"].keys() or set(scan_ids) != index["centers"].keys():
        raise ValueError("the saved overlaps do not cover the enabled scans")
    pairs = [(row["source"], row["target"]) for row in index["pairs"]]
    if len(pairs) != len(set(pairs)) or set(pairs) != set(combinations(scan_ids, 2)):
        raise ValueError("the saved overlaps do not contain every scan pair in its original direction")
    sources = {}
    for scan in scans:
        cloud = resolve_cloud_path(root, scan)
        source = prepare_cloud_identity(cloud, memo_dir=scan_cache_dir(root, scan.id))
        if not _matches_saved_source(index["scans"][scan.id], source):
            raise ValueError(f"the point file for {scan.label or scan.id} differs from the one used")
        sources[scan.id] = source
    return sources


def _matches_saved_source(recorded, source):
    if not isinstance(recorded, dict):
        return False
    if "cloud" in recorded and "mtime_ns" in recorded:
        return (str(recorded["cloud"]) == str(source.resolved_path)
                and int(recorded.get("size", -1)) == source.version.size_bytes
                and int(recorded["mtime_ns"]) == source.version.modified_ns)
    return recorded == source.identity


def _verify_pairs(root, folder, index, document):
    pairs = index["pairs"]
    counts = previous_overlap_name_counts(pairs)
    attachments = overlap_attachment_versions(document)
    threshold = index["params"]["min_overlap_points"]
    for row in pairs:
        source, target = row["source"], row["target"]
        enough_points = row["overlap_points"] >= threshold
        if row["status"] == "ok" and enough_points:
            read_indexed_overlap(root, folder, row, counts, attachments)
        elif row["status"] != "no_overlap" or enough_points:
            raise ValueError(f"the saved pair {source} – {target} has no reusable result")
