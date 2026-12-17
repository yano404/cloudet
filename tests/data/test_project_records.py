"""Validation and publication of project record envelopes."""



import json
import pytest

from cloudet.data import formats
from cloudet.data.files import FileVersion
from cloudet.data.markers import MarkerSet, Observation, save_markers
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.data.formats import cache_document, load_cache, load_payload, payload_versions, store_payload
from cloudet.data.records import InvalidRecord, PreparedRecord, RecordFormat, UnsupportedRecord, read_record, record_input, write_record


KIND = RecordFormat("cloudet.example", 1)
MOMENT = "2026-01-02T04:30:00+02:00"


def assert_flat_record_refused(path, reader, kind, original):
    def read_directory():
        return {entry.name: (entry.read_bytes() if entry.is_file() else None, FileVersion.at_path(entry))
                for entry in path.parent.iterdir()}

    path.write_bytes(original)
    before = read_directory()
    assert path.is_file() and before[path.name][0] == original

    with pytest.raises(UnsupportedRecord, match="missing record header"):
        reader(path, kind)

    assert read_directory() == before


def test_flat_record_is_refused(tmp_path):
    assert_flat_record_refused(tmp_path / "example.json", read_record, KIND, b'{"version":1,"point":[1,2,3]}\n')


@pytest.fixture
def saved_record(tmp_path):
    path = tmp_path / "example.json"
    provenance = record_input("observations", "inputs/observations.txt", b"exact bytes")

    write_record(path, KIND, {"point_mm": [4, 5, 6]}, created=MOMENT, inputs=[provenance])
    return path, provenance


def test_first_save_writes_the_record_header(saved_record):
    path, provenance = saved_record
    assert read_record(path, KIND) == {
        "format": "cloudet.example", "version": 1, "units": "mm",
        "created": "2026-01-02T02:30:00+00:00", "inputs": [provenance], "body": {"point_mm": [4, 5, 6]},
    }


def test_prepared_record_keeps_the_validated_bytes_and_provenance(saved_record):
    path, provenance = saved_record
    original = path.read_bytes()
    body = {"point_mm": [7, 8, 9]}
    prepared = PreparedRecord(path, KIND, body, root=path.parent, inputs=(provenance,))
    expected_receipt = dict(provenance)
    provenance["path"] = "changed-after-preparing.txt"
    body["point_mm"][0] = 10
    prepared.inputs[0]["path"] = "changed-at-readout.txt"
    assert prepared.inputs == (expected_receipt,)
    assert path.read_bytes() == original

    unrelated = path.with_name("unrelated.json")
    with pytest.raises(InvalidRecord, match="body must be an object"):
        PreparedRecord(unrelated, KIND, b"unverified bytes", root=path.parent)
    assert not unrelated.exists()
    assert prepared.publish() == path
    assert path.read_bytes() == prepared.contents
    assert read_record(path, KIND)["body"] == {"point_mm": [7, 8, 9]}



def test_saves_can_keep_previous_record(saved_record):
    path, _ = saved_record
    original = path.read_bytes()
    write_record(path, KIND, {"point_mm": [7, 8, 9]}, backup_previous=True)
    assert path.with_name("example.json.bak").read_bytes() == original


@pytest.fixture(params=[
    b'{"format":"cloudet.example","version":42,"body":{}}',
    b'{"version":42,"point":[1,2,3]}',
    b'{"format":"cloudet.other","version":1,"body":{}}',
])
def unknown_record(tmp_path, request):
    path = tmp_path / "example.json"
    path.write_bytes(request.param)
    return path, request.param


def test_unknown_record_cannot_be_read(unknown_record):
    path, _ = unknown_record
    with pytest.raises(UnsupportedRecord):
        read_record(path, KIND)


def test_refuses_overwrite_of_unknown_record(unknown_record):
    """Unknown record cannot be overwritten."""
    path, original = unknown_record
    with pytest.raises(UnsupportedRecord):
        write_record(path, KIND, {"point_mm": [4, 5, 6]})
    assert path.read_bytes() == original
    assert not list(path.parent.glob("*.bak.json"))


PERSISTENT_FORMATS = tuple(value for value in vars(formats).values()
                           if isinstance(value, RecordFormat) and payload_versions(value))


@pytest.fixture(params=PERSISTENT_FORMATS, ids=lambda kind: kind.name)
def flat_payload(tmp_path, request):
    kind = request.param
    path = tmp_path / "record.json"
    original = json.dumps({"version": min(payload_versions(kind)), "note": "sample"}).encode("utf-8")
    current = {"note": "current"}
    if kind in (formats.TRANSFORMS, formats.SOLUTION):
        current["adjustment_id"] = "saved"
    return path, kind, original, current


def test_load_refuses_flat_record(tmp_path):
    kind = formats.SCANS
    original = json.dumps({"version": min(payload_versions(kind)), "scans": []}).encode("utf-8")
    assert_flat_record_refused(tmp_path / "scans.json", load_payload, kind, original)


def test_save_refuses_flat_record(flat_payload):
    path, kind, original, current = flat_payload
    path.write_bytes(original)
    with pytest.raises(UnsupportedRecord, match="missing record header"):
        store_payload(path, kind, current)
    assert path.read_bytes() == original


def test_save_refuses_future_record(flat_payload):
    path, kind, _, current = flat_payload
    store_payload(path, kind, current)
    stored = json.loads(path.read_bytes())
    stored["version"] += 1
    future = json.dumps(stored).encode("utf-8")
    path.write_bytes(future)
    with pytest.raises(UnsupportedRecord):
        store_payload(path, kind, {**current, "note": "changed"})
    assert path.read_bytes() == future


@pytest.fixture(params=["cloud_identity", "scan_blocks", "register_points", "spatial_grid", "display_points"])
def cache_file(tmp_path, request):
    return tmp_path / "cache.json", request.param, {"content_sha1": "hash", "voxel_mm": 0.5}


def test_cache_refuses_a_flat_header(cache_file):
    path, name, payload = cache_file
    path.write_text(json.dumps(payload))
    before = path.read_bytes()

    with pytest.raises(ValueError, match="cache version is unsupported"):
        load_cache(path, name, 1)

    assert path.read_bytes() == before


@pytest.fixture
def current_cache(cache_file):
    path, name, payload = cache_file
    document = cache_document(name, 1, payload)
    path.write_text(json.dumps(document))
    return path, name, payload, document


def test_cache_separates_input_roles(current_cache):
    """Cache keeps source separate from conditions."""
    path, name, payload, document = current_cache
    assert document["source"] == {"content_sha1": "hash"}
    assert document["conditions"] == {"voxel_mm": 0.5}
    assert load_cache(path, name, 1) == payload


def test_cache_rejects_an_unknown_version(current_cache):
    path, name, _, _ = current_cache
    with pytest.raises(ValueError, match="cache version"):
        load_cache(path, name, 2)



@pytest.mark.parametrize(("kind", "payload"), [
    (formats.SCANS, {"scans": []}),
    (formats.MARKERS, {"observations": []}),
    (formats.RECIPE, {"version": 2, "faces": {}, "construct": [], "measures": []}),
    (formats.RECIPE, {"version": 3, "faces": {}, "construct": [], "measures": []}),
])
@pytest.mark.parametrize("body_version", [0, "invalid"])
def test_record_body_cannot_define_format_version(tmp_path, kind, payload, body_version):
    path = tmp_path / "record.json"
    store_payload(path, kind, payload)
    expected = payload.get("version", kind.version)
    assert load_payload(path, kind)["version"] == expected
    document = json.loads(path.read_bytes())
    assert "version" not in document["body"]
    document["body"]["version"] = body_version
    path.write_text(json.dumps(document))
    original = path.read_bytes()

    with pytest.raises(UnsupportedRecord, match="version belongs in the header"):
        load_payload(path, kind)

    assert path.read_bytes() == original



@pytest.mark.parametrize(("field", "value"), [("version", 0), ("units", "mm"), ("legacy_units", "m")])
@pytest.mark.parametrize("kind", [formats.SCANS, formats.MARKERS])
def test_writer_keeps_a_record_with_invalid_body_metadata(tmp_path, field, value, kind):
    def save():
        if kind == formats.SCANS:
            return save_scans(tmp_path, ScanSet([Scan("a", "a.ply")]))
        return save_markers(tmp_path, MarkerSet([Observation("a", "cone", (1., 2., 3.))]))

    path = save()
    scanned = path.read_bytes()
    assert save() == path
    document = json.loads(scanned)
    document["body"][field] = value
    path.write_text(json.dumps(document))
    before = path.read_bytes()
    modification = path.stat().st_mtime_ns

    with pytest.raises(UnsupportedRecord, match="belongs in the header|require mm units in the record header"):
        save()

    assert path.read_bytes() == before and path.stat().st_mtime_ns == modification
    assert not path.with_name(path.name + ".bak").exists()


def test_header_metadata_policy_preserves_format_identity():
    kind = RecordFormat(formats.SCANS.name, formats.SCANS.version)
    assert kind == formats.SCANS and hash(kind) == hash(formats.SCANS)


def test_external_envelope_accepts_payload_version_and_units(tmp_path):
    kind = RecordFormat("cloudet.export.example", 1)
    body = {"version": 2, "units": "mm", "faces": {}}
    path = write_record(tmp_path / "portable.json", kind, body)

    assert read_record(path, kind)["body"] == body
