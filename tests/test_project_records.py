"""On-save conversion of project records."""


import json

import pytest

from cloudet.data import formats
from cloudet.data.formats import cache_document, load_cache, load_payload, store_payload
from cloudet.data.records import RecordFormat, UnsupportedRecord, read_record, record_input, write_record


KIND = RecordFormat("cloudet.example", 1, {1: lambda old: {"point_mm": old["point"]}})
MOMENT = "2026-01-02T04:30:00+02:00"


def test_legacy_read_does_not_write(tmp_path):
    path = tmp_path / "example.json"
    original = b'{"version":1,"point":[1,2,3]}\n'
    path.write_bytes(original)
    stamp = path.stat().st_mtime_ns

    record = read_record(path, KIND)
    assert record["body"] == {"point_mm": [1, 2, 3]}
    assert record["inputs"] == []
    assert path.read_bytes() == original and path.stat().st_mtime_ns == stamp
    assert list(tmp_path.iterdir()) == [path]


@pytest.fixture
def migrated_record(tmp_path):
    path = tmp_path / "example.json"
    original = b'{"point":[1,2,3]}\n'
    path.write_bytes(original)
    provenance = record_input("observations", "inputs/observations.txt", b"exact bytes")

    write_record(path, KIND, {"point_mm": [4, 5, 6]}, created=MOMENT, inputs=[provenance])
    return path, original, provenance


def test_first_save_writes_the_record_header(migrated_record):
    path, _, provenance = migrated_record
    assert read_record(path, KIND) == {
        "format": "cloudet.example", "version": 1, "units": "mm",
        "created": "2026-01-02T02:30:00+00:00", "inputs": [provenance], "body": {"point_mm": [4, 5, 6]},
    }



def test_later_saves_keep_the_first_backup(migrated_record):
    path, original, _ = migrated_record
    write_record(path, KIND, {"point_mm": [7, 8, 9]})
    assert path.with_name("example.v1.bak.json").read_bytes() == original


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


def test_backup_conflict_keeps_both_files(tmp_path):
    path = tmp_path / "example.json"
    path.write_text('{"point":[1,2,3]}')
    backup = tmp_path / "example.v1.bak.json"
    backup.write_bytes(b"previous migration")
    with pytest.raises(ValueError, match="backup already holds different data"):
        write_record(path, KIND, {"point_mm": [4, 5, 6]})
    assert path.read_bytes() == b'{"point":[1,2,3]}'
    assert backup.read_bytes() == b"previous migration"


PERSISTENT_FORMATS = tuple(value for value in vars(formats).values() if isinstance(value, RecordFormat))


@pytest.fixture(params=PERSISTENT_FORMATS, ids=lambda kind: kind.name)
def legacy_payload(tmp_path, request):
    kind = request.param
    version = min(kind.legacy)
    path = tmp_path / "record.json"
    original = json.dumps({"version": version, "note": "sample"}).encode("utf-8")
    path.write_bytes(original)
    return path, kind, version, original


def test_load_keeps_legacy_bytes(legacy_payload):
    """Load leaves a legacy payload untouched."""
    path, kind, _, original = legacy_payload
    before = path.stat().st_mtime_ns
    assert load_payload(path, kind)["note"] == "sample"
    assert path.read_bytes() == original
    assert path.stat().st_mtime_ns == before
    assert list(path.parent.iterdir()) == [path]


@pytest.fixture
def saved_payload(legacy_payload):
    path, kind, version, original = legacy_payload
    payload = load_payload(path, kind)
    store_payload(path, kind, payload, root=path.parent)
    return path, kind, version, original, payload


def test_migration_save_uses_current_format(saved_payload):
    """Saving a migrated payload writes the current format."""
    path, kind, _, _, payload = saved_payload
    assert load_payload(path, kind) == payload
    stored = json.loads(path.read_bytes())
    assert (stored["format"], stored["version"], stored["units"]) == (kind.name, kind.version, "mm")
    assert stored["body"]["note"] == "sample"


def test_migration_save_preserves_original(saved_payload):
    """Saving a migrated payload preserves the original bytes."""
    path, _, version, original, _ = saved_payload
    assert path.with_name(f"record.v{version}.bak.json").read_bytes() == original


def test_save_refuses_future_version(saved_payload):
    """Saving a payload cannot overwrite a future version."""
    path, kind, _, _, payload = saved_payload
    stored = json.loads(path.read_bytes())
    stored["version"] += 1
    future = json.dumps(stored).encode("utf-8")
    path.write_bytes(future)
    with pytest.raises(UnsupportedRecord):
        store_payload(path, kind, payload, root=path.parent)
    assert path.read_bytes() == future


@pytest.fixture(params=["cloud_identity", "scan_blocks", "register_points", "spatial_grid", "display_points"])
def cache_file(tmp_path, request):
    return tmp_path / "cache.json", request.param, {"content_sha1": "hash", "voxel_mm": 0.5}


def test_cache_reads_legacy_conditions(cache_file):
    path, name, payload = cache_file
    path.write_text(json.dumps(payload))
    assert load_cache(path, name, 1) == payload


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
