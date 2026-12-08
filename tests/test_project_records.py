"""On-save conversion of project records."""


import pytest

from cloudet.project.records import RecordFormat, UnsupportedRecord, read_record, record_input, write_record


KIND = RecordFormat("cloudet.example", 1, {1: lambda old: {"point_mm": old["point"]}})
MOMENT = "2026-01-02T04:30:00+02:00"


def test_legacy_read_leaves_file_and_timestamp_untouched(tmp_path):
    path = tmp_path / "example.json"
    original = b'{"version":1,"point":[1,2,3]}\n'
    path.write_bytes(original)
    stamp = path.stat().st_mtime_ns

    record = read_record(path, KIND)
    assert record["body"] == {"point_mm": [1, 2, 3]}
    assert record["inputs"] == []
    assert path.read_bytes() == original and path.stat().st_mtime_ns == stamp
    assert list(tmp_path.iterdir()) == [path]


def test_first_save_keeps_exact_legacy_bytes_and_the_next_save_keeps_backup(tmp_path):
    path = tmp_path / "example.json"
    original = b'{"point":[1,2,3]}\n'
    path.write_bytes(original)
    provenance = record_input("observations", "inputs/observations.txt", b"exact bytes")

    write_record(path, KIND, {"point_mm": [4, 5, 6]}, created=MOMENT, inputs=[provenance])
    assert read_record(path, KIND) == {
        "format": "cloudet.example", "version": 1, "units": "mm",
        "created": "2026-01-02T02:30:00+00:00", "inputs": [provenance], "body": {"point_mm": [4, 5, 6]},
    }
    write_record(path, KIND, {"point_mm": [7, 8, 9]})
    assert (tmp_path / "example.v1.bak.json").read_bytes() == original


@pytest.mark.parametrize("original", [
    b'{"format":"cloudet.example","version":42,"body":{}}',
    b'{"version":42,"point":[1,2,3]}',
    b'{"format":"cloudet.other","version":1,"body":{}}',
])
def test_unknown_records_refuse_both_read_and_write(tmp_path, original):
    path = tmp_path / "example.json"
    path.write_bytes(original)

    with pytest.raises(UnsupportedRecord):
        read_record(path, KIND)
    with pytest.raises(UnsupportedRecord):
        write_record(path, KIND, {"point_mm": [4, 5, 6]})
    assert path.read_bytes() == original
    assert not list(tmp_path.glob("*.bak.json"))


def test_backup_conflict_keeps_both_files(tmp_path):
    path = tmp_path / "example.json"
    path.write_text('{"point":[1,2,3]}')
    backup = tmp_path / "example.v1.bak.json"
    backup.write_bytes(b"previous migration")
    with pytest.raises(ValueError, match="backup already holds different data"):
        write_record(path, KIND, {"point_mm": [4, 5, 6]})
    assert path.read_bytes() == b'{"point":[1,2,3]}'
    assert backup.read_bytes() == b"previous migration"


def _persistent_formats():
    from cloudet.project import formats

    return tuple(value for value in vars(formats).values() if isinstance(value, RecordFormat))


@pytest.mark.parametrize("kind", _persistent_formats(), ids=lambda kind: kind.name)
def test_each_persistent_record_opens_legacy_bytes_and_backs_them_up_on_save(tmp_path, kind):
    import json

    from cloudet.project.formats import load_payload, store_payload

    path = tmp_path / "record.json"
    version = min(kind.legacy)
    original = json.dumps({"version": version, "note": "sample"}).encode("utf-8")
    path.write_bytes(original)
    before = path.stat().st_mtime_ns
    payload = load_payload(path, kind)
    assert payload["note"] == "sample"
    assert path.read_bytes() == original and path.stat().st_mtime_ns == before
    assert len(list(tmp_path.iterdir())) == 1

    store_payload(path, kind, payload, root=tmp_path)
    assert load_payload(path, kind) == payload
    stored = json.loads(path.read_bytes())
    assert (stored["format"], stored["version"], stored["units"]) == (kind.name, kind.version, "mm")
    assert stored["body"]["note"] == "sample"
    assert (tmp_path / f"record.v{version}.bak.json").read_bytes() == original

    stored["version"] += 1
    future = json.dumps(stored).encode("utf-8")
    path.write_bytes(future)
    with pytest.raises(UnsupportedRecord):
        store_payload(path, kind, payload, root=tmp_path)
    assert path.read_bytes() == future


@pytest.mark.parametrize("name", ["cloud_identity", "scan_blocks", "register_points", "spatial_grid", "display_points"])
def test_cache_accepts_legacy_conditions_and_rejects_unknown_version(tmp_path, name):
    import json

    from cloudet.project.formats import cache_document, load_cache

    path = tmp_path / "cache.json"
    payload = {"content_sha1": "hash", "voxel_mm": 0.5}
    path.write_text(json.dumps(payload))
    assert load_cache(path, name, 1) == payload
    current = cache_document(name, 1, payload)
    assert current["source"] == {"content_sha1": "hash"}
    assert current["conditions"] == {"voxel_mm": 0.5}
    path.write_text(json.dumps(current))
    assert load_cache(path, name, 1) == payload
    with pytest.raises(ValueError, match="cache version"):
        load_cache(path, name, 2)


def test_group_references_use_an_id_only_when_the_name_is_unambiguous(tmp_path):
    import numpy as np

    from cloudet.project.group_refs import group_reference
    from cloudet.project.layout import phase_dir
    from support import save_group

    scan = phase_dir(tmp_path, "a", "register")
    points = np.zeros((3, 3))
    save_group(scan, 10, "floor", points, None, None, None)
    assert group_reference(tmp_path, "a", "register", "floor", cache={}) == (10, "floor")
    save_group(scan, 11, "floor", points, None, None, None)
    with pytest.warns(UserWarning, match="candidate IDs: .*10.*11"):
        assert group_reference(tmp_path, "a", "register", "floor", cache={}) == (None, "floor")
    assert group_reference(tmp_path, "a", "register", "old label", 11, cache={}) == (11, "floor")
