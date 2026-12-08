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
