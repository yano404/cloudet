"""registration/markers.json: model, I/O, CSV / pasted-text import."""

from __future__ import annotations

import json
import math

import pytest

from cloudet.registration import (
    MarkerSet,
    Observation,
    load_markers,
    markers_path,
    parse_markers_text,
    read_markers_csv,
    save_markers,
)
from cloudet.registration.markers import MARKERS_VERSION
from support import read_project_json


def test_roundtrip_and_file_location(tmp_path):
    ms = MarkerSet(
        [
            Observation("scan_1", "T4", (-1107.102, 102.288, 76.871)),
            Observation("scan_2", "T4", (-1107.086, 102.274, 76.874),
                        use=False, sigma_mm=0.05, note="not seated"),
        ],
        sigma_mm=0.03,
    )
    path = save_markers(tmp_path, ms)
    assert path == markers_path(tmp_path) == tmp_path / "registration" / "markers.json"
    doc = read_project_json(path)
    assert doc["version"] == MARKERS_VERSION == 3 and doc["units"] == "mm" and doc["sigma_mm"] == 0.03
    assert doc["observations"][0] == {
        "scan": "scan_1", "marker": "T4", "xyz": [-1107.102, 102.288, 76.871]
    }
    back = load_markers(tmp_path)
    assert back.observations == ms.observations
    assert back.sigma_mm == 0.03
    assert back.scans() == ["scan_1", "scan_2"]
    assert back.markers() == ["T4"]
    assert [o.scan for o in back.used()] == ["scan_1"]
    assert back.sigma_of(back.observations[0]) == 0.03
    assert back.sigma_of(back.observations[1]) == 0.05


def test_sigma_omitted_stays_none(tmp_path):
    save_markers(tmp_path, MarkerSet([Observation("s", "m", (0, 0, 0))]))
    doc = read_project_json(markers_path(tmp_path))
    assert "sigma_mm" not in doc
    back = load_markers(tmp_path)
    assert back.sigma_mm is None and back.sigma_of(back.observations[0]) is None


def test_load_missing_returns_none(tmp_path):
    assert load_markers(tmp_path) is None


def test_observation_validation():
    with pytest.raises(ValueError, match="scan id"):
        Observation(" ", "m", (0, 0, 0))
    with pytest.raises(ValueError, match="marker"):
        Observation("s", "", (0, 0, 0))
    with pytest.raises(ValueError, match="3 values"):
        Observation("s", "m", (0, 0))
    with pytest.raises(ValueError, match="non-finite"):
        Observation("s", "m", (0, math.nan, 0))
    with pytest.raises(ValueError, match="sigma_mm"):
        Observation("s", "m", (0, 0, 0), sigma_mm=0)
    with pytest.raises(ValueError, match="sigma_mm"):
        MarkerSet([], sigma_mm=-1)
    assert Observation("s", "m", [1, 2, 3]).xyz == (1.0, 2.0, 3.0)


def test_load_rejects_bad_documents(tmp_path):
    p = markers_path(tmp_path)
    p.parent.mkdir()
    for doc, msg in [
        ([], "top level"),
        ({"version": 9, "observations": []}, "unsupported markers version"),
        ({"units": "cm", "observations": []}, "units"),
        ({"observations": {}}, "'observations' must be a list"),
        ({"observations": [{"scan": "a", "marker": "m"}]}, "missing 'xyz'"),
        ({"observations": [{"scan": "a", "marker": "m", "xyz": [1, 2]}]},
         r"observations\[0\]"),
        ({"observations": [{"scan": "a", "marker": "m", "xyz": [1, "x", 3]}]},
         r"observations\[0\]"),
        ({"observations": ["a"]}, "must be an object"),
    ]:
        p.write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(ValueError, match=msg):
            load_markers(tmp_path)


# --- text / CSV import -------------------------------------------------------

def test_parse_with_header_any_order_and_aliases():
    text = "Target,Position,Z,Y,X,Note\nT1,scan_2,3,2,1,hello\n"
    (o,) = parse_markers_text(text)
    assert (o.scan, o.marker, o.xyz, o.note) == ("scan_2", "T1", (1.0, 2.0, 3.0), "hello")


def test_parse_without_header_default_column_order():
    obs = parse_markers_text("scan_1,T1,1,2,3\nscan_2,T1,1.5,2.5,3.5\n")
    assert [(o.scan, o.xyz) for o in obs] == [
        ("scan_1", (1.0, 2.0, 3.0)), ("scan_2", (1.5, 2.5, 3.5))
    ]


@pytest.mark.parametrize("sep", [",", "\t", ";", " "])
def test_parse_separators(sep):
    rows = [["scan", "marker", "x", "y", "z"], ["s1", "T1", "1", "2", "3"]]
    (o,) = parse_markers_text("\n".join(sep.join(r) for r in rows))
    assert o.xyz == (1.0, 2.0, 3.0)


def test_parse_use_sigma_columns_comments_blank_lines_crlf_bom():
    text = (
        "﻿# exported\r\n\r\n"
        "scan,marker,x,y,z,use,sigma_mm\r\n"
        "s1,T1,1,2,3,yes,0.04\r\n"
        "s2,T1,1,2,3,no,\r\n"
        "s3,T1,1,2,3,はい,\r\n"
    )
    a, b, c = parse_markers_text(text)
    assert (a.use, a.sigma_mm) == (True, 0.04)
    assert (b.use, b.sigma_mm) == (False, None)
    assert c.use is True


def test_parse_without_header_reads_every_column_in_order():
    (o,) = parse_markers_text("scan_1\tT1\t1\t2\t3\tno\t0.02\tnot seated\tprobe\n")
    assert (o.use, o.sigma_mm, o.note, o.kind) == (False, 0.02, "not seated", "probe")
    (o,) = parse_markers_text("scan_1,T1,1,2,3,,,,\n")  # empty optional cells: defaults
    assert (o.use, o.sigma_mm, o.note, o.kind) == (True, None, "", "cone")


@pytest.mark.parametrize("text,msg", [
    ("s1,T1,1,2,3,yes,0.1,n,cone,extra\n", r"row 1: value\(s\) 'extra' in no known column.*without a header"),
    ("scan,marker,x,y,z,residual\ns,m,1,2,3,0.1\n", "header column.*not understood: residual"),
    ("scan,marker,x,y,z\ns,m,1,2,3,0.1\n", r"row 2: value\(s\) '0.1' in no known column.*header"),
])
def test_parse_never_drops_a_value_silently(text, msg):
    with pytest.raises(ValueError, match=msg):
        parse_markers_text(text)


@pytest.mark.parametrize(
    "text,msg",
    [
        ("", "no data rows"),
        ("# only comments\n", "no data rows"),
        ("scan,marker,x,y\ns,m,1,2\n", "missing column.*z"),
        ("s,m,1,2\n", "at least 5 columns"),
        ("scan,marker,x,y,w\ns,m,1,2,3\n", "missing column"),
        ("s,m,1,2,three\n", "row 1: x, y, z must be numbers"),
        ("scan,marker,x,y,z\ns,m,1,2,3\ns,m,1,oops,3\n", "row 3: x, y, z must be numbers"),
        ("scan,marker,x,y,z\n,m,1,2,3\n", "row 2"),
        ("scan,marker,x,y,z\ns,m,nan,2,3\n", "row 2"),
        ("scan,marker,x,y,z,use\ns,m,1,2,3,maybe\n", "row 2.*yes/no"),
    ],
)
def test_parse_errors_name_the_row(text, msg):
    with pytest.raises(ValueError, match=msg):
        parse_markers_text(text)


def test_read_markers_csv_utf8_and_cp932(tmp_path):
    body = "scan,marker,x,y,z,note\ns1,T1,1,2,3,コーン\n"
    u = tmp_path / "u.csv"
    u.write_bytes(b"\xef\xbb\xbf" + body.encode("utf-8"))
    assert read_markers_csv(u)[0].note == "コーン"
    c = tmp_path / "c.csv"
    c.write_bytes(body.encode("cp932"))
    assert read_markers_csv(c)[0].note == "コーン"


def test_read_markers_csv_error_names_the_file(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("s,m,1,2,x\n")
    with pytest.raises(ValueError, match="bad.csv"):
        read_markers_csv(p)


def test_an_older_file_of_cones_only_reads_as_it_did(tmp_path):
    """Versions 1 and 2 differ from 3 only in where a sticker is: cones need no conversion."""
    p = markers_path(tmp_path)
    p.parent.mkdir()
    p.write_text(json.dumps({"observations": [{"scan": "a", "marker": "T1", "xyz": [1, 2, 3], "use": False}]}))
    o, = load_markers(tmp_path).observations
    assert (o.marker, o.xyz, o.use, o.kind) == ("T1", (1.0, 2.0, 3.0), False, "cone")
