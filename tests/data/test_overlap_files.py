"""Validate the counts on a saved ICP attachment before using its result."""

from dataclasses import replace
import json

import numpy as np
import pytest

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data import overlap_files
from cloudet.data.calculation_values import calculation_input_version
from cloudet.data.files import content_digest
from cloudet.data.formats import EDGES
from cloudet.data.input_versions import input_versions
from cloudet.data.overlap_files import (
    OVERLAP_INDEX_STATISTICS, IcpResult, overlap_attachment_name, write_overlap_index, write_overlap_result,
)
from cloudet.data.records import read_record, record_inputs, write_record
from cloudet.data.registration_files import edges_dir
from cloudet.data.scans import Scan, ScanSet, load_scans, save_scans
from cloudet.data.settings import RegistrationParams
from cloudet.register.overlaps import EdgeRecord, EdgeSet, indexed_edges, load_edges, load_edges_for_browser, overlap_conditions


@pytest.fixture
def saved_overlap(tmp_path):
    scans = ScanSet([Scan("a", "a.ply", fixed=True), Scan("b", "b.ply")])
    save_scans(tmp_path, scans)
    folder = edges_dir(tmp_path)
    folder.mkdir(parents=True)
    path = folder / overlap_attachment_name("a", "b")
    result = IcpResult(np.eye(4), np.eye(6), (0.0, 0.0, 0.0), 7, 6, 5, 0.02, 0.03, 0.8, n_blocks=6)
    write_overlap_result(path, result)
    return path, result


def _load_saved_pair(root, path, result):
    pair = ("a", "b")
    edges = EdgeSet(records={pair: EdgeRecord(*pair, "ok", result=result, result_file=path)})
    write_overlap_index(root, path.parent, edges, {}, {})
    return load_edges(root).records[pair]


def test_current_overlap_keeps_its_counts(tmp_path, saved_overlap):
    path, result = saved_overlap
    record = _load_saved_pair(tmp_path, path, result)
    assert record.status == "ok" and record.attachment_valid
    loaded = record.result
    assert (loaded.n_correspondences, loaded.n_inliers, loaded.n_information, loaded.n_blocks) == (7, 6, 5, 6)
    row, = read_record(path.parent / "index.json", EDGES)["body"]["pairs"]
    assert not OVERLAP_INDEX_STATISTICS & row.keys()


def test_provenance_reads_the_current_overlap_index(tmp_path, saved_overlap):
    path, result = saved_overlap
    _load_saved_pair(tmp_path, path, result)
    index = path.parent / "index.json"
    document = json.loads(index.read_bytes())
    assert input_versions(tmp_path)["overlaps"]["generation"] == document["body"]["generation"]
    prior = json.dumps(document["body"]).encode()
    index.write_bytes(prior)

    for index_only in (False, True):
        version = input_versions(tmp_path, index_only=index_only)["overlaps"]
        assert "missing record header" in version["error"] and "sha256" not in version
    assert index.read_bytes() == prior


@pytest.mark.parametrize("counts", [
    [7.9, 6.9, 5.9, 6.9],
    [7, 6, -1, 6],
    [5, 6, 5, 6],
    [7, 6, 7, 6],
    [7, 6, 5, 7],
])
def test_overlap_with_invalid_counts_cannot_be_used(tmp_path, saved_overlap, counts):
    path, result = saved_overlap
    _load_saved_pair(tmp_path, path, result)
    with np.load(path) as attachment:
        fields = dict(attachment)
    np.savez(path, **{**fields, "stats": np.array(counts)})
    index = path.parent / "index.json"
    document = read_record(index, EDGES)
    receipt, = document["inputs"]
    receipt["digest"] = content_digest(path.read_bytes())
    write_record(index, EDGES, document["body"], root=tmp_path, inputs=(receipt,))

    record = load_edges(tmp_path).records["a", "b"]

    assert record.status == "failed"
    assert "ICP counts" in record.message
    assert not record.attachment_valid and record.result is None


@pytest.mark.parametrize("information_points", [7, True, np.bool_(True)])
def test_saving_invalid_counts_keeps_the_attachment(saved_overlap, information_points):
    path, result = saved_overlap
    before = path.read_bytes()

    with pytest.raises(CalculationRefused, match="ICP counts"):
        write_overlap_result(path, replace(result, n_information=information_points))

    assert path.read_bytes() == before


def test_saving_numpy_integer_counts_keeps_their_values(saved_overlap):
    path, result = saved_overlap
    updated = replace(result, n_correspondences=np.uint64(10), n_information=np.int32(4))

    write_overlap_result(path, updated)

    with np.load(path) as attachment:
        assert attachment["stats"].dtype.kind in "iu"
        np.testing.assert_array_equal(attachment["stats"], [10, 6, 4, 6])


@pytest.mark.parametrize("stats, valid", [
    pytest.param({}, True, id="attachment-only"),
    pytest.param({"n_inliers": 6, "n_blocks": 6, "rmse_mm": .001235, "fitness": .987654}, False, id="previous-writer"),
    pytest.param({"n_inliers": 6}, False, id="partial"),
    pytest.param({"n_inliers": 6., "n_blocks": 6, "rmse_mm": .001235, "fitness": .987654}, False, id="float-count"),
    pytest.param({"n_inliers": 6, "n_blocks": True, "rmse_mm": .001235, "fitness": .987654}, False, id="boolean-count"),
    pytest.param({"n_inliers": 6, "n_blocks": 6, "rmse_mm": .0012350001, "fitness": .987654}, False, id="changed-rmse"),
    pytest.param({"n_inliers": 6, "n_blocks": 6, "rmse_mm": .001235, "fitness": "0.987654"}, False, id="string-fitness"),
])
def test_legacy_index_statistics_make_pair_unavailable(tmp_path, saved_overlap, stats, valid):
    path, result = saved_overlap
    result = replace(result, rmse_mm=.00123456, fitness=.98765432)
    receipt = write_overlap_result(path, result)
    edges = EdgeSet(records={("a", "b"): EdgeRecord("a", "b", "ok", 200, result=result, result_file=path,
                                                  result_receipt=receipt)})
    params = RegistrationParams()
    write_overlap_index(tmp_path, path.parent, edges, {}, overlap_conditions(params))
    index = path.parent / "index.json"
    current = index.read_bytes()
    document = read_record(index, EDGES)
    row, = document["body"]["pairs"]
    row.update(stats)
    write_record(index, EDGES, document["body"], root=tmp_path, inputs=document["inputs"])
    before = index.read_bytes(), path.read_bytes()
    relative = index.relative_to(tmp_path).as_posix()
    assert calculation_input_version(tmp_path, relative, before[0]) == calculation_input_version(tmp_path, relative, current)
    browser = load_edges_for_browser(tmp_path, load_scans(tmp_path)).records["a", "b"]
    if valid:
        loaded = load_edges(tmp_path, required_for=params).records["a", "b"]
        for edge in (browser, loaded):
            assert edge.status == "ok" and edge.overlap_points == 200 and edge.attachment_valid
            assert edge.result.rmse_mm == .00123456 and edge.result.fitness == .98765432
    else:
        assert browser.status == "failed" and "unsupported overlap index statistics" in browser.message
        with pytest.raises(CalculationRefused, match="incomplete.*unsupported overlap index statistics"):
            load_edges(tmp_path, required_for=params)
        assert load_edges(tmp_path, required_for=params, exclude_scans=("b",)).records["a", "b"].status == "failed"
    assert before == (index.read_bytes(), path.read_bytes())


@pytest.mark.parametrize("change", ["missing", "different-pair", "corrupt"])
def test_overlap_reader_distinguishes_attachment_errors(tmp_path, saved_overlap, change):
    path, result = saved_overlap
    _load_saved_pair(tmp_path, path, result)
    if change == "missing":
        path.unlink()
    elif change == "different-pair":
        different = path.parent / overlap_attachment_name("a", "other")
        write_overlap_result(different, replace(result, rmse_mm=.025))
        path.write_bytes(different.read_bytes())
    else:
        path.write_bytes(b"not an archive")
        index = path.parent / "index.json"
        document = read_record(index, EDGES)
        receipt, = document["inputs"]
        receipt["digest"] = content_digest(path.read_bytes())
        write_record(index, EDGES, document["body"], root=tmp_path, inputs=(receipt,))
    edge = load_edges(tmp_path).records["a", "b"]
    assert edge.status == "failed" and not edge.attachment_valid
    assert edge.message.startswith("cached result missing" if change == "missing" else "cached result invalid")


@pytest.mark.parametrize("prior_receipt", [False, True], ids=["direct-writer", "verified-attachment"])
def test_index_write_rejects_result_that_differs_from_attachment(tmp_path, saved_overlap, prior_receipt):
    path, result = saved_overlap
    receipt = _load_saved_pair(tmp_path, path, result).result_receipt if prior_receipt else None
    index = path.parent / "index.json"
    original = index.read_bytes() if index.is_file() else None
    pair = "a", "b"
    shifted = np.eye(4)
    shifted[0, 3] = .25
    edges = EdgeSet({pair: EdgeRecord(*pair, "ok", result=replace(result, transform=shifted), result_file=path,
                                     result_receipt=receipt)})
    with pytest.raises(CalculationRefused, match="attachment differs from the overlap result"):
        write_overlap_index(tmp_path, path.parent, edges, {}, {})
    assert (index.read_bytes() if index.is_file() else None) == original


def test_index_publication_does_not_unpack_a_previously_verified_result(tmp_path, saved_overlap, monkeypatch):
    path, result = saved_overlap
    record = _load_saved_pair(tmp_path, path, result)
    reads = []
    read = overlap_files.read_bytes

    def tracked_read(name):
        reads.append(name)
        return read(name)

    def unexpected_decode(*_):
        pytest.fail("the verified attachment was decoded again")

    monkeypatch.setattr(overlap_files, "read_bytes", tracked_read)
    monkeypatch.setattr(overlap_files, "_decode_overlap_result", unexpected_decode)
    edges = EdgeSet({("a", "b"): record})
    write_overlap_index(tmp_path, path.parent, edges, {}, {})
    write_overlap_index(tmp_path, path.parent, edges, {}, {})
    assert reads == [path.resolve(), path.resolve()]


def test_index_publication_refuses_attachment_named_for_another_pair(tmp_path, saved_overlap):
    path, result = saved_overlap
    different = path.parent / overlap_attachment_name("a", "c")
    receipt = write_overlap_result(different, result)
    pair = "a", "b"
    edges = EdgeSet({pair: EdgeRecord(*pair, "ok", result=result, result_file=different, result_receipt=receipt)})
    with pytest.raises(CalculationRefused, match="belongs to a different overlap pair"):
        write_overlap_index(tmp_path, path.parent, edges, {}, {})
    assert not (path.parent / "index.json").exists()


@pytest.mark.parametrize("binding", ["current", "old-only", "old receipt only", "no receipt", "reversed", "symlink"])
def test_all_current_readers_require_the_attachment_named_for_the_ordered_pair(tmp_path, saved_overlap, binding):
    path, result = saved_overlap
    pair = "a", "b"
    settings = RegistrationParams()
    index = path.parent / "index.json"
    scans = load_scans(tmp_path)
    write_overlap_index(tmp_path, path.parent, EdgeSet({pair: EdgeRecord(*pair, "ok", result=result, result_file=path)}),
                        {}, overlap_conditions(settings))
    saved = read_record(index, EDGES)
    old = path.with_name("a__b.npz")
    different = np.eye(4)
    different[0, 3] = 25.
    other = replace(result, transform=different)
    write_overlap_result(old, other)
    if binding == "current":
        attached = (old, path)
    elif binding == "old-only":
        path.unlink()
        attached = (old,)
    elif binding == "old receipt only":
        attached = (old,)
    elif binding == "reversed":
        reversed_path = path.with_name(overlap_attachment_name(*pair[::-1]))
        path.rename(reversed_path)
        attached = (reversed_path,)
    elif binding == "symlink":
        path.unlink()
        path.symlink_to(old)
        attached = (path,)
    else:
        attached = ()
    inputs = record_inputs(tmp_path, {file: file.read_bytes() for file in attached})
    write_record(index, EDGES, saved["body"], root=tmp_path, inputs=inputs)
    before = {file: file.read_bytes() for file in path.parent.iterdir()}

    browser = load_edges_for_browser(tmp_path, scans).records[pair]
    indexed = indexed_edges(tmp_path, scans)[1].records[pair]
    if binding == "current":
        required = load_edges(tmp_path, scans, required_for=settings).records[pair]
        for record in (browser, indexed, required):
            assert record.attachment_valid and record.result_file == path
            assert np.array_equal(record.result.transform, result.transform)
    else:
        expected = ("points to a different overlap attachment" if binding == "symlink"
                    else "does not bind the current overlap attachment")
        for record in (browser, indexed):
            assert not record.attachment_valid and record.result is None
            assert expected in record.message
        with pytest.raises(CalculationRefused, match=expected):
            load_edges(tmp_path, scans, required_for=settings)

    edges = EdgeSet({pair: EdgeRecord(*pair, "ok", result=other, result_file=old)})
    with pytest.raises(CalculationRefused, match="belongs to a different overlap pair"):
        write_overlap_index(tmp_path, path.parent, edges, {}, overlap_conditions(settings))
    assert {file: file.read_bytes() for file in path.parent.iterdir()} == before
