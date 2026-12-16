"""Report saved input metadata when a project record cannot be read."""

import pytest

from cloudet.cli import main
from cloudet.data.input_versions import INPUTS
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.data.solutions import record_solution, save_solution


@pytest.mark.parametrize("contents", [b"[]", b'{"body":[]}'])
def test_reports_unreadable_index(tmp_path, capsys, contents):
    save_scans(tmp_path, ScanSet([Scan("a", "a.ply", fixed=True)]))
    save_solution(tmp_path, record_solution("s0001", {}, adjustment_id="saved", inputs_unknown=True))
    index = tmp_path / INPUTS["overlaps"] / "index.json"
    index.parent.mkdir(parents=True)
    index.write_bytes(contents)

    assert main(["objects", str(tmp_path)]) == 0

    report = capsys.readouterr().out
    assert "unreadable" in report and "overlaps" in report
    assert index.read_bytes() == contents
