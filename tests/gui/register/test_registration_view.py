"""Read the stored placement at the registration snapshot boundary."""

import numpy as np

from cloudet.data.formats import TRANSFORMS, store_payload
from cloudet.data.registration_files import transforms_path
from cloudet.data.scans import Scan, ScanSet
from cloudet.gui import registration_read


def test_snapshot_reads_active_fit_once(tmp_path, monkeypatch):
    """A snapshot loads the active registration once."""
    placement = {"adjustment_id": "used", "transforms": {"scan": np.eye(4).tolist()}, "converged": True}
    store_payload(transforms_path(tmp_path), TRANSFORMS, placement, root=tmp_path)
    scans = ScanSet([Scan("scan", "scan.ply", fixed=True)])
    loads = []
    load = registration_read.load_registration

    def record_load(project):
        loads.append(project)
        return load(project)

    monkeypatch.setattr(registration_read, "load_registration", record_load)

    snapshot = registration_read.read_registration_view(tmp_path, scans, None)

    assert snapshot.identity == "used"
    assert loads == [tmp_path]
