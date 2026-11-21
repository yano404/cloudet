"""GUI-free ScanSessionStore: edit persistence, empty vs unread, phases."""

from __future__ import annotations

import copy

import numpy as np

from cloudet.project.session import ScanSessionStore
from cloudet.registration.multiscan import (
    PHASE_MEASURE,
    PHASE_REGISTER,
    groups_fingerprint,
)


def _group(gid: int = 0, name: str = "G0", *, n_idx: int = 3) -> dict:
    return {
        "id": gid,
        "name": name,
        "indices": np.arange(n_idx, dtype=np.int64),
        "fit": {"planes": [], "circles": []},
    }


def test_edit_survives_switch_away_and_back():
    store = ScanSessionStore()
    g_a = [_group(0, "A")]
    fp_a = groups_fingerprint(g_a)
    store.put("scan_a", g_a, disk_fp=fp_a)

    g_a2 = [_group(0, "A-edited")]
    store.put("scan_a", g_a2, disk_fp=fp_a)  # still unsaved vs disk
    store.put("scan_b", [], disk_fp=groups_fingerprint([]))

    back = store.get("scan_a")
    assert back is not None
    assert back.groups[0]["name"] == "A-edited"
    assert store.is_dirty("scan_a")


def test_clear_all_stays_empty_and_dirty_across_switch():
    store = ScanSessionStore()
    g_a = [_group(0, "A")]
    fp_disk = groups_fingerprint(g_a)
    store.put("scan_a", g_a, disk_fp=fp_disk)
    store.put("scan_a", [], disk_fp=fp_disk)  # user deleted all
    store.put("scan_b", [_group(1, "B")], disk_fp=groups_fingerprint([_group(1, "B")]))

    back = store.get("scan_a")
    assert back is not None
    assert back.groups == []
    assert store.is_dirty("scan_a")
    assert "scan_a" in store.dirty_sids()


def test_mark_saved_clears_dirty():
    store = ScanSessionStore()
    g = [_group(0, "A")]
    store.put("scan_a", g, disk_fp=groups_fingerprint([]))  # dirty vs empty disk
    assert store.is_dirty("scan_a")
    store.mark_saved("scan_a", g)
    assert not store.is_dirty("scan_a")
    assert store.dirty_sids() == []


def test_discard_makes_unread():
    store = ScanSessionStore()
    g = [_group(0, "A")]
    store.put("scan_a", g, disk_fp=groups_fingerprint([]))
    assert store.has("scan_a")
    store.discard("scan_a")
    assert not store.has("scan_a")
    assert store.get("scan_a") is None
    assert not store.is_dirty("scan_a")


def test_discard_dirty_only_drops_dirty_entries():
    store = ScanSessionStore()
    clean = [_group(0, "C")]
    dirty = [_group(1, "D")]
    store.put("clean", clean, disk_fp=groups_fingerprint(clean))
    store.put("dirty", dirty, disk_fp=groups_fingerprint([]))
    dropped = store.discard_dirty()
    assert dropped == ["dirty"]
    assert store.has("clean")
    assert not store.has("dirty")


def test_register_and_measure_do_not_mix():
    store = ScanSessionStore(phase=PHASE_REGISTER)
    g_reg = [_group(0, "Reg")]
    store.put("scan_a", g_reg, disk_fp=groups_fingerprint(g_reg))
    store.set_phase(PHASE_MEASURE)
    assert not store.has("scan_a")
    g_meas = [_group(0, "Meas")]
    store.put("scan_a", g_meas, disk_fp=groups_fingerprint(g_meas))
    store.set_phase(PHASE_REGISTER)
    assert store.get("scan_a").groups[0]["name"] == "Reg"
    store.set_phase(PHASE_MEASURE)
    assert store.get("scan_a").groups[0]["name"] == "Meas"


def test_queries_do_not_mutate_store():
    store = ScanSessionStore()
    g = [_group(0, "A")]
    store.put("scan_a", g, disk_fp=groups_fingerprint([]))
    before = copy.deepcopy(store.get("scan_a").groups)
    for _ in range(5):
        assert store.is_dirty("scan_a")
        assert store.dirty_sids() == ["scan_a"]
        assert store.has("scan_a")
        assert store.get("scan_a") is not None
    after = store.get("scan_a").groups
    assert after[0]["name"] == before[0]["name"]
    assert len(after) == len(before)


def test_live_groups_override_for_open_scan_without_writing():
    store = ScanSessionStore()
    g_stored = [_group(0, "Stored")]
    fp = groups_fingerprint(g_stored)
    store.put("scan_a", g_stored, disk_fp=fp)
    live = [_group(0, "Live")]
    assert store.is_dirty(
        "scan_a", live_groups=live, live_disk_fp=fp
    )
    # Store still has the committed copy.
    assert store.get("scan_a").groups[0]["name"] == "Stored"
    assert store.dirty_sids(live_sid="scan_a", live_groups=live, live_disk_fp=fp) == [
        "scan_a"
    ]


def test_unread_is_not_dirty():
    store = ScanSessionStore()
    assert not store.has("never")
    assert not store.is_dirty("never")
    assert store.dirty_sids() == []


def test_empty_matching_disk_is_clean():
    store = ScanSessionStore()
    empty_fp = groups_fingerprint([])
    store.put("scan_a", [], disk_fp=empty_fp)
    assert store.has("scan_a")
    assert not store.is_dirty("scan_a")
