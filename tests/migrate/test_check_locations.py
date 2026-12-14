"""Verify that earlier checks are indexed without replacing their originals."""

from cloudet.data.checks import check_for_adjustment, leave_one_out_path
from cloudet.data.formats import CHECK, store_payload
from cloudet.data.registration_files import CHECK_FILENAME, registration_dir
from cloudet.migrate.project_formats import migrate_project


def test_found_only_after_copy(project_root):
    source = registration_dir(project_root) / CHECK_FILENAME
    old = {"version": 1, "adjustment_id": "earlier", "checks": {"marker": {"p": 0.02}}}
    store_payload(source, CHECK, old, root=project_root)
    target = leave_one_out_path(project_root, "earlier")
    original = source.read_bytes()

    assert check_for_adjustment(project_root, "earlier") is None
    assert migrate_project(project_root, dry_run=True) == [str(target)]
    assert not target.exists()

    assert migrate_project(project_root) == [str(target)]
    assert check_for_adjustment(project_root, "earlier") == old
    assert source.read_bytes() == original
    assert migrate_project(project_root) == []


def test_keeps_existing_index_entry(project_root):
    adjustment = "current"
    source = registration_dir(project_root) / CHECK_FILENAME
    target = leave_one_out_path(project_root, adjustment)
    store_payload(source, CHECK, {"adjustment_id": adjustment, "checks": {"marker": {"p": 0.02}}},
                  root=project_root)
    store_payload(target, CHECK, {"adjustment_id": adjustment, "checks": {"marker": {"p": 0.7}}},
                  root=project_root)

    assert migrate_project(project_root) == []
    assert check_for_adjustment(project_root, adjustment)["checks"]["marker"]["p"] == 0.7
