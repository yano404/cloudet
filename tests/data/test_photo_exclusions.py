"""Object membership and saved photogrammetry exclusions."""


from cloudet.cli import main
from cloudet.data.formats import OBJECTS, SETTINGS, store_payload
from cloudet.data.object_faces import Face, Obj
from cloudet.data.objects import Objects
from cloudet.data.object_storage import save_objects
from cloudet.data.photo_exclusions import excluded_photo_points
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry
from cloudet.data.settings import load_settings
from cloudet.data.records import UnsupportedRecord
from cloudet.migrate.project_formats import migrate_project
from tests.support.project_records import write_project_record
from cloudet.data.input_versions import InputSnapshot, observation_version_changes
from cloudet.data.files import capture_reads
import pytest


@pytest.fixture
def catalog(tmp_path):
    names = ("ZBOXL11", "ZBOXR22", "ZRAILT11")
    save_photogrammetry(tmp_path, PhotoSet([PhotoPoint(name, (0., 0., 0.)) for name in names]))
    save_objects(tmp_path, Objects([
        Obj("box", "Box", faces=[Face("side", "Side", photo=names[:2])]),
        Obj("rail", "Rail", faces=[Face("blank", "Blank")]),
    ]))
    return tmp_path


def test_old_group_matches_exact_object(catalog):
    """Earlier group resolves only to an exact object."""
    write_project_record(catalog / "settings.json", SETTINGS, {"registration": {"photogrammetry_exclude": "ZBOX"}})

    migrate_project(catalog)
    settings = load_settings(catalog)
    assert settings.registration.photogrammetry_exclude == ("box",)
    assert set(excluded_photo_points(catalog, settings.registration.photogrammetry_exclude)) == {"ZBOXL11", "ZBOXR22"}


def test_unmatched_group_keeps_points(catalog):
    """Unmapped group leaves its points enabled."""
    write_project_record(catalog / "settings.json", SETTINGS, {"registration": {"photogrammetry_exclude": "ZRAIL"}})
    warnings = []

    migrate_project(catalog)
    settings = load_settings(catalog, warn=warnings.append)

    assert settings.registration.photogrammetry_exclude == ()
    assert settings.registration.unmapped_photogrammetry_groups == ("ZRAIL",)
    assert any("ZRAIL" in warning for warning in warnings)


def test_reading_old_setting_is_read_only(catalog):
    """Loading an earlier setting is read only."""
    path = catalog / "settings.json"
    write_project_record(path, SETTINGS, {"registration": {"photogrammetry_exclude": "ZBOX,ZRAIL"}})
    before = path.read_bytes()

    with pytest.raises(UnsupportedRecord, match="cloudet migrate"):
        load_settings(catalog)

    assert path.read_bytes() == before


def test_rename_keeps_excluded_id(catalog):
    """Saved ids stay selected after an object rename."""
    write_project_record(catalog / "settings.json", SETTINGS, {"registration": {"photogrammetry_exclude": "ZBOX"}})
    migrate_project(catalog)
    save_objects(catalog, Objects([Obj("box", "Housing", faces=[Face("side", "Side", photo=("ZBOXL11",))])]))

    settings = load_settings(catalog)

    assert excluded_photo_points(catalog, settings.registration.photogrammetry_exclude) == {"ZBOXL11": "Housing"}


def test_a_missing_cli_object_is_refused(catalog, capsys):
    assert main(["register", str(catalog), "--adjust-only", "--exclude-photogrammetry", "Housing"]) == 1

    assert "No object named 'Housing'" in capsys.readouterr().err


def test_membership_invalidates_inputs(catalog):
    """A change in membership invalidates the observation snapshot."""
    with capture_reads(include_missing=True) as records:
        excluded_photo_points(catalog, ("box",))
    snapshot = InputSnapshot(catalog, records)
    save_objects(catalog, Objects([Obj("box", "Box", faces=[Face("side", "Side", photo=("ZRAILT11",))])]))

    assert observation_version_changes(catalog, snapshot.observation_versions()) == {
        "objects/objects.json": "changed",
    }


def test_ambiguous_earlier_group_is_unmapped(catalog):
    store_payload(catalog / "objects" / "objects.json", OBJECTS, {"objects": [
        {"id": name, "name": name, "faces": [{"photo": ["ZBOXL11", "ZBOXR22"]}]}
        for name in ("Box", "Housing")
    ]})
    write_project_record(catalog / "settings.json", SETTINGS, {"registration": {"photogrammetry_exclude": "ZBOX"}})

    migrate_project(catalog)
    assert load_settings(catalog).registration.unmapped_photogrammetry_groups == ("ZBOX",)
