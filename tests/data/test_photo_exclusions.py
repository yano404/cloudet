"""Object membership and saved photogrammetry exclusions."""


from cloudet.cli import main
from cloudet.data.formats import SETTINGS
from cloudet.data.object_faces import Face, Obj
from cloudet.data.objects import Objects
from cloudet.data.object_storage import save_objects
from cloudet.data.photo_exclusions import excluded_photo_points
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry
from cloudet.data.settings import CloudetSettings, RegistrationParams, load_settings, save_settings
from cloudet.data.records import UnsupportedRecord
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


def test_reading_old_setting_is_read_only(catalog):
    """Loading an earlier setting is read only."""
    path = catalog / "settings.json"
    write_project_record(path, SETTINGS, {"registration": {"photogrammetry_exclude": "ZBOX,ZRAIL"}})
    before = path.read_bytes()

    with pytest.raises(UnsupportedRecord, match="unsupported settings format"):
        load_settings(catalog)

    assert path.read_bytes() == before


def test_rename_keeps_excluded_id(catalog):
    """Saved ids stay selected after an object rename."""
    settings = CloudetSettings(registration=RegistrationParams(photogrammetry_exclude=("box",)))
    save_settings(catalog, settings)
    save_objects(catalog, Objects([Obj("box", "Housing", faces=[Face("side", "Side", photo=("ZBOXL11",))])]))

    settings = load_settings(catalog)

    assert settings.registration.photogrammetry_exclude == ("box",)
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
