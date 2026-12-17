"""Read the same dedicated Pick format from Objects and Find records."""

import numpy as np
import pytest

from cloudet.data.face_acquisition import face_acquisition_path, load_face_acquisition
from cloudet.data.object_storage import load_object_listing, load_objects, objects_path
from cloudet.measure.find_faces import find_faces
from tests.support.survey_testbed import photogrammetry_search_project, picked_project


@pytest.mark.parametrize("catalogue", ["objects", "find"])
def test_pick_attachments_validate_original_rows(tmp_path, catalogue):
    if catalogue == "objects":
        picked_project(tmp_path)
        folder = objects_path(tmp_path).parent

        def read_source(*, listing):
            objects = load_object_listing(tmp_path) if listing else load_objects(tmp_path)
            return objects.face("front").sources[0]

    else:
        photogrammetry_search_project(tmp_path)
        found = find_faces(tmp_path, cancelled=lambda: False, progress=lambda *_: None)
        assert found.faces["top"].scans == ("first", "second")
        folder = face_acquisition_path(tmp_path, found.solution).parent

        def read_source(*, listing):
            result = load_face_acquisition(tmp_path, found.solution, listing=listing)
            return result.faces["top"].sources[0]

    source = read_source(listing=False)
    path = folder / source.attachment.file
    valid = path.read_bytes()
    points = source.region
    assert len(points) > 2 and points.dtype == np.int64

    for array, message in (
        (np.asarray(points[0]), "a pick's region is vertex numbers"),
        (points[::-1], "not the one objects.json was written with"),
        (np.r_[points, points[-1]], "not the one objects.json was written with"),
    ):
        np.save(path, array)
        assert read_source(listing=True).point_count == len(points)
        assert read_source(listing=True).region is None
        damaged = path.read_bytes()
        with pytest.raises(ValueError, match=message):
            read_source(listing=False)
        assert path.read_bytes() == damaged

    with path.open("wb") as handle:
        np.savez(handle, points=points)
    assert read_source(listing=True).region is None
    archived = path.read_bytes()
    with pytest.raises(ValueError, match="could not read the Pick region"):
        read_source(listing=False)
    assert path.read_bytes() == archived

    path.write_bytes(valid)
    np.testing.assert_array_equal(read_source(listing=False).region, points)
