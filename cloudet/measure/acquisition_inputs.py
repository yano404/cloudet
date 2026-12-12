"""Track the assigned photos and sticker links that can change automatic faces."""

from collections import defaultdict
from dataclasses import asdict, dataclass

from cloudet.data.markers import load_markers
from cloudet.data.photo_matches import load_matches
from cloudet.data.photogrammetry import load_photogrammetry
from cloudet.data.settings import CloudetSettings, load_settings
from cloudet.measure.adjusted_photogrammetry import resolve_adjusted_photogrammetry


def placed_photo_points(root, snapshot):
    """Read enabled photo points in the saved adjustment's coordinate frame."""
    photos = load_photogrammetry(root)
    similarity = (snapshot.registration.get("photogrammetry") or {}).get("similarity")
    if photos is None or similarity is None:
        return {}
    adjusted = resolve_adjusted_photogrammetry(photos, snapshot, similarity)
    return {name: point.placed_xyz for name, point in adjusted.points.items() if point.observation.use}


@dataclass(frozen=True)
class AcquisitionInputs:
    """Inputs whose values determine automatically claimed points or Mark planes."""

    photos: dict
    paired_planes: dict
    settings: CloudetSettings

    @classmethod
    def read(cls, root, snapshot, objects, settings=None):
        """Capture only the settings, photos and pairings used by automatic discovery."""
        if settings is None:
            settings = load_settings(root)
        owners = {name: face.id for _, face in objects.faces() for name in face.photo if name not in face.excluded_photo}
        matches = load_matches(root)
        photos = {} if matches is None else {pair.marker: pair.photo for pair in matches.used_pairs()}
        by_plane = defaultdict(list)
        for row in load_markers(root) or ():
            if row.kind == "sticker" and row.plane_id is not None and row.marker in photos:
                photo = photos[row.marker]
                by_plane[(row.scan, row.plane_id)].append((photo, owners.get(photo), row.circle_index, row.marker))
        return cls(placed_photo_points(root, snapshot), dict(by_plane), settings)

    def for_face(self, face):
        """Collect the inputs to this face without depending on labels or manual regions."""
        names = sorted(name for name in face.photo if name not in face.excluded_photo)
        points = {name: self.photos[name].tolist() if name in self.photos else None for name in names}
        guides = [
            (scan, plane, sorted((row[0], row[1] or "", -1 if row[2] is None else row[2], row[3]) for row in paired))
            for (scan, plane), paired in sorted(self.paired_planes.items())
            if any(row[1] == face.id for row in paired)
        ]
        rules = self.settings.rules
        limits = (rules.pick_same_face_mm, rules.pick_angle_mrad, rules.circle_plane_mm, rules.circle_plane_deg)
        return {"photo_points": points, "paired_planes": guides, "search_limits": limits,
                "plane_detection": asdict(self.settings.detection)}
