"""Capture the point files that give acquired vertex numbers their meaning."""

from dataclasses import dataclass

from cloudet.data.survey.point_inputs import PointFile, capture_point_files, point_content_version, point_files_version


@dataclass(frozen=True)
class AcquisitionScans:
    """Resolved scan paths and the file versions from one placement."""

    sources: tuple[PointFile, ...]
    stat_token: str

    @classmethod
    def capture_placed_files(cls, root, scans, placed):
        """Resolve each enabled, placed scan once without reading point data."""
        sources = capture_point_files(root, scans, placed)
        return cls(sources, point_files_version(sources))

    def for_fit(self, pairs, *, uses_find):
        """Select the actual fit inputs, keeping the whole placement when Find was used."""
        if uses_find:
            return self
        scan_ids = {source.scan for _, face in pairs for source in face.sources}
        selected = tuple(source for source in self.sources if source.scan in scan_ids)
        return AcquisitionScans(selected, point_files_version(selected))

    @property
    def cloud_paths(self):
        """Use the captured paths for the search itself."""
        return {source.scan: source.path for source in self.sources}

    def cloud_content_version(self, root, *, cancelled=None, remember=False):
        """Identify each scan's point data independently of its path and file metadata."""
        return point_content_version(root, self.sources, cancelled=cancelled, remember=remember)

    def verify_cloud_versions(self, action="Find"):
        """Refuse to publish numbers read from a different source file."""
        for source in self.sources:
            source.require_same_point_version(action)
