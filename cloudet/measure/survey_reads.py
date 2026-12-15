"""Record and verify the files actually read for a Measure result."""

from collections.abc import Mapping
from dataclasses import dataclass
from os.path import relpath
from pathlib import Path

from cloudet.data.files import content_digest, file_digest_if_readable
from cloudet.data.input_versions import measurement_provenance
from cloudet.data.records import record_inputs
from cloudet.data.scans import scans_path
from cloudet.measure.acquisition_scans import AcquisitionScans
from cloudet.data.survey.measurement_errors import InvalidMeasurement


@dataclass(frozen=True)
class RecipeLocation:
    """The chosen path and the file it named when Measure started."""

    selected: Path
    target: Path

    @classmethod
    def capture(cls, path: Path):
        """Resolve a selection without dropping the path that the caller chose."""
        selected = path.absolute()
        try:
            target = selected.resolve()
        except (OSError, RuntimeError) as error:
            raise InvalidMeasurement(f"could not resolve recipe {selected}: {error}") from error
        return cls(selected, target)

    def require_current(self):
        """Refuse a result for an input selected through a retargeted link."""
        try:
            unchanged = self.selected.resolve() == self.target
        except (OSError, RuntimeError):
            unchanged = False
        if not unchanged:
            raise InvalidMeasurement(
                f"{self.selected.name} changed its target during Measure; its result was not saved"
            )


@dataclass(frozen=True)
class SurveyReadSet:
    """The record bytes used by Measure, including recipes outside the project."""

    root: Path
    records: Mapping[Path, bytes | None]
    recipe: RecipeLocation | None = None
    cloud_files: AcquisitionScans | None = None

    def provenance(self):
        """Describe the versions in the saved result's provenance header."""
        return record_inputs(self.root, self.records)

    def measurement_inputs(self):
        """Record values used for freshness checks and the original recipe selection."""
        versions = measurement_provenance(self.root, self.records)
        for version in versions:
            if self.recipe is not None and version["path"] == Path(relpath(self.recipe.target, self.root)).as_posix():
                version["recipe_selection"] = Path(relpath(self.recipe.selected, self.root)).as_posix()
            if self.cloud_files is not None and self.root / version["path"] == scans_path(self.root):
                version["scan_input_version"] = self.cloud_files.cloud_content_version(self.root)
                version["placed_scans"] = [source.scan for source in self.cloud_files.sources]
        return versions

    def require_current(self):
        """Refuse publication if a file used by this measurement no longer matches."""
        for path, contents in self.records.items():
            if contents is None:
                unchanged = not path.exists()
            else:
                unchanged = file_digest_if_readable(path) == content_digest(contents)
            if not unchanged:
                raise InvalidMeasurement(f"{path.name} changed during Measure; its result was not saved")
        if self.recipe is not None:
            self.recipe.require_current()
        if self.cloud_files is not None:
            self.cloud_files.verify_cloud_versions("Measure")
