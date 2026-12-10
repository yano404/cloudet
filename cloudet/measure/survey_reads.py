"""Record and verify the files actually read for a Measure result."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from cloudet.data.files import content_digest, file_digest_if_readable
from cloudet.data.records import record_inputs
from cloudet.measure.measurement_errors import InvalidMeasurement


@dataclass(frozen=True)
class SurveyReadSet:
    """The record bytes used by Measure, including recipes outside the project."""

    root: Path
    records: Mapping[Path, bytes | None]

    def provenance(self):
        """Describe the versions in the saved result's provenance header."""
        return record_inputs(self.root, self.records)

    def require_current(self):
        """Refuse publication if a file used by this measurement no longer matches."""
        for path, contents in self.records.items():
            if contents is None:
                unchanged = not path.exists()
            else:
                unchanged = file_digest_if_readable(path) == content_digest(contents)
            if not unchanged:
                raise InvalidMeasurement(f"{path.name} changed during Measure; its result was not saved")
