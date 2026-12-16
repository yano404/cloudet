"""Convert verified file-metadata receipts into point content identities."""

from dataclasses import replace

from cloudet.data.operations.operation_history import OperationHistory
from cloudet.data.scans import load_scans
from cloudet.data.survey.point_inputs import POINT_CONTENT_RECEIPT, capture_point_files, point_content_version, point_files_version


class PointReceiptConversion:
    """Keep the same scan snapshot for all receipts in a conversion."""

    def __init__(self, root):
        self.root = root
        self._sources = {}
        self._converted = {}

    def upgrade_point_receipt(self, entry):
        """Convert a receipt only if the original file state can be verified."""
        if "scan_input_version" not in entry:
            return entry
        kind = entry.get("scan_version_kind")
        if kind not in (None, "file", "project-files"):
            return entry
        placed = entry.get("placed_scans")
        if not isinstance(placed, list) or any(not isinstance(name, str) for name in placed):
            if kind is not None:
                raise ValueError("The older point-file receipt does not identify its scans.")
            return entry
        selection = frozenset(placed)
        if selection not in self._sources:
            scans = load_scans(self.root)
            self._sources[selection] = () if scans is None else capture_point_files(self.root, scans, selection)
        sources = self._sources[selection]
        project = self.root if kind == "project-files" else None
        expected = entry["scan_input_version"]
        if ({source.scan for source in sources} != selection
                or point_files_version(sources, project=project) != expected):
            if kind is None:
                return entry  # An unlabelled receipt can already be a content hash.
            raise ValueError("The point-file state recorded by this project cannot be verified. "
                             "Run cloudet migrate in the project's original location.")
        if selection not in self._converted:
            self._converted[selection] = point_content_version(self.root, sources, require_readable=True)
        return {**entry, "scan_input_version": self._converted[selection], "scan_version_kind": POINT_CONTENT_RECEIPT}

    def verify_converted_sources(self):
        """Check that files used for the new receipts have not moved or changed."""
        for selection in self._converted:
            for source in self._sources[selection]:
                source.require_same_point_version("conversion")

    def upgrade_history_receipts(self, history):
        """Upgrade the point receipts without changing action identities or order."""
        actions = tuple(self._with_receipts(action) for action in history.operations)
        return OperationHistory(actions) if actions != history.operations else history

    def _with_receipts(self, action):
        old = action.values.get("survey_inputs")
        if not old:
            return action
        revised = [self.upgrade_point_receipt(entry) for entry in old]
        return replace(action, values={**action.values, "survey_inputs": revised}) if revised != old else action
