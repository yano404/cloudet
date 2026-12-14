"""Keep the before and after matching of an explicit Register action."""

from dataclasses import dataclass, replace

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.files import project_writer, remove_file
from cloudet.data.operations.operation_history import OperationHistory, read_operation_history
from cloudet.data.operations.operation_updates import publish_operations, record_operation_undo
from cloudet.data.photo_matches import load_matches, match_document, matches_from_document, matches_path, save_matches


def matching_action(operation, before, after):
    """Attach the exact result of the pairing before and after the action."""
    return replace(operation, values={**operation.values, "matching": {
        "before": None if before is None else match_document(before), "after": match_document(after),
    }})


def is_matching_edit(operation):
    """Recognize a matching edit with enough saved evidence to undo it."""
    return operation.kind.startswith("register.match.") and "matching" in operation.values


@dataclass(frozen=True)
class MatchingUndo:
    """Restore the pairing in effect immediately before this saved edit."""

    operation_id: str

    def __call__(self, root):
        with project_writer(root):
            history = read_operation_history(root) or OperationHistory()
            reversal = record_operation_undo(history, self.operation_id, is_matching_edit)
            action = history.through(self.operation_id).operations[-1]
            values = action.values["matching"]
            current = load_matches(root)
            if current is None or _match_values(match_document(current)) != _match_values(values["after"]):
                raise CalculationRefused("The sticker matching changed after this edit.")
            path = matches_path(root)
            with publish_operations(root, history, (reversal,), (path,)) as provenance:
                if values["before"] is None:
                    remove_file(path)
                    return None
                restored = matches_from_document(values["before"])
                save_matches(root, restored, inputs=(provenance,))
                return restored


def _match_values(document):
    return {key: value for key, value in document.items() if key != "edits"}
