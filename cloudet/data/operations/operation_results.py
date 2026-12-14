"""Identify when a recorded operation can reuse a saved computation."""

from collections.abc import Mapping

from cloudet.data.files import json_digest
from cloudet.data.operations.operation_history import Operation


def operation_result_key(operation: Operation, input_versions: Mapping[str, str | None], *, calculation_version: int):
    """Identify the operation values and records the calculation depends on."""
    return json_digest({"operation": operation.calculation_values(), "inputs": dict(input_versions),
                        "calculation_version": calculation_version})
