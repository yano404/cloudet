"""Identify reusable computations from their values and input versions."""

from collections.abc import Mapping

from cloudet.data.files import json_digest


def operation_result_key(kind: str, values: Mapping, input_versions: Mapping, *,
                         calculation_version: int, targets=(), creates=()) -> str:
    """Hash the calculation's values independently of when or whether it was recorded."""
    calculation = {"kind": kind, "targets": list(targets), "values": dict(values), "creates": list(creates)}
    return json_digest({"operation": calculation, "inputs": dict(input_versions),
                        "calculation_version": calculation_version})
