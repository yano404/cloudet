"""Record a manually requested network check with the values it used."""

import math
from dataclasses import asdict
from pathlib import Path

import numpy as np

from cloudet.data.files import capture_reads, project_writer
from cloudet.data.input_versions import InputSnapshot
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.data.records import record_inputs
from cloudet.register.precheck import precheck


def _precheck_record_values(value):
    if isinstance(value, dict):
        return {key: _precheck_record_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_precheck_record_values(item) for item in value]
    if isinstance(value, np.ndarray):
        return _precheck_record_values(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def run_recorded_precheck(root, params, *, face_cache=None, cancelled=None):
    """Record an explicit network check with its actual input versions and result."""
    with capture_reads(include_missing=True) as records:
        result = precheck(root, params, face_cache=face_cache, cancelled=cancelled)
    if cancelled is not None and cancelled():
        return result
    with project_writer(root):
        InputSnapshot(Path(root), records).require_current()
        operation = record_operation("register.precheck", values={
            "settings": asdict(params), "inputs": record_inputs(root, records),
            "result": _precheck_record_values(asdict(result)),
        })
        with publish_project_actions(root, (operation,), ()):
            return result
