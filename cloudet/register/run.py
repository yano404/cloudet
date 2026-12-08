"""Register the scans of a multi-scan project: ICP edges, then the joint adjustment.

GUI-independent (the Registration panel and ``cloudet register`` call these). This module gathers
the public names of the modules that do the work, by role:

* :mod:`cloudet.data.registration_files`: where the files are; the saved adjustment read back;
* :mod:`cloudet.register.overlaps`: ICP edges, computed and cached;
* :mod:`cloudet.register.adjustment_inputs`: what an adjustment is computed from;
* :mod:`cloudet.register.results`: adjusting, saving, the previous adjustment;
* :mod:`cloudet.register.loo`: the exact leave-one-out check.

Files::

    <root>/registration/
      markers.json           marker observations (input)
      edges/index.json       every pair tried: status, statistics, cache key
      edges/<a>__<b>.npz     ICP result of a pair (information without surface error)
      transforms.json        per-scan transforms and the adjustment report
      covariance.npz         posterior covariance of that adjustment
      transforms_<name>.json, covariance_<name>.npz   an adjustment kept for comparison
      previous/              the adjustment before the last Adjust (one generation; Restore swaps)
      leave_one_out.json     the last Check (of the adjustment whose id it names)
    <root>/scans/<id>/cache/register_*.npy   thinned cloud used by ICP

Transforms map exported coordinates into the common frame: ``x_registered = T @ x_exported``.
"""

from __future__ import annotations

from cloudet.register.adjust import UndeterminedScans
from cloudet.data.registration_files import (
    TRANSFORMS_VERSION,
    registration_dir,
    edges_dir,
    transforms_path,
    covariance_path,
    perfect_photogrammetry_path,
    load_registration,
    load_transforms,
)
from cloudet.register.overlaps import (
    EDGES_VERSION,
    EDGE_KEYS,
    Progress,
    EdgeRecord,
    EdgeSet,
    voxel_downsample,
    estimate_overlap,
    edge_key,
    read_index,
    load_edges,
    compute_edges,
)
from cloudet.register.adjustment_inputs import (
    STICKER_CLASS_KEY,
    OBSERVATION_KINDS,
    observation_kinds,
    kinds_text,
    accepted_edges,
    edge_acceptance,
    edge_exclusions_in_use,
    exclusions_for,
    inputs_in_use,
    PHOTO_REFERENCE,
    reference_text,
    photogrammetry_reference_problem,
    AdjustmentInputs,
    adjustment_inputs,
    in_use,
    edge_pairs_in_use,
    with_sticker_sigmas,
    held_classes,
)
from cloudet.register.results import (
    RegistrationResult,
    adjust_project,
    previous_dir,
    pending_previous,
    recover_previous,
    has_previous,
    load_previous,
    restore_previous,
    save_registration,
)
from cloudet.register.loo import (
    LEAVE_ONE_OUT_FILE,
    LEAVE_ONE_OUT_VERSION,
    leave_one_out_path,
    leave_one_out,
    load_leave_one_out,
)

__all__ = [
    "UndeterminedScans",
    "TRANSFORMS_VERSION",
    "registration_dir",
    "edges_dir",
    "transforms_path",
    "covariance_path",
    "perfect_photogrammetry_path",
    "load_registration",
    "load_transforms",
    "EDGES_VERSION",
    "EDGE_KEYS",
    "Progress",
    "EdgeRecord",
    "EdgeSet",
    "voxel_downsample",
    "estimate_overlap",
    "edge_key",
    "read_index",
    "load_edges",
    "compute_edges",
    "STICKER_CLASS_KEY",
    "OBSERVATION_KINDS",
    "observation_kinds",
    "kinds_text",
    "accepted_edges",
    "edge_acceptance",
    "edge_exclusions_in_use",
    "exclusions_for",
    "inputs_in_use",
    "PHOTO_REFERENCE",
    "reference_text",
    "photogrammetry_reference_problem",
    "AdjustmentInputs",
    "adjustment_inputs",
    "in_use",
    "edge_pairs_in_use",
    "with_sticker_sigmas",
    "held_classes",
    "RegistrationResult",
    "adjust_project",
    "previous_dir",
    "pending_previous",
    "recover_previous",
    "has_previous",
    "load_previous",
    "restore_previous",
    "save_registration",
    "LEAVE_ONE_OUT_FILE",
    "LEAVE_ONE_OUT_VERSION",
    "leave_one_out_path",
    "leave_one_out",
    "load_leave_one_out",
]
