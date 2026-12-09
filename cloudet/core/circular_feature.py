"""Circular step features on a planar face (protrusions or recesses).

A circular feature is a disc of diameter ``Φ`` whose surface sits at a
different height from the surrounding face: a sticker, a boss, a counterbore,
a shallow pocket. The signed height threshold selects the kind (positive =
protrusion, negative = recess).

The centre is estimated by *step classification*, not by fitting a rim:

1. A datum plane is refit on an annulus around the feature
   (``ring_inner_ratio``–``ring_outer_ratio`` × R), so the disc itself does not
   bias the height reference.
2. Points in a band around the nominal rim are classified as "feature"
   (signed height beyond the threshold) or "datum".
3. The centre maximises the agreement between that classification and a
   disc of radius ``R`` (grid search on a lattice fixed in the face's u–v
   frame; the reported centre is the centroid of the best-score plateau).

Everything is expressed in a :class:`FeatureFrame` (origin, in-plane axes,
normal) supplied by the caller, typically the supporting plane's u–v basis.
"""

from __future__ import annotations


__all__ = [
    "SIGMA_FLOOR_MM",
    "CircularFeatureFit",
    "CircularFeatureParams",
    "FaceCloud",
    "FeatureFrame",
    "detect_circular_features",
    "fit_circular_feature",
]


#: Finest centre lattice step; ``center_sigma_mm`` below it is not resolved.


from cloudet.core.circular_detection import detect_circular_features
from cloudet.core.circular_fitting import (
    CircularFeatureFit,
    CircularFeatureParams,
    FaceCloud,
    FeatureFrame,
    SIGMA_FLOOR_MM,
    _occupancy,
    fit_circular_feature,
    fit_ring_plane,
)
