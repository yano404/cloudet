"""Test omitted observations against a solved adjustment."""

from cloudet.register.adjustment_diagnostics import Adjustment
from cloudet.register.adjustment_observations import EdgeObservation, MarkerObservation
from cloudet.register.observation_linearization import EDGES, PHOTO
from cloudet.register.photogrammetry_model import PhotogrammetryObservations


class ObservationPrediction:
    """A prediction from the solution and the noise scales used to estimate it."""

    def __init__(self, adjustment: Adjustment, default_scales=None):
        self.solution = adjustment.solution
        self.scales = {kind: stats.weight_scale for kind, stats in adjustment.classes.items()}
        self.default_scales = {} if default_scales is None else default_scales
        self.photogrammetry = next((observation for observation in adjustment.kinds
                                    if isinstance(observation, PhotogrammetryObservations) and observation.k), None)

    def _scale(self, kind):
        return self.scales.get(kind, self.default_scales.get(kind, 1.0))

    def overlap_test(self, edge):
        """Test an omitted overlap using the predicted relative pose."""
        return EdgeObservation(edge).prediction_test(self.solution, self._scale(EDGES))

    def photo_test(self, marker, observations, point_index):
        """Test the omitted photo point against its corresponding sticker."""
        if self.photogrammetry is None:
            return None
        xyz, covariance = photo_point(observations, point_index)
        return self.photogrammetry.point_prediction_test(self.solution, marker, xyz, covariance, self._scale(PHOTO))

    def marker_test(self, observed: MarkerObservation, photo_point=None):
        """Test a marker, using a photogrammetry point if the caller supplied one."""
        photo = None if photo_point is None else self.photogrammetry
        return observed.prediction_test(self.solution, self.scales, photo, photo_point)


def photo_point(observations, index):
    """Return one point's coordinates and covariance in the photogrammetry frame."""
    rows = slice(3 * index, 3 * index + 3)
    return observations.xyz[index], observations.covariance[rows, rows]
