"""Re-fit the network once for each observation omitted from Check."""

from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, replace
from enum import Enum
from multiprocessing import get_context
import os

import numpy as np

from cloudet.data.marker_types import STICKER_CLASS, reading_test_key
from cloudet.data.settings import RegistrationParams
from cloudet.register.adjustment_inputs import AdjustmentInputs
from cloudet.register.adjustment_diagnostics import Adjustment, OutlierTest
from cloudet.register.adjustment_observations import MarkerObservation
from cloudet.register.adjustment_types import AdjustOptions, AdjustmentCancelled
from cloudet.register.observation_prediction import ObservationPrediction, photo_point

MAX_CHECK_WORKERS = 4  # Leave processor capacity for the window and other apps.
_CHECK_NICE = 15  # Give interactive work priority over the refits.
_CANCEL_POLL_SECONDS = 0.05  # Bound the time before the coordinator signals its workers.


class RefitState(str, Enum):
    """The condition of the adjustment without the observation."""

    CONVERGED = "converged"
    NOT_CONVERGED = "not_converged"
    UNSOLVABLE = "unsolvable"


@dataclass(frozen=True)
class RefitOutcome:
    """The state of one refit and its test, if the fit supports one."""

    state: RefitState
    test: OutlierTest | None = None


@dataclass(frozen=True)
class OmittedObservation:
    """Locate an observation in the inputs and name its result row."""

    kind: str
    index: int
    key: str
    label: str

    @property
    def section(self):
        """Find the result section used by the Check record."""
        return self.kind if self.kind in ("edges", "photogrammetry") else "observations"


@dataclass(frozen=True)
class CheckRefits:
    """Keep the shared inputs and the starting solution for all the refits."""

    inputs: AdjustmentInputs
    used: RegistrationParams
    start: AdjustOptions
    markers: dict

    @classmethod
    def from_adjustment(cls, inputs, used, full):
        """Start each refit at the full adjustment, estimating the same cone shifts."""
        weights = {kind: stats.weight_scale for kind, stats in full.classes.items()}
        options = replace(inputs.options(used), initial_weights=weights, initial_transforms=full.transforms,
                          shift_positions=tuple(full.cone_shifts) if used.cone_position_shifts else None)
        markers = {(row.scan, row.marker, row.reading_id): row for row in full.kinds if isinstance(row, MarkerObservation)}
        return cls(inputs, used, options, markers)

    def evaluate(self, omission, cancelled):
        """Fit without the observation and test it against the fitted network."""
        if cancelled():
            raise AdjustmentCancelled
        if omission.kind == "edges":
            return self._overlap(omission.index, cancelled)
        if omission.kind == "photogrammetry":
            return self._photo(omission.key, cancelled)
        return self._marker(omission.index, cancelled)

    def _test_omission(self, cancelled, test, **remaining):
        try:
            result = replace(self.inputs, **remaining).adjust(self.used, options=self.start, cancelled=cancelled)
        except ValueError:
            return RefitOutcome(RefitState.UNSOLVABLE)
        if not result.converged:
            return RefitOutcome(RefitState.NOT_CONVERGED)
        return RefitOutcome(RefitState.CONVERGED, test(ObservationPrediction(result)))

    def _overlap(self, index, cancelled):
        edges = self.inputs.edges
        return self._test_omission(cancelled, lambda prediction: prediction.overlap_test(edges[index]),
                           edges=edges[:index] + edges[index + 1:])

    def _photo(self, name, cancelled):
        photo = self.inputs.photogrammetry
        index = photo.names.index(name)
        keep = [row for row in range(len(photo.names)) if row != index]
        rows = [3 * row + coordinate for row in keep for coordinate in range(3)]
        remaining = replace(photo, names=tuple(photo.names[row] for row in keep),
                            markers=tuple(photo.markers[row] for row in keep), xyz=photo.xyz[keep],
                            covariance=photo.covariance[np.ix_(rows, rows)])
        return self._test_omission(cancelled, lambda prediction: prediction.photo_test(photo.markers[index], photo, index),
                           photogrammetry=remaining)

    def _marker(self, index, cancelled):
        observations = self.inputs.markers.observations
        row = observations[index]
        remaining = replace(self.inputs.markers, observations=observations[:index] + observations[index + 1:])
        photo = self.inputs.photogrammetry
        point = photo_point(photo, photo.markers.index(row.marker)) if photo is not None and row.marker in photo.markers else None
        reading = self.markers[(row.scan, row.marker, row.reading_id)]
        return self._test_omission(cancelled, lambda prediction: prediction.marker_test(reading, point), markers=remaining)


def testable_observations(inputs, full: Adjustment, kinds):
    """Yield testable rows in the order used by the Check record."""
    photo = inputs.photogrammetry
    # Correlated photogrammetry points retain their grouped test from Adjust.
    if ("photogrammetry" in kinds and photo is not None and full.photogrammetry is not None
            and _block_diagonal(photo.covariance)):
        for index, row in enumerate(full.photogrammetry.residuals):
            yield OmittedObservation("photogrammetry", index, row.name, f"photogrammetry {row.name}")
    if inputs.markers is not None:
        testable = _marker_test_keys(full.observations)
        for index, row in enumerate(inputs.markers.observations):
            if not row.use or row.scan not in full.transforms:
                continue
            kind = "stickers" if row.kind == STICKER_CLASS else "cones"
            key = testable.get((row.scan, row.marker, row.reading_id))
            if kind in kinds and key is not None:
                yield OmittedObservation(kind, index, key, reading_test_key(row.scan, row.marker))
    if "edges" in kinds:
        testable = {(row.source, row.target) for row in full.edges if row.test is not None}
        for index, row in enumerate(inputs.edges):
            if (row.source, row.target) in testable:
                yield OmittedObservation("edges", index, f"{row.source}/{row.target}",
                                         f"edge {row.source}–{row.target}")


def _block_diagonal(covariance):
    off_diagonal = np.array(covariance, dtype=np.float64)
    for index in range(off_diagonal.shape[0] // 3):
        block = slice(3 * index, 3 * index + 3)
        off_diagonal[block, block] = 0.0
    return not np.any(off_diagonal)



def _marker_test_keys(observations):
    counts = Counter((row.scan, row.marker) for row in observations)
    return {(row.scan, row.marker, row.reading_id): reading_test_key(
                row.scan, row.marker, row.reading_id if counts[(row.scan, row.marker)] > 1 else "")
            for row in observations if row.test is not None}

def fixed_weight_tests(adjustment: Adjustment):
    """Index the full fit's linear leave-one-out tests by their saved names."""
    marker_keys = _marker_test_keys(adjustment.observations)
    tests = {("observations", marker_keys[(row.scan, row.marker, row.reading_id)]): row.test
             for row in adjustment.observations if row.test is not None}
    tests.update({("edges", f"{row.source}/{row.target}"): row.test
                  for row in adjustment.edges if row.test is not None})
    photo = adjustment.photogrammetry
    if photo is not None:
        tests.update({("photogrammetry", row.name): row.test for row in photo.residuals if row.test is not None})
    return tests


def refit_observations(refits, omissions, *, workers, cancelled, started, completed):
    """Return results in input order while reporting each completed refit."""
    total = len(omissions)
    completed(0, total)
    if cancelled():
        raise AdjustmentCancelled
    count = min(workers, total, MAX_CHECK_WORKERS)
    if count < 2:
        results = []
        for index, omission in enumerate(omissions):
            started(index, omission)
            results.append(refits.evaluate(omission, cancelled))
            completed(index + 1, total)
        return results
    return _parallel_refits(refits, omissions, count, cancelled, started, completed)


_worker_refits = None
_worker_cancel = None


def _initialize_worker(refits, cancel):
    global _worker_refits, _worker_cancel
    if hasattr(os, "getpriority") and os.getpriority(os.PRIO_PROCESS, 0) < _CHECK_NICE:
        os.setpriority(os.PRIO_PROCESS, 0, _CHECK_NICE)
    _worker_refits, _worker_cancel = refits, cancel


def _refit_on_worker(omission):
    return _worker_refits.evaluate(omission, _worker_cancel.is_set)


def _parallel_refits(refits, omissions, count, cancelled, started, completed):
    # Spawn avoids sharing the GUI threads or their native rendering state.
    context = get_context("spawn")
    stop = context.Event()
    with ProcessPoolExecutor(count, mp_context=context, initializer=_initialize_worker,
                             initargs=(refits, stop)) as pool:
        pending = {}
        jobs = iter(enumerate(omissions))
        results = [None] * len(omissions)
        done = 0

        def submit_next():
            next_job = next(jobs, None)
            if next_job is not None:
                index, omission = next_job
                started(index, omission)
                pending[pool.submit(_refit_on_worker, omission)] = index

        try:
            for _ in range(count):
                submit_next()
            while pending:
                if cancelled():
                    raise AdjustmentCancelled
                finished, _ = wait(pending, timeout=_CANCEL_POLL_SECONDS, return_when=FIRST_COMPLETED)
                for future in finished:
                    if cancelled():
                        raise AdjustmentCancelled
                    results[pending.pop(future)] = future.result()
                    done += 1
                    completed(done, len(omissions))
                    if not cancelled():
                        submit_next()
            return results
        finally:
            stop.set()
            for future in pending:
                future.cancel()
