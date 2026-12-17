"""Check the saved identity shared by an adjustment and its attachments."""

from contextlib import contextmanager
from zipfile import BadZipFile

import numpy as np

from cloudet.data.records import InvalidRecord, is_nonblank_string


class CovarianceAdjustmentMismatch(InvalidRecord):
    """A covariance attachment cannot identify the same adjustment as its poses."""


def valid_adjustment_id(value) -> bool:
    """Whether a saved value is a nonempty adjustment identity."""
    return is_nonblank_string(value)


def require_adjustment_id(value, source):
    """Return the stored identity as written, without deriving a substitute."""
    if not valid_adjustment_id(value):
        raise InvalidRecord(f"{source}: expected a nonempty string adjustment ID.")
    return value


@contextmanager
def open_covariance_archive(data, source):
    """Open an NPZ without interpreting its arrays before the identity check."""
    try:
        archive = np.load(data, allow_pickle=False)
    except (BadZipFile, EOFError, ValueError) as error:
        raise InvalidRecord(f"{source}: cannot read the saved adjustment ID: {error}") from error
    if not hasattr(archive, "files"):
        raise InvalidRecord(f"{source}: expected a covariance archive with an adjustment ID.")
    try:
        with archive:
            yield archive
    except (BadZipFile, EOFError) as error:
        raise InvalidRecord(f"{source}: cannot read the saved covariance: {error}") from error


def require_covariance_adjustment(registration, archive, source):
    """Verify the scalar string identity of a covariance before using its numbers."""
    expected = require_adjustment_id(registration.get("adjustment_id"), "transforms.json")
    try:
        identity = archive["adjustment_id"]
    except (BadZipFile, EOFError, KeyError, ValueError) as error:
        raise CovarianceAdjustmentMismatch(f"{source}: expected a scalar string adjustment ID.") from error
    if not isinstance(identity, np.ndarray) or identity.shape != () or identity.dtype.kind != "U":
        raise CovarianceAdjustmentMismatch(f"{source}: expected a scalar string adjustment ID.")
    actual = identity.item()
    if not valid_adjustment_id(actual):
        raise CovarianceAdjustmentMismatch(f"{source}: expected a scalar nonempty string adjustment ID.")
    if actual != expected:
        raise CovarianceAdjustmentMismatch(
            f"transforms.json and {source} are of different adjustments (a save cut short?): adjust again")
