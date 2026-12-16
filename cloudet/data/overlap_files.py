"""Read and write the numeric results named by an overlap index."""

from collections import Counter
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.core.plane_uncertainty import psd_pinv
from cloudet.data.files import content_digest, json_digest, read_bytes, write_atomic
from cloudet.data.formats import EDGES, require_overlap_cloud_receipts, store_payload, validate_payload
from cloudet.data.records import read_record, record_inputs


OVERLAP_POINT_INDEX_PREFIX = "grid-"  # Counts use both directions of the overlap.
RETAINED_OVERLAP_INDEX_PREFIX = "retained-"  # An explicit conversion verified the saved pairs.
OVERLAP_CONVERSION_SOURCE = "overlap_conversion_source"


@dataclass(frozen=True)
class IcpResult:
    """One ICP edge.

    ``n_inliers`` correspondences have ``|residual| <= robust_k_mm`` (all of
    them without a robust kernel); ``rmse_mm`` is their point-to-plane RMS and
    ``sigma_mm = max(rmse_mm, sensor_sigma_mm)`` the noise used for
    ``information``. ``n_information`` counts the inliers left after thinning
    (what ``information`` is built from); ``n_blocks`` is the number of blocks
    behind a block (``icp_block_mm``) information, 0 without it.
    ``shape_information`` is the mean per-inlier information for unit noise
    (``A / N``, about ``information_origin``): the geometry of the overlap,
    used by :meth:`with_shared_sigma`.
    """

    transform: np.ndarray
    information: np.ndarray
    information_origin: tuple[float, float, float]
    n_correspondences: int
    n_inliers: int
    n_information: int
    rmse_mm: float
    sigma_mm: float
    fitness: float
    n_blocks: int = 0
    shape_information: np.ndarray | None = None

    def with_shared_sigma(self, icp_shared_sigma_mm: float) -> np.ndarray:
        """``information`` plus an overlap-wide error of rms ``icp_shared_sigma_mm``.

        Same term as ``IcpOptions.icp_shared_sigma_mm``, without re-running
        ICP (for calibrating it). Do not combine with a result that already
        has it.
        """
        if self.shape_information is None:
            raise ValueError("no shape_information on this result")
        cov = psd_pinv(self.information) + float(icp_shared_sigma_mm) ** 2 * psd_pinv(self.shape_information)
        return psd_pinv(cov)


def overlap_generation_ready(index):
    """An index can supply pairs if it was computed or verified by the current reader."""
    generation = str(index.get("generation", ""))
    return generation.startswith((OVERLAP_POINT_INDEX_PREFIX, RETAINED_OVERLAP_INDEX_PREFIX)) and all(
        isinstance(identity, dict) and identity.get("content_sha1") for identity in index.get("scans", {}).values()
    )


def overlap_attachment_name(source: str, target: str) -> str:
    """Name the attachment by the complete ordered pair of scan IDs."""
    return f"pair-{json_digest([source, target])}.npz"


def _previous_attachment_name(source, target):
    return f"{source}__{target}.npz"


def write_overlap_result(path: Path, r: IcpResult) -> None:
    """Write a fitted relative pose and its information to one attachment."""
    def save(handle):
        np.savez(
            handle,
            transform=r.transform,
            information=r.information,
            information_origin=np.asarray(r.information_origin),
            shape_information=np.zeros((6, 6)) if r.shape_information is None else r.shape_information,
            stats=np.array([r.n_correspondences, r.n_inliers, r.n_information, r.n_blocks]),
            noise=np.array([r.rmse_mm, r.sigma_mm, r.fitness]),
        )
    write_atomic(path, save)


def read_overlap_result(path: Path, expected_digest=None) -> IcpResult:
    """Read and validate the numerical attachment owned by one index row."""
    contents = read_bytes(path)
    if expected_digest is not None and content_digest(contents) != expected_digest:
        raise ValueError(f"{path.name}: the cached result differs from its index")
    with np.load(BytesIO(contents), allow_pickle=False) as z:
        nc, ni, nn, nb = (int(v) for v in z["stats"])
        rmse, sigma, fitness = (float(v) for v in z["noise"])
        transform, information = z["transform"], z["information"]
        origin, shape = z["information_origin"], z["shape_information"]
        fields = ((transform, (4, 4)), (information, (6, 6)), (origin, (3,)), (shape, (6, 6)))
        if (not all(value.shape == size and value.dtype.kind in "fiu" and np.isfinite(value).all()
                    for value, size in fields)
                or not np.isfinite([rmse, sigma, fitness]).all()):
            raise CalculationRefused(f"{path.name}: malformed ICP result")
        return IcpResult(
            transform=transform,
            information=information,
            information_origin=tuple(float(v) for v in origin),
            n_correspondences=nc,
            n_inliers=ni,
            n_information=nn,
            rmse_mm=rmse,
            sigma_mm=sigma,
            fitness=fitness,
            n_blocks=nb,
            shape_information=shape,
        )


def read_overlap_index(path, *, contents=None):
    """Read the pairs and the file digests in one index document."""
    record = read_record(path, EDGES, contents=contents)
    doc = validate_payload(path, EDGES, record["body"], units=record["units"], version=record["version"])
    require_overlap_cloud_receipts(doc)
    return doc, overlap_attachment_versions(record)


def overlap_attachment_versions(document):
    """Return the recorded versions of the pair files, excluding other provenance."""
    return {entry["path"]: entry["digest"] for entry in document["inputs"] if entry["path"].endswith(".npz")}


def previous_overlap_name_counts(pairs):
    """Count old attachment names to reject pairs with indistinguishable file names."""
    return Counter(_previous_attachment_name(row["source"], row["target"]).casefold()
                   for row in pairs if row["status"] == "ok")


def read_indexed_overlap(root, folder, row, older_name_counts, attachments):
    """Read one positive pair and verify that its attachment agrees with the index."""
    path, digest = _indexed_result_file(root, folder, row["source"], row["target"], older_name_counts, attachments)
    if not path.resolve().is_relative_to(folder.resolve()):
        raise ValueError("the overlap result points outside its folder")
    result = read_overlap_result(path, digest)
    if not _matches_index_row(result, row):
        raise ValueError("the cached result differs from its index")
    return result, path


def _indexed_result_file(root, folder, source, target, older_name_counts, attachments):
    canonical = folder / overlap_attachment_name(source, target)
    old = folder / _previous_attachment_name(source, target)
    canonical_digest = attachments.get(canonical.relative_to(root).as_posix())
    if canonical_digest:
        return canonical, canonical_digest
    old_digest = attachments.get(old.relative_to(root).as_posix())
    if older_name_counts[old.name.casefold()] == 1 and (not attachments or old_digest):
        return old, old_digest
    raise ValueError("the indexed overlap has no uniquely bound result")


def _matches_index_row(result, row):
    fields = {"n_inliers": result.n_inliers, "n_blocks": result.n_blocks,
              "rmse_mm": round(result.rmse_mm, 6), "fitness": round(result.fitness, 6)}
    return all(key not in row or abs(row[key] - value) <= 1e-6 for key, value in fields.items())


def write_overlap_index(root: Path, folder: Path, edges, fps: dict, key: dict, *, inputs=()) -> None:
    """Write the scan pairs and the versions of their numeric attachments."""
    pairs, attachments = [], {}
    for rec in edges.records.values():
        row = {"source": rec.source, "target": rec.target, "status": rec.status, "overlap_points": rec.overlap_points}
        if rec.message:
            row["message"] = rec.message
        if rec.result is not None:
            result = rec.result
            row.update(
                n_inliers=result.n_inliers,
                n_blocks=result.n_blocks,
                rmse_mm=round(result.rmse_mm, 6),
                fitness=round(result.fitness, 6),
            )
        if rec.result_file is not None:
            attachments[rec.result_file.resolve()] = read_bytes(rec.result_file)
        pairs.append(row)
    store_payload(
        folder / "index.json", EDGES,
        {
            "version": EDGES.version,
            "units": "mm",
            "params": key,
            "generation": OVERLAP_POINT_INDEX_PREFIX + uuid4().hex,
            "scans": fps,
            "centers": {k: [float(x) for x in v] for k, v in edges.centers.items()},
            "pairs": pairs,
        },
        root=root, inputs=(*record_inputs(root, attachments), *inputs),
    )
