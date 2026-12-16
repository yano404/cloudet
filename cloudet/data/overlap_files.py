"""Read and write the numeric results named by an overlap index."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.core.plane_uncertainty import psd_pinv
from cloudet.data.files import content_digest, json_digest, read_bytes, write_atomic
from cloudet.data.formats import EDGES, UnsupportedOverlapSources, store_payload, validate_current_payload
from cloudet.data.records import read_record, record_input


OVERLAP_POINT_INDEX_PREFIX = "grid-"  # Counts use both directions of the overlap.
OVERLAP_INDEX_STATISTICS = frozenset(("n_inliers", "n_blocks", "rmse_mm", "fitness"))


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
    """Check whether the index records overlap pairs and their current cloud identities."""
    generation = str(index.get("generation", ""))
    return generation.startswith(OVERLAP_POINT_INDEX_PREFIX) and all(
        isinstance(identity, dict) and identity.get("content_sha1") for identity in index.get("scans", {}).values()
    )


def overlap_attachment_name(source: str, target: str) -> str:
    """Name the attachment by the complete ordered pair of scan IDs."""
    return f"pair-{json_digest([source, target])}.npz"


def _overlap_counts(path, stats):
    """Validate correspondence, inlier, information-point and block counts."""
    if stats.shape != (4,) or stats.dtype.kind not in "iu" or np.any(stats < 0):
        raise CalculationRefused(f"{path.name}: ICP counts must be four nonnegative integers")
    correspondences, inliers, information_points, blocks = map(int, stats)
    if not information_points <= inliers <= correspondences or blocks > inliers:
        raise CalculationRefused(f"{path.name}: inconsistent ICP counts")
    return correspondences, inliers, information_points, blocks


def _overlap_fields(path, r):
    counts = (r.n_correspondences, r.n_inliers, r.n_information, r.n_blocks)
    if not all(isinstance(count, (int, np.integer)) and not isinstance(count, (bool, np.bool_)) for count in counts):
        raise CalculationRefused(f"{path.name}: ICP counts must be four nonnegative integers")
    counts = tuple(map(int, counts))
    if min(counts) < 0 or max(counts) > np.iinfo(np.uint64).max:
        raise CalculationRefused(f"{path.name}: ICP counts must be four nonnegative integers")
    stats = np.array(counts, dtype=np.int64 if max(counts) <= np.iinfo(np.int64).max else np.uint64)
    _overlap_counts(path, stats)
    return {
        "transform": r.transform,
        "information": r.information,
        "information_origin": np.asarray(r.information_origin),
        "shape_information": np.zeros((6, 6)) if r.shape_information is None else r.shape_information,
        "stats": stats,
        "noise": np.array([r.rmse_mm, r.sigma_mm, r.fitness]),
    }


def _result_values(fields):
    """Fingerprint the numeric result independently of NumPy's archive encoding."""
    digest = sha256()
    normalized_dtypes = {"stats": "<u8", "noise": "<f8", "information_origin": "<f8"}
    for name, field in fields.items():
        array = np.asarray(field, dtype=normalized_dtypes.get(name))
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(repr(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.digest()


@dataclass(frozen=True)
class OverlapResultReceipt:
    """Bind the bytes of a saved pair to the numeric result used in memory."""

    attachment_digest: str
    value_digest: bytes


def write_overlap_result(path: Path, r: IcpResult) -> OverlapResultReceipt:
    """Write a fitted relative pose and capture the bytes of its attachment."""
    fields = _overlap_fields(path, r)
    buffer = BytesIO()
    np.savez(buffer, **fields)
    contents = buffer.getvalue()
    write_atomic(path, lambda handle: handle.write(contents))
    return OverlapResultReceipt(content_digest(contents), _result_values(fields))


def _read_overlap_attachment(path, expected_digest):
    contents = read_bytes(path)
    digest = content_digest(contents)
    if expected_digest is not None and digest != expected_digest:
        raise ValueError(f"{path.name}: the cached result differs from its index")
    return _decode_overlap_result(path, contents), digest


def _decode_overlap_result(path, contents):
    with np.load(BytesIO(contents), allow_pickle=False) as z:
        correspondences, inliers, information_points, blocks = _overlap_counts(path, z["stats"])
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
            n_correspondences=correspondences,
            n_inliers=inliers,
            n_information=information_points,
            rmse_mm=rmse,
            sigma_mm=sigma,
            fitness=fitness,
            n_blocks=blocks,
            shape_information=shape,
        )


def read_overlap_index(path, *, contents=None):
    """Read the pairs and the file digests in one index document."""
    record = read_record(path, EDGES, contents=contents)
    doc = validate_current_payload(path, EDGES, record)
    return doc, overlap_attachment_versions(record)


def overlap_attachment_versions(document):
    """Return the recorded versions of the pair files, excluding other provenance."""
    return {entry["path"]: entry["digest"] for entry in document["inputs"] if entry["path"].endswith(".npz")}


def read_current_indexed_overlap(root, folder, row, attachments):
    """Read a pair and retain the validated bytes and values for resumed publication."""
    name = overlap_attachment_name(row["source"], row["target"])
    path = folder / name
    expected_digest = attachments.get(path.relative_to(root).as_posix())
    if expected_digest is None:
        raise ValueError(f"{name}: the index does not bind the current overlap attachment")
    if path.resolve() != folder.resolve() / name:
        raise ValueError(f"{name}: the result points to a different overlap attachment")
    if OVERLAP_INDEX_STATISTICS & row.keys():
        raise UnsupportedOverlapSources(f"{path.name}: the pair has unsupported overlap index statistics. Run Compute overlaps.")
    result, digest = _read_overlap_attachment(path, expected_digest)
    receipt = OverlapResultReceipt(digest, _result_values(_overlap_fields(path, result)))
    return result, path, receipt


def write_overlap_index(root: Path, folder: Path, edges, fps: dict, key: dict, *, inputs=()) -> None:
    """Write the scan pairs and the versions of their numeric attachments."""
    root_location, folder_location = root.resolve(), folder.resolve()
    pairs, attachments = [], {}
    for rec in edges.records.values():
        row = {"source": rec.source, "target": rec.target, "status": rec.status, "overlap_points": rec.overlap_points}
        if rec.message:
            row["message"] = rec.message
        if rec.status == "ok":
            if rec.result_file is None or rec.result is None:
                raise CalculationRefused(f"{rec.source} – {rec.target}: the overlap result is missing")
            path = rec.result_file.resolve()
            name = overlap_attachment_name(rec.source, rec.target)
            if path != folder_location / name:
                raise CalculationRefused(f"{path.name}: the attachment belongs to a different overlap pair")
            entry = _verified_result_input(root_location, path, rec.result, rec.result_receipt)
            attachments[path] = entry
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
        root=root, inputs=(*(attachments[path] for path in sorted(attachments)), *inputs),
    )


def _verified_result_input(root, path, result, receipt):
    contents = read_bytes(path)
    entry = record_input(path.stem, path.relative_to(root).as_posix(), contents)
    values = _result_values(_overlap_fields(path, result))
    if receipt is None:
        saved = _decode_overlap_result(path, contents)
        receipt = OverlapResultReceipt(entry["digest"], _result_values(_overlap_fields(path, saved)))
    if receipt != OverlapResultReceipt(entry["digest"], values):
        raise CalculationRefused(f"{path.name}: the attachment differs from the overlap result being saved")
    return entry
