"""Read and write the numeric results named by an overlap index."""

from io import BytesIO
from pathlib import Path
from uuid import uuid4

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.files import content_digest, json_digest, read_bytes, write_atomic
from cloudet.data.formats import EDGES, store_payload
from cloudet.data.records import record_inputs
from cloudet.register.icp import IcpResult


OVERLAP_POINT_INDEX_PREFIX = "grid-"  # Counts use both directions of the overlap.
RETAINED_OVERLAP_INDEX_PREFIX = "retained-"  # An explicit conversion verified the saved pairs.


def overlap_generation_ready(index):
    """An index can supply pairs if it was computed or verified by the current reader."""
    return str(index.get("generation", "")).startswith((OVERLAP_POINT_INDEX_PREFIX, RETAINED_OVERLAP_INDEX_PREFIX))


def overlap_attachment_name(source: str, target: str) -> str:
    """Name the attachment by the complete ordered pair of scan IDs."""
    return f"pair-{json_digest([source, target])}.npz"


def previous_overlap_attachment_name(source, target):
    """Locate the attachment of an older index where the name is unambiguous."""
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
