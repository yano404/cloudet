"""The OBSERVATIONS table's rows (layout design R1, R1a, R5), made from the inputs, so the table is there before any
adjustment: every cone observation (markers.json), every sticker, every photogrammetry point (one row a point, also
those tied to no sticker and those left out), every ICP overlap computed. Each row carries its prior σ and where
that σ comes from ("σ obs": a file, its default, or a setting; no VCE factor mixed in) and, when an adjustment is
given, its residual and test from that adjustment. No Qt here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["ObsRow", "observation_rows", "pair_text", "short_scan", "TEST_NOTE"]

TEST_NOTE = "σ obs = prior σ of the observation; the test uses σ obs / √(weight scale)"


def short_scan(s: str) -> str:
    """``scan_8`` → ``8`` (other names as they are)."""
    return s[5:] if s.startswith("scan_") else s


def pair_text(a: str, b: str) -> str:
    return f"{short_scan(a)} ↔ {short_scan(b)}"


@dataclass
class ObsRow:
    kind: str  # cone | sticker | photogrammetry | ICP overlap
    scans: str
    target: str
    sigma: str  # σ obs, with where it comes from
    status: str  # use | not used (…) | no sticker | left out (…)
    key: tuple  # ("cone", scan, name) | ("sticker", scan, name) | ("photo", name) | ("overlap", a, b)
    residual: str = ""
    test: str = ""
    p: float | None = None


def _um(v) -> str:
    if v is None:
        return ""
    return f"{float(np.linalg.norm(v)) * 1e3:.0f} µm"


def _test(t: dict | None) -> tuple[str, float | None]:
    return ("", None) if not t else (f"Baarda, {t['dof']} dof", float(t["p"]))


def _photo_sigma(p, file_sigma, params) -> str:
    if p.covariance is not None:
        d = np.sqrt(np.diag(np.asarray(p.covariance, float)))
        return ("/".join(f"{v:.2f}" for v in d) if not np.allclose(d, d[0]) else f"{d[0]:g}") + " (file)"
    if p.sigma_mm is not None:
        return f"{p.sigma_mm:g} (file)"
    if file_sigma is not None:
        return f"{file_sigma:g} (file default)"
    return f"{params.photogrammetry_sigma_mm:g} (setting)"


def observation_rows(root: str | Path, params, doc: dict | None, *, scans=None) -> list[ObsRow]:
    """Every observation of the project's inputs as a row; ``doc``: the adjustment whose residuals and tests are
    shown (None: before adjusting, those columns empty)."""
    from cloudet.registration.edge_exclusions import load_edge_exclusions
    from cloudet.registration import edges as edges_mod
    from cloudet.registration.markers import load_markers
    from cloudet.registration.photogrammetry import excluded_groups, load_matches, load_photogrammetry, photo_group

    root = Path(root)
    doc = doc or {}
    rows: list[ObsRow] = []
    fitted = {(o["scan"], o["marker"]): o for o in doc.get("observations", [])}
    ms = load_markers(root)
    seen: dict[str, list[str]] = {}
    for o in ms.observations if ms is not None else ():
        if o.use:
            seen.setdefault(o.marker, []).append(o.scan)
        f = fitted.get((o.scan, o.marker), {})
        test, p = _test(f.get("test"))
        if o.kind == "sticker":
            kind, used = "sticker", params.use_stickers
            sigma = f"{params.sticker_sigma_normal_mm:g} / {params.sticker_sigma_tangent_mm:g} (setting)"
        else:
            kind, used = "cone", params.use_cones
            sigma = (f"{o.sigma_mm:g} (file)" if o.sigma_mm is not None else
                     f"{ms.sigma_mm:g} (file default)" if ms.sigma_mm is not None else "— (none)")
        status = "use" if o.use and used else "not used (setting)" if o.use else "not used (use: false)"
        rows.append(ObsRow(kind, short_scan(o.scan), f"{o.marker} · xyz", sigma, status, (kind, o.scan, o.marker),
                           _um(f.get("residual_mm")), test, p))

    try:
        points = load_photogrammetry(root)
    except (OSError, ValueError):
        points = None
    try:
        matches = load_matches(root)
    except (OSError, ValueError):
        matches = None
    used_pairs = {p.photo: p for p in (matches.used_pairs() if matches is not None else [])}
    excl_pairs = {p.photo: p for p in (matches.pairs if matches is not None else []) if p.excluded}
    fitted_photo = {p["name"]: p for p in (doc.get("photogrammetry") or {}).get("points", [])}
    left_groups = excluded_groups(params)
    for pt in points.points if points is not None else ():
        pair = used_pairs.get(pt.name)
        marker = pair.marker if pair is not None else None
        scans_of = sorted(set(seen.get(marker, [])), key=lambda s: (len(s), s)) if marker else []
        if not pt.use:
            status = "left out (use: false)"
        elif pt.name in excl_pairs:
            status = "left out (match excluded)"
        elif pair is None:
            status = "no sticker"
        elif photo_group(pt.name) in left_groups:
            status = f"left out ({photo_group(pt.name)} group)"
        elif not params.use_photogrammetry:
            status = "not used (setting)"
        else:
            status = "use"
        f = fitted_photo.get(pt.name, {})
        test, p = _test(f.get("test"))
        target = f"{pt.name} · xyz" + (f" ↔ {marker}" if marker else "")
        rows.append(ObsRow("photogrammetry", ", ".join(short_scan(s) for s in scans_of) or "—", target,
                           _photo_sigma(pt, points.sigma_mm, params), status, ("photo", pt.name),
                           _um(f.get("residual_mm")), test, p))

    in_doc = {(e["source"], e["target"]): e for e in doc.get("edges", [])}
    try:
        left = {e.pair: e for e in load_edge_exclusions(root)}
    except (OSError, ValueError):
        left = {}
    edges = edges_mod.load_edges(root, scans)
    for (a, b), rec in (edges.records.items() if edges is not None else ()):
        if rec.status == "no_overlap":
            continue
        d = in_doc.get((a, b), {})
        test, p = _test(d.get("test") if d.get("used") else None)
        x = left.get(frozenset((a, b)))
        if x is not None:
            status = f"left out: {x.reason}"
        elif d:
            status = "use" if d.get("used") else str(d.get("reason", "not used"))
        elif rec.status != "ok":
            status = str(rec.status)
        else:
            status = "use" if params.use_edges else "not used (setting)"
        chi = f"χ²/dof {d['chi2'] / d['dof']:.2f}" if d.get("dof") else ""
        rows.append(ObsRow("ICP overlap", pair_text(a, b), "6 dof (overlap)", "—", status, ("overlap", a, b),
                           chi, test, p))
    return rows
