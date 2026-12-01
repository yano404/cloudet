"""Before adjusting (layout design R4): does the network the next Adjust would solve hold together, and is every
unknown determined? Computed from the very inputs and settings Adjust uses (:func:`adjustment_inputs`), by
solving them as Adjust would without saving anything: so what it says cannot differ from what Adjust then does
(an undetermined scan here is the :class:`UndeterminedScans` Adjust would raise; the 1σ are that solution's).

Per scan: how it is tied to the world (directly: its stickers carry photogrammetry points, or the fixed scan; or
through other scans, the hops), what links it to other scans (cones, stickers, ICP overlaps, photogrammetry), and
its weakest translation and rotation (1σ, the solution's covariance). Per ICP overlap used: which translation
directions its information holds (as weighted in the solution: δ included, the overlaps' weight scale applied).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cloudet.project.store import RegistrationParams
from cloudet.registration.adjust import UndeterminedScans
from cloudet.registration.inputs import adjustment_inputs
from cloudet.registration.stickers import STICKER_CLASS

__all__ = ["WEAK_UM", "HELD_RATIO", "OverlapHold", "PreCheck", "ScanTies", "axis_text", "precheck"]

# A scan whose largest translation 1σ is above WEAK_UM is called weak (the layout design's examples: 126–164 µm).
# An overlap's translation direction whose 1σ is more than HELD_RATIO times its best direction's is "not held" by
# it (its information is all relative: δ, the overlap-wide error, bounds every direction). Both are choices.
WEAK_UM = 100.0
HELD_RATIO = 3.0


def axis_text(v) -> str:
    """A direction as its axis when it is near one (X, -Y, …), else its components."""
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    if n == 0:
        return "—"
    v = v / n
    i = int(np.argmax(np.abs(v)))
    if abs(v[i]) > 0.9:
        return "XYZ"[i]
    return "(" + ", ".join(f"{x:+.2f}" for x in v) + ")"


@dataclass
class ScanTies:
    scan: str
    world: str  # "the reference (fixed)" | "directly · photogrammetry (n stickers)" | "via scan_x (k hops)" | "not tied"
    links: dict = field(default_factory=dict)  # kind -> sorted other scans
    hops: int | None = None
    t_std_um: float | None = None  # largest translation 1σ
    t_dir: str = ""
    r_std_urad: float | None = None

    @property
    def weak(self) -> bool:
        return self.t_std_um is not None and self.t_std_um > WEAK_UM

    def links_text(self) -> str:
        parts = []
        for kind in ("cones", "stickers", "overlaps", "photogrammetry"):
            others = self.links.get(kind)
            if others:
                names = ", ".join(o.replace("scan_", "") for o in others) if len(others) <= 5 else f"{len(others)} scans"
                parts.append(f"{kind} ({names})")
        return " · ".join(parts) or "nothing"


@dataclass
class OverlapHold:
    source: str
    target: str
    sigmas_um: tuple  # translation 1σ along its three principal directions, smallest first
    directions: tuple  # the directions (unit vectors, the target's exported frame)

    def held(self) -> int:
        return sum(1 for s in self.sigmas_um if s <= HELD_RATIO * self.sigmas_um[0])

    def text(self) -> str:
        sig = " / ".join(f"{s:.0f}" for s in self.sigmas_um)
        weak = [f"{axis_text(d)}" for s, d in zip(self.sigmas_um, self.directions) if s > HELD_RATIO * self.sigmas_um[0]]
        if not weak:
            return f"3 directions (1σ {sig} µm)"
        return f"{3 - len(weak)} direction(s); not held: {', '.join(weak)} (1σ {sig} µm)"


@dataclass
class PreCheck:
    ok: bool
    reason: str  # why Adjust is stopped ("" when ok)
    scans: list = field(default_factory=list)  # ScanTies
    overlaps: list = field(default_factory=list)  # OverlapHold
    undetermined: tuple = ()
    reference: str = ""
    weights: dict = field(default_factory=dict)  # the weight scales the 1σ were computed with

    def weak_scans(self) -> list:
        return [s for s in self.scans if s.weak]

    def summary(self) -> str:
        if not self.ok:
            return f"Pre-check: not determined — {self.reason}"
        weak_o = [o for o in self.overlaps if o.held() < 3]
        return (f"Pre-check: all {len(self.scans)} scans determined · {len(self.weak_scans())} weak scan(s) "
                f"(1σ > {WEAK_UM:.0f} µm) · {len(weak_o)} overlap(s) with a direction not held")


def _schur_t(H: np.ndarray) -> np.ndarray:
    """The translation block of a 6 × 6 information (ω, t) with the rotation marginalised."""
    Hrr, Hrt, Htt = H[:3, :3], H[:3, 3:], H[3:, 3:]
    return Htt - Hrt.T @ np.linalg.pinv(Hrr) @ Hrt


def _overlap_hold(e, weight_scale: float) -> OverlapHold:
    w, v = np.linalg.eigh(_schur_t(np.asarray(e.information, float)) * weight_scale)
    sig = [float(np.sqrt(1.0 / x)) * 1e3 if x > 0 else float("inf") for x in w]
    order = np.argsort(sig)
    return OverlapHold(e.source, e.target, tuple(sig[i] for i in order), tuple(v[:, i] for i in order))


def _links(inp) -> dict:
    """scan -> kind -> the other scans it shares an observation of that kind with."""
    by_kind: dict[str, dict[str, set]] = {"cones": {}, "stickers": {}}
    for o in inp.markers.observations if inp.markers is not None else ():
        if not o.use:
            continue
        kind = "stickers" if o.kind == STICKER_CLASS else "cones"
        by_kind[kind].setdefault(o.marker, set()).add(o.scan)
    enabled = {s.id for s in inp.scans.enabled()}
    out: dict[str, dict[str, set]] = {s: {} for s in enabled}
    for kind, groups in by_kind.items():
        for scans in groups.values():
            scans = scans & enabled
            for s in scans:
                if scans - {s}:
                    out[s].setdefault(kind, set()).update(scans - {s})
    for e in inp.edges:
        if e.source in out and e.target in out:
            out[e.source].setdefault("overlaps", set()).add(e.target)
            out[e.target].setdefault("overlaps", set()).add(e.source)
    photo = inp.photogrammetry
    if photo is not None:
        sticker_scans = by_kind["stickers"]
        tied = set().union(*(sticker_scans.get(m, set()) for m in photo.markers)) & enabled if photo.markers else set()
        for s in tied:
            if tied - {s}:
                out[s].setdefault("photogrammetry", set()).update(tied - {s})
    return out


def _photo_stickers(inp) -> dict:
    """scan -> how many of its stickers carry a photogrammetry point in use."""
    photo = inp.photogrammetry
    if photo is None or inp.markers is None:
        return {}
    marks = set(photo.markers)
    out: dict[str, int] = {}
    for o in inp.markers.observations:
        if o.use and o.kind == STICKER_CLASS and o.marker in marks:
            out[o.scan] = out.get(o.scan, 0) + 1
    return out


def precheck(root: str | Path, params: RegistrationParams, *, edges=None, exclude_edges=None) -> PreCheck:
    """The next Adjust's network checked (see the module docstring): nothing is saved."""
    try:
        inp = adjustment_inputs(root, params, edges, exclude_edges=exclude_edges)
    except (OSError, ValueError) as e:
        return PreCheck(False, str(e))
    links = _links(inp)
    stickers = _photo_stickers(inp)
    datum = inp.photogrammetry_datum
    ref = "photogrammetry (world)" if datum else next((f"{s.id} fixed" for s in inp.scans.enabled() if s.fixed), "?")
    try:
        a = inp.adjust(params)
    except UndeterminedScans as e:
        rows = [ScanTies(s, "not tied" if s in e.scans else "?", {k: sorted(v) for k, v in links.get(s, {}).items()})
                for s in (x.id for x in inp.scans.enabled())]
        return PreCheck(False, str(e), rows, [], tuple(e.scans), ref)
    except ValueError as e:
        return PreCheck(False, str(e), reference=ref)
    hops = {s: d.hops for s, d in a.scans.items()}
    rows = []
    base = 1 if datum else 0  # the hops of a scan tied to the reference itself
    for s, d in a.scans.items():
        if d.fixed and not datum:
            world = "the reference (fixed)"
        elif datum and hops[s] == base:
            world = f"directly · photogrammetry ({stickers.get(s, 0)} stickers)"
        else:
            # a scan one hop nearer the reference that it is linked to: the way it is tied
            near = sorted(o for kind in links.get(s, {}).values() for o in kind if hops.get(o) == hops[s] - 1)
            k = hops[s] - base
            world = (f"via {near[0]}" if near else "via other scans") + (f" ({k} hops)" if k > 1 else "")
        rows.append(ScanTies(s, world, {k: sorted(v) for k, v in links.get(s, {}).items()}, hops[s],
                             None if d.fixed and not datum else d.translation_std_max_mm * 1e3,
                             axis_text(d.translation_weak_direction), d.rotation_std_max_rad * 1e6))
    w = {k: c.weight_scale for k, c in a.classes.items()}
    holds = [_overlap_hold(e, w.get("edges", 1.0)) for e in inp.edges]
    return PreCheck(True, "", rows, holds, (), ref, w)
