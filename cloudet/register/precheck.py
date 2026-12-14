"""Check whether the network holds together and every
unknown determined? Computed from the very inputs and settings Adjust uses (:func:`adjustment_inputs`), by
solving them as Adjust would without saving anything: so what it says cannot differ from what Adjust then does
(an undetermined scan here is the :class:`UndeterminedScans` Adjust would raise; the 1σ are that solution's).

Per scan: how it is tied to the world (directly: its stickers carry photogrammetry points, or the fixed scan; or
through other scans, the hops), what links it to other scans (cones, stickers, ICP overlaps, photogrammetry), and
its weakest translation and rotation (1σ, the solution's covariance). Per ICP overlap used: which translation
directions its information holds (as weighted in the solution: including the shared overlap error, the overlaps' weight scale applied).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from cloudet.core.text import counted
from cloudet.data.files import content_digest
from cloudet.data.settings import RegistrationParams
from cloudet.register.adjustment_types import UndeterminedScans
from cloudet.register.adjustment_inputs import adjustment_inputs
from cloudet.register.constants import OVERLAP_MIN_SHARE
from cloudet.register.overlap_faces import directions
from cloudet.data.markers import STICKER_CLASS

MIN_SHARE_TEXT = f"{100 * OVERLAP_MIN_SHARE:g} %"

__all__ = ["OverlapHold", "PreCheck", "ScanTies", "axis_text", "changes", "cone_text", "precheck"]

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
    t_std_um: float | None = None  # largest translation 1σ at the scan's centre (None: the fixed scan)
    t_dir: str = ""
    r_std_urad: float | None = None
    cones: list = field(default_factory=list)  # (cone, the other scans observing it)
    overlaps: list = field(default_factory=list)  # the other scan of each overlap used
    left_out: list = field(default_factory=list)  # the other scan of each overlap left out by a decision
    position: str = ""
    members: tuple = ()

    def links_text(self) -> str:
        """What links it to other scans: the cones (IDs and the scans they are shared with), the overlaps (and
        those left out), the scans the photogrammetry ties it to. Stickers shared are not listed."""
        parts = [("cones " + cone_text(self.cones)) if self.cones else "no cone"]
        if self.overlaps:
            parts.append(("overlap " if len(self.overlaps) == 1 else "overlaps ")
                         + ", ".join(_pair(self.scan, o) for o in self.overlaps))
        else:
            parts.append("no overlap")
        parts += [f"overlap {_pair(self.scan, o)} left out" for o in self.left_out]
        ph = self.links.get("photogrammetry")
        if ph:
            parts.append("photogrammetry with " + (", ".join(_short(o) for o in ph) if len(ph) <= 4
                                                  else f"{len(ph)} scans"))
        return " · ".join(parts)


def _short(s: str) -> str:
    return s.replace("scan_", "")


def scan_order(s: str):
    """By the number, then the letters: scan_1a, scan_1b, scan_2, …, scan_14."""
    m = re.match(r"^(.*?)(\d+)(\D*)$", s)
    return (m.group(1), int(m.group(2)), m.group(3)) if m else (s, -1, "")


def _pair(a: str, b: str) -> str:
    a, b = sorted((a, b), key=scan_order)
    return f"{_short(a)}–{_short(b)}"


def cone_text(cones) -> str:
    """Cones as runs of IDs with the scans they are shared with: "T16–T18 (3), T19 (5, 6)"."""
    by_partner: dict[tuple, list[str]] = {}
    for name, partners in cones:
        by_partner.setdefault(tuple(partners), []).append(name)

    def key(n):
        m = re.match(r"^(.*?)(\d+)$", n)
        return (m.group(1), int(m.group(2))) if m else (n, -1)

    out = []
    for partners, names in sorted(by_partner.items(), key=lambda kv: key(min(kv[1], key=key))):
        names = sorted(names, key=key)
        runs, cur = [], [names[0]]
        for n in names[1:]:
            (pa, ia), (pb, ib) = key(cur[-1]), key(n)
            if pa == pb and ia >= 0 and ib == ia + 1:
                cur.append(n)
            else:
                runs.append(cur)
                cur = [n]
        runs.append(cur)
        ids = ", ".join(r[0] if len(r) == 1 else f"{r[0]}–{r[-1]}" for r in runs)
        out.append(f"{ids} ({', '.join(_short(p) for p in partners)})")
    return ", ".join(out)


@dataclass
class OverlapHold:
    source: str
    target: str
    sigmas_um: tuple  # translation 1σ along its three principal directions, smallest first
    faces: list = field(default_factory=list)  # (label, normal hint, share of the overlap's points)
    holds: list = field(default_factory=list)  # (face label, 1σ along its normal, µm)
    weakest: tuple = ("", 0.0)  # (where, 1σ µm)
    why_no_faces: str = ""

    def text(self) -> str:
        """By the faces it rests on: what it holds, where it is weakest (1σ as weighted; no mark)."""
        def um(v):
            return "∞ (not held)" if v == float("inf") else f"{v:.0f} µm"

        if not self.holds:
            curved = f" (faces: {', '.join(f'{lb} {h}, {sh:.0%}' for lb, h, sh in self.faces)})" if self.faces else ""
            return (f"no plane or cylinder found ({self.why_no_faces or 'its faces are curved'}){curved} · weakest "
                    f"{self.weakest[0]} (1σ {um(self.weakest[1])}) · 1σ along its three directions "
                    f"{' / '.join(um(s) for s in self.sigmas_um)}")
        if len(self.holds) == 1:  # it holds one direction (one plane or parallel planes) or across one cylinder
            name, sg, kind = self.holds[0]
            members = [r for r in self.faces if r[0].split()[-1] in name.split()[-1].split("·")]
            share = sum(r[2] for r in members)
            hint = members[0][1] if members else ""
            if kind == "cylinder":
                return f"1 cylinder ({hint.replace('cylinder ', '')}, {share:.0%} of the ICP's points): holds across it (1σ {um(sg)})"
            return (f"1 face ({hint.replace('plane ', '')}" + (f", {len(members)} parallel planes" if len(members) > 1 else "")
                    + f", {share:.0%} of the ICP's points): holds its normal (1σ {um(sg)})")
        faces = ", ".join(f"{lb} {hint}, {share:.0%}" for lb, hint, share in self.faces)
        holds = ", ".join((f"normal of {lb}" if kind == "plane" else f"across {lb}") + f" (1σ {um(sg)})"
                          for lb, sg, kind in self.holds)
        return f"holds: {holds} · weakest: {self.weakest[0]} (1σ {um(self.weakest[1])}) · faces (of the ICP's points): {faces}"


@dataclass
class PreCheck:
    ok: bool
    reason: str  # why Adjust is stopped ("" when ok)
    scans: list = field(default_factory=list)  # ScanTies, largest 1σ first
    overlaps: list = field(default_factory=list)  # OverlapHold
    undetermined: tuple = ()
    reference: str = ""
    weights: dict = field(default_factory=dict)  # the weight scales the 1σ were computed with
    cone_shift_positions: tuple[str, ...] = ()
    scan_centres: dict = field(default_factory=dict)  # ICP cloud centres in the scan's own axes
    transforms: dict = field(default_factory=dict)  # Preliminary poses, before a solution has been saved

    def largest(self, k: int = 3) -> list:
        return [r for r in self.scans if r.t_std_um is not None][:k]

    def summary(self) -> str:
        if not self.ok:
            return f"Pre-check: not determined — {self.reason}"
        top = self.largest(1)
        unit = "device positions" if any(r.position for r in self.scans) else "scans"
        return (f"Pre-check: all {len(self.scans)} {unit} determined"
                + (f" · largest 1σ {top[0].position or top[0].scan} {top[0].t_std_um:.0f} µm" if top else ""))


def _links(inp) -> dict:
    """scan -> kind -> the other scans it shares an observation of that kind with."""
    reps = inp.scans.position_representatives()
    by_kind: dict[str, dict[str, set]] = {"cones": {}, "stickers": {}}
    for o in inp.markers.observations if inp.markers is not None else ():
        if not o.use or o.scan not in reps:
            continue
        kind = "stickers" if o.kind == STICKER_CLASS else "cones"
        by_kind[kind].setdefault(o.marker, set()).add(reps[o.scan])
    enabled = set(reps.values())
    out: dict[str, dict[str, set]] = {s: {} for s in enabled}
    for kind, groups in by_kind.items():
        for scans in groups.values():
            scans = scans & enabled
            for s in scans:
                if scans - {s}:
                    out[s].setdefault(kind, set()).update(scans - {s})
    for e in inp.edges:
        source, target = reps.get(e.source), reps.get(e.target)
        if source in out and target in out and source != target:
            out[source].setdefault("overlaps", set()).add(target)
            out[target].setdefault("overlaps", set()).add(source)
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
    out: dict[str, set] = {}
    reps = inp.scans.position_representatives()
    for o in inp.markers.observations:
        if o.use and o.kind == STICKER_CLASS and o.marker in marks and o.scan in reps:
            out.setdefault(reps[o.scan], set()).add(o.marker)
    return {s: len(m) for s, m in out.items()}


def _cones_of(inp) -> dict:
    """scan -> [(cone, the other enabled scans observing it)]."""
    reps = inp.scans.position_representatives()
    seen: dict[str, set] = {}
    for o in inp.markers.observations if inp.markers is not None else ():
        if o.use and o.kind != STICKER_CLASS and o.scan in reps:
            seen.setdefault(o.marker, set()).add(reps[o.scan])
    out: dict[str, list] = {}
    for name, scans in seen.items():
        for s in scans:
            if scans - {s}:
                out.setdefault(s, []).append((name, sorted(scans - {s}, key=scan_order)))
    return out


def _faces_for(root, inp, params, face_cache, clouds, cancelled=None):
    """pair -> (FacesFound | None, why none) for each overlap used: its faces from the ICP's thinned clouds
    (cached ones only). An explanation only: nothing here stops the Pre-check (a failure is said)."""
    # Load fitted overlap geometry only when a Pre-check needs particular faces.
    from cloudet.register.overlap_faces import OverlapFaceOptions, cached_thinned_cloud, overlap_faces

    by_id = {s.id: s for s in inp.scans.scans}
    out = {}
    for e in inp.edges:
        key = (e.source, e.target, float(params.voxel_mm), float(params.overlap_mm),
               content_digest(np.asarray(e.transform, float).tobytes()))
        if face_cache is not None and key in face_cache:
            out[(e.source, e.target)] = face_cache[key]
            continue
        if cancelled is not None and cancelled():
            out[(e.source, e.target)] = (None, "not looked for (closing)")
            continue
        for s in (e.source, e.target):
            if s not in clouds:
                clouds[s] = cached_thinned_cloud(root, by_id[s], params.voxel_mm, should_stop=cancelled)
        why = clouds[e.source][1] or clouds[e.target][1]
        if why:
            out[(e.source, e.target)] = (None, why)
            continue
        try:
            found = overlap_faces(
                clouds[e.source][0], clouds[e.target][0], e.transform,
                options=OverlapFaceOptions(overlap_mm=float(params.overlap_mm)),
            )
        except Exception as err:  # noqa: BLE001 - said on the overlap's row, never stops the Pre-check
            out[(e.source, e.target)] = (None, f"faces could not be found ({type(err).__name__}: {err})")
            continue
        res = (found, "" if found.faces else "no planar patch in common: the overlap rests on curved or small "
                                             "surfaces")
        out[(e.source, e.target)] = res
        if face_cache is not None:
            face_cache[key] = res
    return out


def precheck(root: str | Path, params: RegistrationParams, *, exclude_edges=None,
             face_cache: dict | None = None, cancelled=None) -> PreCheck:
    """Test the next Adjust's network without saving a solution.

    Reuse overlap surfaces from ``face_cache`` when the ICP result is unchanged.
    """
    try:
        inp = adjustment_inputs(root, params, exclude_edges=exclude_edges, require_overlaps=True)
    except (OSError, ValueError) as e:
        return PreCheck(False, str(e))
    links = _links(inp)
    stickers = _photo_stickers(inp)
    cones = _cones_of(inp)
    reps = inp.scans.position_representatives()
    used, left = _overlap_ties(inp, reps)
    datum = inp.photogrammetry_datum
    ref = "photogrammetry (world)" if datum else next((f"{s.id} fixed" for s in inp.scans.enabled() if s.fixed), "?")

    def ties(s, world, **kw):
        return ScanTies(s, world, {k: sorted(v) for k, v in links.get(s, {}).items()}, cones=cones.get(s, []),
                        overlaps=sorted(used.get(s, []), key=scan_order),
                        left_out=sorted(left.get(s, []), key=scan_order), position=inp.scans.position_name(inp.scans.get(s).position_key),
                        members=tuple(q for q, p in reps.items() if p == s), **kw)

    try:
        # the prior σ (every weight scale 1, no VCE): the same whatever solution is in use, and leaving an
        # observation out never makes a 1σ smaller (with VCE the others' weights rise and every 1σ shrank)
        a = inp.adjust(params, options=replace(inp.options(params), variance_components=False))
    except UndeterminedScans as e:
        rows = [ties(s, "not tied" if s in e.scans else "?") for s in dict.fromkeys(reps.values())]
        return PreCheck(False, str(e), rows, [], tuple(e.scans), ref)
    except ValueError as e:
        return PreCheck(False, str(e), reference=ref)
    hops = {s: d.hops for s, d in a.scans.items()}
    rows = []
    base = 1 if datum else 0  # the hops of a scan tied to the reference itself
    for s, d in a.scans.items():
        if reps[s] != s:
            continue
        if d.fixed and not datum:
            world = "the reference (fixed)"
        elif datum and hops[s] == base:
            world = f"directly · photogrammetry ({counted(stickers.get(s, 0), 'sticker')})"
        else:
            # a scan one hop nearer the reference that it is linked to: the way it is tied
            near = sorted(o for kind in links.get(s, {}).values() for o in kind if hops.get(o) == hops[s] - 1)
            k = hops[s] - base
            world = (f"via {near[0]}" if near else "via other scans") + (f" ({k} hops)" if k > 1 else "")
        rows.append(ties(s, world, hops=hops[s], t_std_um=None if d.fixed and not datum else d.translation_std_max_mm * 1e3,
                         t_dir=axis_text(d.translation_weak_direction), r_std_urad=d.rotation_std_max_rad * 1e6))
    rows.sort(key=lambda r: (r.t_std_um is None, -(r.t_std_um or 0.0)))  # largest 1σ first, the fixed scan last
    w = {k: c.weight_scale for k, c in a.classes.items()}
    faces = _faces_for(root, inp, params, face_cache, {}, cancelled)
    holds = _describe_overlap_holds(inp.edges, faces, w.get("edges", 1.0), a.transforms)
    return PreCheck(True, "", rows, holds, (), ref, w, tuple(b["position"] for b in a.cone_shifts.values()),
                    scan_centres=inp.centers or {}, transforms=a.transforms)


def _overlap_ties(inputs, representatives):
    """Group accepted overlaps and manual exclusions by device position."""
    used = {}
    for edge in inputs.edges:
        source = representatives.get(edge.source)
        target = representatives.get(edge.target)
        if source is not None and target is not None:
            used.setdefault(source, set()).add(target)
            used.setdefault(target, set()).add(source)
    left = {}
    for exclusion in inputs.edge_exclusions:
        source, target = (representatives.get(scan, scan) for scan in sorted(exclusion.scans))
        if source != target:
            left.setdefault(source, set()).add(target)
            left.setdefault(target, set()).add(source)
    return used, left


def _describe_overlap_holds(edges, faces, weight, transforms):
    """Summarize the directions supported by each overlap's surfaces."""
    holds = []
    for edge in edges:
        found, reason = faces[(edge.source, edge.target)]
        held = directions(edge.information, weight, found if found is not None else [],
                          to_world=transforms.get(edge.target))
        if found is not None and found.faces and not held["faces"]:
            reason = f"its faces hold less than {MIN_SHARE_TEXT} of the ICP's points each"
        holds.append(OverlapHold(edge.source, edge.target, held["sigmas_um"], held["faces"],
                                held["holds"], held["weakest"], reason))
    return holds


def changes(before: PreCheck | None, now: PreCheck) -> dict:
    """scan -> "176 → 240" where its 1σ moved since the Pre-check before (by 1 µm or more), "new" for a scan it did
    not have (a scan gone is not a row of this one). What switching a use did to which scan, and how much."""
    if before is None or not before.ok or not now.ok:
        return {}
    old = {r.scan: r.t_std_um for r in before.scans}
    out = {}
    for r in now.scans:
        if r.scan not in old:
            out[r.scan] = "new"
        elif r.t_std_um is not None and old[r.scan] is not None and abs(r.t_std_um - old[r.scan]) >= 1.0:
            out[r.scan] = f"{old[r.scan]:.0f} → {r.t_std_um:.0f}"
    return out
