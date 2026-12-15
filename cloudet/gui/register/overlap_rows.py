"""Summarize each computed overlap, its diagnostics, and whether Adjust uses it."""

from __future__ import annotations

from dataclasses import dataclass

from cloudet.register.adjustment_inputs import edge_acceptance

from .observation_rows import overlap_rule_text, short_scan

__all__ = ["OverlapRow", "overlap_rows"]

@dataclass
class OverlapRow:
    source: str
    target: str
    status: str  # ICP: ok | failed | no_overlap
    blocks: int | None
    inliers: int | None
    rms_um: float | None
    used_next: bool  # Adjust now (the settings and the uses as they are) uses it
    why: str  # why not: the acceptance rule, "not used (setting)", or "excluded <date>: <reason>"
    excluded: bool  # left out by a decision (recorded)
    in_use: bool | None  # the adjustment in use used it (None: no adjustment, or the pair not in it)
    in_use_reason: str = ""
    chi2_dof: float | None = None
    test_chi2: float | None = None
    test_dof: int | None = None
    test_p: float | None = None
    by_rule: bool = False  # left out by the acceptance rule (blocks, inliers) or ICP's result
    setting_off: bool = False  # ICP overlaps are off in the settings
    approximate_check: bool = False

    @property
    def pair(self) -> tuple[str, str]:
        """Return the source and target scan IDs in registration order."""
        return self.source, self.target

    @property
    def differs(self) -> bool:
        """Tell whether the next Adjust will use the pair differently."""
        return self.in_use is not None and self.in_use != self.used_next

    def label(self) -> str:
        """Format the two scans for the overlap tree."""
        return f"{short_scan(self.source)} ↔ {short_scan(self.target)}"

    def flag(self) -> str:
        """Identify how the next adjustment uses the overlap and give any test p."""
        if self.excluded:
            return "✗ left out"
        if self.by_rule:
            return f"rule: {self.why}"
        if self.setting_off:
            return "not used (setting)"
        approximate = "≈" if self.approximate_check else ""
        return "✓" + (f" · p {approximate}{self.test_p:.2g}" if self.test_p is not None else "")

    def adjust_now(self) -> str:
        """What Adjust now (the settings and the uses as they are) does with it, in words."""
        if self.excluded:
            return "left out (use unticked" + (f": {self.why})" if self.why else ")")
        if self.by_rule:
            return f"left out by the rule: {self.why}"
        if self.setting_off:
            return "not used (setting: ICP overlaps off)"
        return "uses it"


def overlap_rows(edges, params, exclusions, doc: dict | None, *, positions=None) -> list[OverlapRow]:
    """One row per computed pair that overlaps (``edges``: the EdgeSet; ``doc``: the adjustment in use)."""
    in_use = {(overlap["source"], overlap["target"]): overlap for overlap in (doc or {}).get("edges", [])}
    excluded = {exclusion.pair for exclusion in exclusions}
    rows = []
    for (source, target), record in (edges.records.items() if edges is not None else ()):
        if record.status == "no_overlap":
            continue
        accepted, reason = edge_acceptance(record, params, exclusions, positions=positions)
        is_excluded = frozenset((source, target)) in excluded
        by_rule = not accepted and not is_excluded
        setting_off = accepted and not params.use_edges
        icp = record.result
        fitted = in_use.get((source, target), {})
        test = fitted.get("test") if fitted.get("used") else None
        if test and "p" not in test:
            test = None
        rows.append(OverlapRow(
            source, target, record.status, None if icp is None else int(icp.n_blocks),
            None if icp is None else int(icp.n_inliers),
            None if icp is None else float(icp.rmse_mm) * 1e3, bool(accepted and params.use_edges),
            "not used (setting)" if setting_off else overlap_rule_text(reason or record.message),
            is_excluded, (bool(fitted["used"]) if fitted else None), overlap_rule_text(str(fitted.get("reason", ""))),
            (fitted["chi2"] / fitted["dof"]) if fitted.get("dof") else None,
            None if not test else float(test["chi2"]), None if not test else int(test["dof"]),
            None if not test else float(test["p"]),
            by_rule=by_rule, setting_off=setting_off, approximate_check=bool(test and test.get("exact") is False)))
    return rows
