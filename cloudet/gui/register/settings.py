"""Register's saved settings and the effect of edits on its proposals."""

from dataclasses import replace

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDoubleSpinBox, QGridLayout, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from cloudet.data.rules import RuleValues
from cloudet.data.store import RegistrationParams, load_settings, save_settings_changes
from cloudet.gui.common.errors import UserError


GROUPS = (
    ("PHOTOGRAMMETRY POINTS AND STICKERS", (
        ("Pair a point with a sticker within", "r.photogrammetry_match_mm", "mm"),
        ("Mark the pair ⚠ when farther than", "v.photo_near_mm", "mm"),
    )),
    ("A STICKER LIES ON A MARK PLANE WHEN", (
        ("Distance to the plane within", "v.circle_plane_mm", "mm"),
        ("Angle to the plane within", "v.circle_plane_deg", "°"),
    )),
    ("SPLIT A FACE INTO LEVELS WHEN", (
        ("Levels apart by at least", "v.step_gap_mm", "mm"),
        ("Each level thick within", "v.step_plane_mm", "mm"),
        ("Levels parallel within", "v.step_parallel_deg", "°"),
        ("A level on a line within (no tilt)", "v.step_line_mm", "mm"),
    )),
    ("USE AN ICP OVERLAP FROM THE START WHEN", (
        ("Blocks at least", "r.min_blocks", ""),
        ("Inlier points at least", "r.min_inliers", ""),
    )),
    ("FLAG A TEST WHEN p IS BELOW", (
        ("Suspect", "v.suspect_p", ""),
        ("Strong", "v.strong_p", ""),
    )),
    ("REVIEW: SAME FACE IN TWO SCANS WHEN", (
        ("Distance within", "v.same_plane_mm", "mm"),
        ("Angle within", "v.same_plane_deg", "°"),
        ("Take points within this distance of the face", "v.review_band_mm", "mm"),
        ("Mark a face suspect when its points spread more than", "v.review_suspect_mad_um", "µm"),
    )),
)


class _ProbabilityEditor(QDoubleSpinBox):
    def textFromValue(self, value):  # noqa: N802 (Qt)
        return super().textFromValue(value).rstrip("0").rstrip(self.locale().decimalPoint())


class RegisterSettings:
    def __init__(self, win):
        self.win = win
        self.before = None
        self.editors = {}
        self.defaults = {"r": RegistrationParams(), "v": RuleValues()}
        self.page = QWidget()
        layout = QVBoxLayout(self.page)
        layout.setContentsMargins(0, 0, 0, 0)
        scroll = self.scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        body = QWidget()
        content = QVBoxLayout(body)
        for title, lines in GROUPS:
            card = QWidget()
            card.setObjectName("registerSettingsCard")
            card.setStyleSheet("QWidget#registerSettingsCard { background: #fff; border: 1px solid #ddd; "
                               "border-radius: 4px; }")
            group = QGridLayout(card)
            group.setContentsMargins(6, 4, 6, 4)
            group.setHorizontalSpacing(5)
            group.setVerticalSpacing(2)
            group.setColumnStretch(0, 1)
            heading = QLabel(title)
            heading.setObjectName("muted")
            heading.setWordWrap(True)
            group.addWidget(heading, 0, 0, 1, 3)
            for row, (label, token, unit) in enumerate(lines, 1):
                self._add_row(group, row, label, token, unit)
            content.addWidget(card)
        self.effect = QLabel("")
        self.effect.setWordWrap(True)
        self.effect.setStyleSheet("color: #b45309")
        content.addWidget(self.effect)
        content.addStretch()
        scroll.setWidget(body)
        layout.addWidget(scroll, 1)
        actions = QHBoxLayout()
        actions.addStretch()
        self.restore_btn = QPushButton("Restore defaults")
        self.restore_btn.setToolTip("Restore the values shown on hover. Apply to use and save them.")
        self.apply_btn = QPushButton("Apply")
        self.apply_btn.setObjectName("primaryBtn")
        self.apply_btn.setToolTip("Use and save the values in this project. What you set by hand stays.")
        self.restore_btn.clicked.connect(lambda: win.guard(self.restore))
        self.apply_btn.clicked.connect(lambda: win.guard(self.apply))
        actions.addWidget(self.restore_btn)
        actions.addWidget(self.apply_btn)
        layout.addLayout(actions)
        self.dirty = QLabel("")
        self.dirty.setObjectName("muted")
        layout.addWidget(self.dirty)
        self.apply_btn.setEnabled(False)

    def _add_row(self, grid, row, label, token, unit):
        section, key = token.split(".")
        default = getattr(self.defaults[section], key)
        probability = key.endswith("_p")
        editor = _ProbabilityEditor() if probability else QDoubleSpinBox()
        editor.setDecimals(6 if probability else 1 if unit == "mm" else 0)
        editor.setRange(0.1 if key == "review_band_mm" else 0, 1 if probability else 180 if unit == "°" else 10**8)
        editor.setSingleStep(0.001 if probability else 0.1 if unit == "mm" else 1)
        editor.setGroupSeparatorShown(False)
        editor.setAlignment(Qt.AlignRight)
        editor.setFixedWidth(84)
        tip = f"Default: {default:g}" + (f" {unit}" if unit else "")
        editor.setToolTip(tip)
        editor.setAccessibleName(label)
        editor.valueChanged.connect(self.changed)
        self.editors[section, key] = editor
        name = QLabel(label)
        name.setWordWrap(True)
        name.setToolTip(tip)
        name.setBuddy(editor)
        units = QLabel(unit)
        units.setFixedWidth(22)
        grid.addWidget(name, row, 0)
        grid.addWidget(editor, row, 1)
        grid.addWidget(units, row, 2)

    def shown(self):
        if self.before is None or not any(self._changes().values()):
            self.load(self.win.project_state.view.settings)

    def load(self, settings):
        self.before = settings
        self.displayed = {}
        for (section, key), editor in self.editors.items():
            editor.blockSignals(True)
            editor.setValue(getattr(settings.registration if section == "r" else settings.rules, key))
            editor.blockSignals(False)
            self.displayed[section, key] = editor.value()
        self.changed()

    def _changes(self):
        out = {"r": {}, "v": {}}
        for (section, key), editor in self.editors.items():
            old = self.displayed[section, key]
            value = int(editor.value()) if editor.decimals() == 0 else editor.value()
            if value != old:
                out[section][key] = value
        return out

    def changed(self):
        if self.before is None:
            return
        changes = self._changes()
        count = sum(map(len, changes.values()))
        self.dirty.setText(f"{count} changed, not applied" if count else "")
        self.apply_btn.setEnabled(bool(count) and not self.win.files.read_only)
        if count:
            self.effect.clear()

    def restore(self):
        for (section, key), editor in self.editors.items():
            editor.setValue(getattr(self.defaults[section], key))

    def apply(self):
        self.win.files.require_editable()
        if self.before is None:
            return
        self.win.status_now("Applying Register settings …")
        changed = self._changes()
        current = load_settings(self.win.project_state.view.root, warn=self.win.status)
        # Keep drafts scoped to the fields edited in this tab.
        after = replace(current, registration=replace(current.registration, **changed["r"]),
                        rules=replace(current.rules, **changed["v"]))
        if not 0 < after.rules.strong_p <= after.rules.suspect_p <= 1:
            raise UserError("Enter 0 < strong p ≤ suspect p ≤ 1.")
        if not 0 < after.registration.photogrammetry_match_mm or after.rules.photo_near_mm > after.registration.photogrammetry_match_mm:
            raise UserError("Enter a positive match distance and a warning distance within it.")
        saved = save_settings_changes(self.win.project_state.view.root, current, after, warn=self.win.status)
        self.load(saved)
        self.win.files.inputs_changed()
        if {"same_plane_mm", "same_plane_deg"} & changed["v"].keys():
            self.win.register_panes.review_left_behind()
        if "review_suspect_mad_um" in changed["v"]:
            self.win.register_panes.face_review.refresh_spread_warning()
        self.win.status("Register settings applied and saved (settings.json)")
        self.effect.clear()
        self.win.status("Applied · checking what changed…")
        root, scans, doc = self.win.project_state.view.root, self.win.project_state.view.scans, self.win.files.shown_doc()[0]

        def describe(_cancelled):
            return settings_effects(root, scans, doc, current, saved)

        self.win.job_queue.submit("Register settings effects", describe, lambda result: self._show_effect(saved, result))
        if saved.rules.review_band_mm != current.rules.review_band_mm and self.win.register_panes.face_review.look is not None:
            self.win.register_panes.scans_tab.refresh_review()

    def _show_effect(self, settings, result):
        if self.before == settings and not any(self._changes().values()):
            self.effect.setText("\n".join(line for line in result.splitlines() if "Count unavailable" in line))
            self.win.status(result, 12000)


_LABELS = {
    "photogrammetry_match_mm": "pair within",
    "review_suspect_mad_um": "face spread warning",
    "review_band_mm": "Review face point distance",
    "photo_near_mm": "pair warning distance",
    "circle_plane_mm": "sticker on plane distance",
    "circle_plane_deg": "sticker on plane angle",
    "step_gap_mm": "level spacing",
    "step_plane_mm": "level thickness",
    "step_parallel_deg": "level parallelism",
    "step_line_mm": "level straightness",
    "min_blocks": "overlap blocks",
    "min_inliers": "overlap inlier points",
    "suspect_p": "suspect p",
    "strong_p": "strong p",
    "same_plane_mm": "Review same-face distance",
    "same_plane_deg": "Review same-face angle",
}


def settings_effects(root, scans, doc, before, after):
    """Count effects in field order, changing one value at a time to attribute related threshold edits."""
    samples = _effect_readers(root, scans, doc)

    def count(read, msg, compare=lambda value: value):
        try:
            left, right = read(old_reg, old_rules), read(new_reg, new_rules)
        except (OSError, ValueError):
            return "Count unavailable · " + msg.format(n="—")
        n = sum(compare(left.get(k)) != compare(right.get(k)) for k in left.keys() | right.keys())
        return msg.format(n=n)

    # Absence and presence differ for pairing; for other keys the maps represent the same observations.
    descriptions = {
        "photogrammetry_match_mm": lambda: count(samples["pairings"],
            "on Match to stickers, {n} photogrammetry points pair with a different sticker (Objects)"),
        "photo_near_mm": lambda: count(samples["flags"], "{n} pairs change their ⚠ (Objects)"),
        "circle_plane_mm": lambda: count(samples["planes"],
            "on opening Mark faces…, {n} Mark planes change which stickers lie on them (Objects)"),
        "step_gap_mm": lambda: count(samples["splits"], "{n} faces change whether they can be split into levels (Objects)", bool),
        "step_plane_mm": lambda: count(samples["splits"], "{n} faces change whether they can be split into levels (Objects)", bool),
        "step_parallel_deg": lambda: count(samples["splits"], "{n} faces change whether their levels are parallel (Objects)",
                                            lambda p: p and p["parallel"]),
        "step_line_mm": lambda: count(samples["splits"], "{n} faces change which levels have no tilt (Objects)",
                                        lambda p: p and p["levels_without_plane"]),
        "min_blocks": lambda: count(samples["overlaps"], "{n} overlaps change whether they are used from the start (Positions)"),
        "suspect_p": lambda: count(samples["tests"], "{n} observation rows change their test mark (Observations)"),
        "same_plane_mm": lambda: "the next Review compares planes with the new same-face values",
        "review_suspect_mad_um": lambda: "Review uses the new spread threshold to flag suspect faces",
        "review_band_mm": lambda: "Review uses the new distance to take points near the face",
    }
    descriptions.update(circle_plane_deg=descriptions["circle_plane_mm"], min_inliers=descriptions["min_blocks"],
                        strong_p=descriptions["suspect_p"], same_plane_deg=descriptions["same_plane_mm"])

    messages = []
    old_reg, old_rules = before.registration, before.rules
    for _, lines in GROUPS:
        for _, token, _ in lines:
            section, key = token.split(".")
            prev, wanted = (old_reg, after.registration) if section == "r" else (old_rules, after.rules)
            was, value = getattr(prev, key), getattr(wanted, key)
            if was == value:
                continue
            new_reg = replace(old_reg, **{key: value}) if section == "r" else old_reg
            new_rules = replace(old_rules, **{key: value}) if section == "v" else old_rules
            unit = " mm" if key.endswith("_mm") else "°" if key.endswith("_deg") else " µm" if key.endswith("_um") else ""
            messages.append(f"Applied · {_LABELS[key]} {was:g} → {value:g}{unit}: {descriptions[key]()}")
            old_reg, old_rules = new_reg, new_rules
    return "\n".join(messages)


def _effect_readers(root, scans, doc):
    from cloudet.gui.register.observation_rows import observation_rows
    from cloudet.gui.register.overlap_rows import overlap_rows
    from cloudet.data.objects import load_objects
    from cloudet.register.plane_levels import level_proposals
    from cloudet.register.object_inputs_view import mark_faces
    from cloudet.data.overlap_exclusions import load_edge_exclusions
    from cloudet.register.overlaps import load_edges
    from cloudet.data.photogrammetry import load_matches, load_photogrammetry
    from cloudet.register.photo_matching import match_project

    def pairings(reg, rules):
        matched = match_project(root, reg, near_mm=rules.photo_near_mm, save=False)
        return {p.photo: p.marker for p in matched.used_pairs()}

    def flags(reg, rules):
        matches = load_matches(root)
        return {p.photo: p.distance_mm is not None and p.distance_mm > rules.photo_near_mm
                for p in matches.used_pairs()} if matches is not None else {}

    def planes(reg, rules):
        return {f.key: f.circle_indices for f in mark_faces(root, values=rules)}

    def splits(reg, rules):
        objects = load_objects(root)
        points = load_photogrammetry(root)
        photo = {p.name: p.xyz for p in points.points} if points is not None else {}
        return level_proposals(objects, photo, rules) if objects is not None else {}

    def overlaps(reg, rules):
        return {row.pair: row.used_next for row in overlap_rows(
            load_edges(root, scans), reg, load_edge_exclusions(root), doc,
            positions=scans.position_representatives())}

    def tests(reg, rules):
        return {row.key: rules.test_level(row.p)
                for row in observation_rows(root, reg, doc, scans=scans) if row.p is not None and row.status == "use"}

    return dict(pairings=pairings, flags=flags, planes=planes, splits=splits, overlaps=overlaps, tests=tests)
