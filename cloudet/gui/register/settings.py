"""Register's saved settings and the effect of edits on its proposals."""

from functools import partial

from dataclasses import replace

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDoubleSpinBox, QGridLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from cloudet.data import object_storage, overlap_exclusions, photo_matches, photogrammetry
from cloudet.data.rules import RuleValues
from cloudet.data.settings import CloudetSettings, RegistrationParams, load_settings
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.jobs import JobName
from cloudet.gui.common.action_row import ActionRow
from cloudet.gui.common.cards import InformationCard
from cloudet.gui.common.notices import Notice
from cloudet.gui.common.settings_form import SettingsForm, SettingsRefresh, decimal_spin_box
from cloudet.gui.register import observation_rows, overlap_rows
from cloudet.register import overlaps as registration_overlaps, photo_matching
from cloudet.surfaces import level_proposals, mark_surfaces

from .photo_exclusions import PhotoExclusions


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
        ("Review calculation band", "v.review_band_mm", "mm"),
        ("Mark a face suspect when its points spread more than", "v.review_suspect_mad_um", "µm"),
    )),
)


class _ProbabilityEditor(QDoubleSpinBox):
    def textFromValue(self, value):  # noqa: N802 (Qt)
        return super().textFromValue(value).rstrip("0").rstrip(self.locale().decimalPoint())


_SECTIONS = {"r": "registration", "v": "rules"}


def _validate_pairing(settings):
    if not 0 < settings.rules.strong_p <= settings.rules.suspect_p <= 1:
        raise UserError("Enter 0 < strong p ≤ suspect p ≤ 1.")
    distance = settings.registration.photogrammetry_match_mm
    if not 0 < distance or settings.rules.photo_near_mm > distance:
        raise UserError("Enter a positive match distance and a warning distance within it.")


class RegisterSettings:
    """Edit both sections of the Register settings from the saved baseline."""

    def __init__(self, window):
        self.window = window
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
        self.photo_exclusions = PhotoExclusions(window)
        self.photo_exclusions.changed.connect(self.changed)
        content.addWidget(self.photo_exclusions)
        for title, lines in GROUPS:
            card = InformationCard(margins=(6, 4, 6, 4), layout_type=QGridLayout)
            group = card.layout()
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
        self.effect = Notice(role="caution")
        content.addWidget(self.effect)
        content.addStretch()
        scroll.setWidget(body)
        layout.addWidget(scroll, 1)
        self.restore_btn = QPushButton("Restore defaults")
        self.restore_btn.setToolTip("Restore the values shown on hover. Apply to use and save them.")
        self.apply_btn = QPushButton("Apply")
        self.apply_btn.setToolTip("Use and save the values in this project. What you set by hand stays.")
        self.restore_btn.clicked.connect(lambda: window.guard(self.restore))
        self.apply_btn.clicked.connect(lambda: window.guard(self.apply))
        layout.addLayout(ActionRow((self.restore_btn, self.apply_btn), alignment=Qt.AlignRight))
        self.dirty = QLabel("")
        self.dirty.setObjectName("muted")
        layout.addWidget(self.dirty)
        self.form = SettingsForm(lambda: window.files, self._values, self._write_values, self.apply_btn, self.dirty)

    def _add_row(self, grid, row, label, token, unit):
        section, key = token.split(".")
        default = getattr(self.defaults[section], key)
        probability = key.endswith("_p")
        minimum = 0.1 if key == "review_band_mm" else 0
        maximum = 1 if probability else 180 if unit == "°" else 10**8
        tip = f"Default: {default:g}" + (f" {unit}" if unit else "")
        editor = decimal_spin_box(
            bounds=(minimum, maximum), decimals=6 if probability else 1 if unit == "mm" else 0,
            step=0.001 if probability else 0.1 if unit == "mm" else 1, tooltip=tip,
            editor_type=_ProbabilityEditor if probability else QDoubleSpinBox,
        )
        editor.setGroupSeparatorShown(False)
        editor.setAlignment(Qt.AlignRight)
        editor.setFixedWidth(84)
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
        """Bring a clean form up to date without replacing unsubmitted edits."""
        if not self.form.draft.changes(self._values()):
            self.load(self.window.project_state.view.settings)

    def load(self, settings):
        """Present the saved values as the new form baseline."""
        self.form.load(settings)

    def _write_values(self, settings):
        self.photo_exclusions.set_values(settings.registration.photogrammetry_exclude,
                                         settings.registration.unmapped_photogrammetry_groups)
        for (section, key), editor in self.editors.items():
            editor.blockSignals(True)
            editor.setValue(getattr(getattr(settings, _SECTIONS[section]), key))
            editor.blockSignals(False)

    def _values(self):
        result = {name: {} for name in _SECTIONS.values()}
        for (section, key), editor in self.editors.items():
            result[_SECTIONS[section]][key] = int(editor.value()) if editor.decimals() == 0 else editor.value()
        result["registration"].update(self.photo_exclusions.values())
        return result

    def changed(self):
        """Show how many edits are waiting and enable Apply when they can be saved."""
        if self.form.changed():
            self.effect.clear()

    def restore(self):
        """Put the defaults into the draft for the user to apply."""
        self.form.restore(CloudetSettings())

    def apply(self):
        """Save the changed fields and report their effect on proposed results."""
        window = self.window
        files = window.files
        files.require_editable()
        if self.form.draft.saved is None:
            return
        window.status_now("Applying Register settings …", workspace="register")
        current = load_settings(window.project_state.view.root, warn=partial(window.status, workspace="register"))
        applied = self.form.save(baseline=current, validate=_validate_pairing)
        saved, patch = applied.saved, applied.patch
        self.load(saved)
        files.publish_settings(saved, SettingsRefresh.INPUTS)
        panes = window.register_panes
        rules = patch.sections["rules"]
        if {"same_plane_mm", "same_plane_deg"} & rules.keys():
            panes.review_left_behind()
        if "review_suspect_mad_um" in rules:
            panes.face_review.refresh_spread_warning()
        window.status("Register settings applied and saved", workspace="register")
        self.effect.clear()
        window.status("Applied · checking what changed…", workspace="register")
        view = window.project_state.view
        doc, _ = files.shown_doc()

        def describe(_job):
            return settings_effects(view.root, view.scans, doc, current, saved, catalogue=view.catalogue)

        def done(result):
            panes.present_result(JobName.REGISTER_SETTINGS,
                                 lambda foreground: self._show_effect(saved, result, foreground=foreground),
                                 current=lambda: window.project_state.view.settings == saved)

        window.job_queue.submit(JobName.REGISTER_SETTINGS, describe, done)
        if saved.rules.review_band_mm != current.rules.review_band_mm and panes.face_review.look is not None:
            panes.scans_tab.review.refresh_displayed()

    def _show_effect(self, settings, result, *, foreground):
        if self.form.draft.saved == settings and not self.form.draft.changes(self._values()):
            self.effect.setText("\n".join(line for line in result.splitlines() if "Count unavailable" in line))
            if foreground:
                self.window.status(result, 12000, workspace="register")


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


def settings_effects(root, scans, adjustment_document, before, after, *, catalogue=None):
    """Count effects in field order, changing one value at a time to attribute related threshold edits."""
    samples = _effect_readers(root, scans, adjustment_document, catalogue)

    def count(read, message, compare=lambda value: value):
        """Count keys whose comparison value changes, including missing keys."""
        try:
            left, right = read(previous_registration, previous_rules), read(next_registration, next_rules)
        except (OSError, ValueError):
            return "Count unavailable · " + message.format(n="—")
        changed_count = sum(compare(left.get(identity)) != compare(right.get(identity)) for identity in left.keys() | right.keys())
        return message.format(n=changed_count)

    # Absence and presence differ for pairing; for other keys the maps represent the same observations.
    descriptions = {
        "photogrammetry_match_mm": lambda: count(samples["pairings"],
            "on Match to stickers, {n} photogrammetry points pair with a different sticker (Objects)"),
        "photo_near_mm": lambda: count(samples["flags"], "{n} pairs change their ⚠ (Objects)"),
        "circle_plane_mm": lambda: count(samples["planes"],
            "in Objects, {n} Mark planes change which stickers lie on them"),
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
    if before.registration.photogrammetry_exclude != after.registration.photogrammetry_exclude:
        count_selected = len(after.registration.photogrammetry_exclude)
        messages.append(f"Applied · photogrammetry points from {count_selected} objects left out of the next Adjust")
    previous_registration, previous_rules = before.registration, before.rules
    for _, lines in GROUPS:
        for _, token, _ in lines:
            section, key = token.split(".")
            previous_section, requested_section = (previous_registration, after.registration) if section == "r" else (previous_rules, after.rules)
            was, value = getattr(previous_section, key), getattr(requested_section, key)
            if was == value:
                continue
            next_registration = replace(previous_registration, **{key: value}) if section == "r" else previous_registration
            next_rules = replace(previous_rules, **{key: value}) if section == "v" else previous_rules
            unit = " mm" if key.endswith("_mm") else "°" if key.endswith("_deg") else " µm" if key.endswith("_um") else ""
            messages.append(f"Applied · {_LABELS[key]} {was:g} → {value:g}{unit}: {descriptions[key]()}")
            previous_registration, previous_rules = next_registration, next_rules
    return "\n".join(messages)


def _effect_readers(root, scans, adjustment_document, catalogue):
    """Build readers that evaluate proposals without saving them."""
    def pairings(registration, rules):
        matched = photo_matching.match_project(root, registration, near_mm=rules.photo_near_mm, save=False)
        return {point.photo: point.marker for point in matched.used_pairs()}

    def flags(registration, rules):
        matches = photo_matches.load_matches(root) if catalogue is None else catalogue.matches
        return {point.photo: point.distance_mm is not None and point.distance_mm > rules.photo_near_mm
                for point in matches.used_pairs()} if matches is not None else {}

    def planes(registration, rules):
        return {f.key: f.circle_indices for f in mark_surfaces.mark_planes(root, values=rules)}

    def splits(registration, rules):
        objects = object_storage.load_objects(root) if catalogue is None else catalogue.objects
        points = photogrammetry.load_photogrammetry(root) if catalogue is None else catalogue.photo
        photo = {point.name: point.xyz for point in points.points} if points is not None else {}
        return level_proposals.level_proposals(objects, photo, rules) if objects is not None else {}

    def overlaps(registration, rules):
        return {row.pair: row.used_next for row in overlap_rows.overlap_rows(
            registration_overlaps.load_edges(root, scans), registration, overlap_exclusions.load_edge_exclusions(root), adjustment_document,
            positions=scans.position_representatives())}

    def tests(registration, rules):
        return {row.key: rules.test_level(row.p)
                for row in observation_rows.load_observation_rows(root, registration, adjustment_document, scans=scans, catalogue=catalogue)
                if row.p is not None and not row.approximate_check and row.status == "use"}

    return dict(pairings=pairings, flags=flags, planes=planes, splits=splits, overlaps=overlaps, tests=tests)
