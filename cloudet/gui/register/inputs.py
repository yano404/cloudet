"""Import, edit and save Register observations.

Each save checks that the record still matches what the dialog opened.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QDialog

from cloudet.data import files, photo_edits, photogrammetry
from cloudet.data.cone_sources import is_polyworks_cones
from cloudet.data.photo_tables import describe_photogrammetry
from cloudet.data.records import record_inputs
from cloudet.data.reference_tables import import_table
from cloudet.data.references import RefPoint, References
from cloudet.data.scans import known_scan_ids
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.long_message import LongMessage
from cloudet.gui.register.cone_import_dialog import PolyWorksDialog
from cloudet.gui.register.table_dialog import TableDialog
from cloudet.register import reference_points
from cloudet.register.polyworks_import import preview_polyworks, save_polyworks_import
from cloudet.register.reference_edits import save_reference_edit

__all__ = ["Inputs"]


class Inputs:
    """Open the shared reference and photogrammetry records for editing."""

    def __init__(self, window):
        self.window = window

    @property
    def root(self) -> Path:
        """Return the root of the currently open project."""
        return Path(self.window.project_state.view.root)

    def params(self):
        """Return the registration settings from the current project view."""
        return self.window.project_state.view.settings.registration

    def scan_ids(self) -> list[str]:
        """List scan IDs that can be used in the edit table."""
        return known_scan_ids(self.window.project_state.view.scans)

    def saved_references(self):
        """Use the shared records and the version used by the write guard."""
        catalogue = self.window.project_state.view.catalogue
        if catalogue.references is None:
            raise UserError(catalogue.reference_error or "The saved reference points are unavailable.")
        return catalogue.references

    # ------------------------------------------------------------------ observation table

    def edit_table(self, kind: str = "cones", key: tuple | None = None) -> None:
        """Open the requested tab and optionally select an observation."""
        self.window.files.require_editable()
        dialog = TableDialog(self.window, self, kind)
        if key is not None:
            dialog.select(key)
        self.window.dialogs.run(dialog)

    def save_points(self, base, rows, points, *, based_on: str) -> str:
        """Save the table's photogrammetry edits against the version it loaded."""
        self.window.files.require_editable()
        updated_photo, edits = photo_edits.apply_photo_rows(base, rows, points)
        try:
            with files.project_writer(self.root):
                path = photo_edits.save_point_table(self.root, updated_photo, edits, based_on=based_on)
                digest = photo_edits.photogrammetry_digest(self.root)
        except (OSError, ValueError) as e:
            raise UserError(f"photogrammetry not saved: {e}") from e
        self.window.project_state.revise_catalogue(photo=updated_photo, photo_digest=digest)
        self.window.files.inputs_changed()
        return (f"photogrammetry saved: {len(updated_photo.points)} points, {len(edits)} change(s) in {path.parent.name}/"
                f"{path.name}" + self._match_note())

    def save_cones(self, state, world, rows, parsed) -> str:
        """Save cone readings with their reference coordinates and edit records."""
        self.window.files.require_editable()
        base = state.references if world is state.references else References(world.points, world.edits)
        try:
            probe_edits = []
            updated_references = reference_points.apply_cone_rows(base, rows, parsed, probe_edits=probe_edits)
            observation_path, reference_path = save_reference_edit(self.root, state, updated_references, probe_edits)
        except (OSError, ValueError) as e:
            raise UserError(f"reference points not saved: {e}") from e
        self.window.files.inputs_changed(records=("markers",))
        return f"reference points saved: {observation_path.name} (the observations) and {reference_path.parent.name}/{reference_path.name}"

    def _match_note(self) -> str:
        if (self.root / "registration" / "photogrammetry_matches.json").is_file():
            return "; match again (Match to stickers): pairs of points that changed stop the adjustment until then"
        return ""

    # ------------------------------------------------------------------ Import… (cones)

    def import_cones(self) -> None:
        """Choose files and dispatch them to the matching reference importer."""
        self.window.files.require_editable()
        paths = [Path(path) for path in self.window.dialogs.open_files("Import reference points", "Tables (*.csv *.tsv *.txt);;All (*)")]
        if not paths:
            return
        if all(is_polyworks_cones(path.name) for path in paths):
            self.import_polyworks(paths)
        elif len(paths) == 1:
            self.import_cones_text(paths[0].read_text(encoding="utf-8-sig"), paths[0].name)
        else:
            raise UserError("Choose PolyWorks position exports together, or choose one reference table.")

    def import_polyworks(self, paths) -> None:
        """Show the proposed scan mapping before saving position readings."""
        self.window.files.require_editable()
        try:
            preview = preview_polyworks(self.root, paths)
            dialog = PolyWorksDialog(self.window, preview.proposals, preview.scans)
            if self.window.dialogs.run(dialog) != QDialog.Accepted or not dialog.plan or not dialog.plan.observations:
                return
            save_polyworks_import(self.root, preview, dialog.mappings(), dialog.plan.observations)
        except (OSError, ValueError) as error:
            raise UserError(str(error)) from error
        self.window.files.inputs_changed(records=("markers",))
        self.window.status(f"Imported {len(dialog.plan.observations)} PolyWorks cone observations" +
                        (f" · {' '.join(dialog.plan.notices)}" if dialog.plan.notices else ""), workspace="register")

    def import_cones_text(self, text: str, name: str) -> None:
        """Import probe readings or world coordinates after checking each row."""
        self.window.files.require_editable()
        state = self.saved_references()
        scan_ids = self.scan_ids()
        rows, per_scan = reference_points.parse_rows(text, source="file")
        for row in rows:
            row["source"] = row["source"].replace("file", name, 1)
        probe_edits = []
        if per_scan:
            incoming_keys = {(row["scan"].strip(), row["id"].strip()) for row in rows}
            retained_readings = References([
                RefPoint(point.name, None, [
                    reading for reading in point.observations if (reading.scan, point.name) not in incoming_keys
                ])
                for point in state.references.points
            ])
            parsed, checks = reference_points.validate_cone_rows(
                rows, scan_ids, world=state.references, sticker_names=state.sticker_names,
                also=retained_readings, default_sigma_mm=state.default_sigma_mm,
            )
            invalid_rows = {check.row for check in checks if check.level == "error"}
            accepted_rows = [row for index, row in enumerate(rows) if index not in invalid_rows]
            updated_references = reference_points.apply_cone_rows(
                state.references, accepted_rows, parsed, remove_missing=False, probe_edits=probe_edits,
            )
            points = {row["id"].strip() for row in accepted_rows}
            seen_in_multiple_scans = sum(
                1 for point in updated_references.points
                if point.name in points and len({reading.scan for reading in point.observations}) >= 2
            )
            default_sigma_count = sum(1 for check in checks if check.level == "info")
            summary = (f"{name}: probe values per scan (a scan column), each scan's own frame. {len(accepted_rows)} rows "
                       f"taken · {len(points)} cones · {seen_in_multiple_scans} in ≥ 2 scans · {len(invalid_rows)} rows not taken"
                       + (f" · {default_sigma_count} without σ take the file's {state.default_sigma_mm:g} mm" if default_sigma_count else "") + ".")
            details = "\n".join(f"line {c.row + 2}: {c.text}" for c in checks if c.level != "info")
        else:
            world_points, checks = import_table(text, source=name)
            updated_references = reference_points.import_world(state.references, world_points)
            summary = f"{name}: world coordinates (no scan column). {len(world_points.points)} cones, used as none (estimated)."
            details = "\n".join(f"line {c.row}: {c.text}" for c in checks)
        if self.window.dialogs.run(LongMessage(self.window, "Import reference points", summary, details,
                                           ok="Import")) != QDialog.Accepted:
            return
        try:
            observation_path, _ = save_reference_edit(self.root, state, updated_references, probe_edits, filename=name)
        except (OSError, ValueError) as e:
            raise UserError(f"reference points not saved: {e}") from e
        self.window.status(f"reference points imported from {name} into {observation_path.name}", workspace="register")
        self.window.files.inputs_changed(records=("markers",))


    def read_photogrammetry(self) -> None:
        """Choose a table of photogrammetry points to import."""
        self.window.files.require_editable()
        path = self.window.dialogs.open_file("Read photogrammetry", "Tables (*.csv *.tsv *.txt);;All (*)")
        if path:
            self.read_photogrammetry_file(path)

    def read_photogrammetry_file(self, path: str | Path) -> None:
        """Validate the table like the CLI and confirm replacement before saving."""
        self.window.files.require_editable()
        path = Path(path)
        self.window.status_now(f"Reading photogrammetry from {path.name} …", workspace="register")
        params = self.params()
        try:
            with files.capture_reads() as records:
                points = photo_edits.read_points_text(files.read_bytes(path).decode("utf-8-sig"), units=params.photogrammetry_units)
        except (OSError, ValueError) as e:
            raise UserError(f"{path.name} not read: {e}") from e
        count = len(points)
        point_count = f"{count} photogrammetry {'point' if count == 1 else 'points'}"
        lines = describe_photogrammetry(points, units=params.photogrammetry_units,
                             default_sigma_mm=params.photogrammetry_sigma_mm)
        catalogue = self.window.project_state.view.catalogue
        based_on = catalogue.photo_digest
        saved_photo = catalogue.photo
        replacement_note = f", replacing the {len(saved_photo.points)} currently saved" if saved_photo is not None else ""
        edits = load_point_edits_safe(self.root)
        head = f"{path.name} contains {lines[0]}. Save these photogrammetry points{replacement_note}?"
        if edits:
            head += f" This will remove the {len(edits)} recorded hand edit(s) from the point table."
        if self.window.dialogs.run(LongMessage(self.window, "Read photogrammetry", head, "\n".join(lines[1:]),
                                           ok="Save")) != QDialog.Accepted:
            self.window.status(f"Read {point_count} · import cancelled", workspace="register")
            return
        photos = photogrammetry.PhotoSet(points)
        try:
            with files.project_writer(self.root):
                photo_edits.save_imported_points(
                    self.root, photos, path, inputs=record_inputs(self.root, records), based_on=based_on,
                )
                digest = photo_edits.photogrammetry_digest(self.root)
        except photo_edits.TableChangedMeanwhile as error:
            raise UserError(str(error)) from error
        self.window.project_state.revise_catalogue(photo=photos, photo_digest=digest)
        self.window.status(f"Saved {point_count}" + self._match_note(), workspace="register")
        self.window.files.inputs_changed()


def load_point_edits_safe(root) -> list:
    """Read edits for the import preview when the saved table is readable."""
    try:
        return photo_edits.load_point_edits(root)
    except (OSError, ValueError):
        return []
