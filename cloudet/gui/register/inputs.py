"""Import, edit and save Register observations.

Each save checks that the record still matches what the dialog opened.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QDialog

from cloudet.data import files, photo_edits, photogrammetry
from cloudet.data.cone_sources import is_polyworks_cones
from cloudet.data.photo_tables import describe_photogrammetry
from cloudet.data.operations.operation_updates import publish_authored_operation, record_operation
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

__all__ = ["Inputs"]


class Inputs:
    def __init__(self, window):
        self.window = window

    @property
    def root(self) -> Path:
        return Path(self.window.project_state.view.root)

    def params(self):
        return self.window.project_state.view.settings.registration

    def scan_ids(self) -> list[str]:
        return known_scan_ids(self.window.project_state.view.scans)

    def saved_references(self):
        """Use the shared records and the version used by the write guard."""
        catalogue = self.window.project_state.view.catalogue
        if catalogue.references is None:
            raise UserError(catalogue.reference_error or "The saved reference points are unavailable.")
        return catalogue.references

    # ------------------------------------------------------------------ observation table

    def edit_table(self, kind: str = "cones", key: tuple | None = None) -> None:
        self.window.files.require_editable()
        dlg = TableDialog(self.window, self, kind)
        if key is not None:
            dlg.select(key)
        self.window.dialogs.run(dlg)

    def save_points(self, base, rows, points, *, based_on: str) -> str:
        self.window.files.require_editable()
        pts, edits = photo_edits.apply_photo_rows(base, rows, points)
        try:
            with files.project_writer(self.root):
                path = photo_edits.save_point_table(self.root, pts, edits, based_on=based_on, authored=True)
                digest = photo_edits.photogrammetry_digest(self.root)
        except (OSError, ValueError) as e:
            raise UserError(f"photogrammetry not saved: {e}") from e
        self.window.project_state.revise_catalogue(photo=pts, photo_digest=digest)
        self.window.files.inputs_changed()
        return (f"photogrammetry saved: {len(pts.points)} points, {len(edits)} change(s) in {path.parent.name}/"
                f"{path.name}" + self._match_note())

    def save_cones(self, state, world, rows, parsed) -> str:
        self.window.files.require_editable()
        base = state.references if world is state.references else References(world.points, world.edits)
        try:
            new = reference_points.apply_cone_rows(base, rows, parsed)
            action = record_operation("register.cones.edit", values={"changes": new.edits[len(state.references.edits):]})
            mpath, rpath = reference_points.save_reference_points(self.root, new, based_on=state.based_on, operation=action)
        except (OSError, ValueError) as e:
            raise UserError(f"reference points not saved: {e}") from e
        self.window.files.inputs_changed(records=("markers",))
        return f"reference points saved: {mpath.name} (the observations) and {rpath.parent.name}/{rpath.name}"

    def _match_note(self) -> str:
        if (self.root / "registration" / "photogrammetry_matches.json").is_file():
            return "; match again (Match to stickers): pairs of points that changed stop the adjustment until then"
        return ""

    # ------------------------------------------------------------------ Import… (cones)

    def import_cones(self) -> None:
        self.window.files.require_editable()
        paths = [Path(p) for p in self.window.dialogs.open_files("Import reference points", "Tables (*.csv *.tsv *.txt);;All (*)")]
        if not paths:
            return
        if all(is_polyworks_cones(p.name) for p in paths):
            self.import_polyworks(paths)
        elif len(paths) == 1:
            self.import_cones_text(paths[0].read_text(encoding="utf-8-sig"), paths[0].name)
        else:
            raise UserError("Choose PolyWorks position exports together, or choose one reference table.")

    def import_polyworks(self, paths) -> None:
        self.window.files.require_editable()
        try:
            preview = preview_polyworks(self.root, paths)
            dlg = PolyWorksDialog(self.window, preview.proposals, preview.scans)
            if self.window.dialogs.run(dlg) != QDialog.Accepted or not dlg.plan or not dlg.plan.observations:
                return
            save_polyworks_import(self.root, preview, dlg.mappings(), dlg.plan.observations)
        except (OSError, ValueError) as error:
            raise UserError(str(error)) from error
        self.window.files.inputs_changed(records=("markers",))
        self.window.status(f"Imported {len(dlg.plan.observations)} PolyWorks cone observations" +
                        (f" · {' '.join(dlg.plan.notices)}" if dlg.plan.notices else ""), workspace="register")

    def import_cones_text(self, text: str, name: str) -> None:
        """Import probe readings or world coordinates after checking each row."""
        self.window.files.require_editable()
        st = self.saved_references()
        scans = self.scan_ids()
        rows, per_scan = reference_points.parse_rows(text, source="file")
        for r in rows:
            r["source"] = r["source"].replace("file", name, 1)
        if per_scan:
            keys = {(r["scan"].strip(), r["id"].strip()) for r in rows}
            kept = References([RefPoint(p.name, None, [o for o in p.observations if (o.scan, p.name) not in keys])
                               for p in st.references.points])
            kw = dict(world=st.references, sticker_names=st.sticker_names, also=kept,
                      default_sigma_mm=st.default_sigma_mm)
            parsed, checks = reference_points.validate_cone_rows(rows, scans, **kw)
            bad = {c.row for c in checks if c.level == "error"}
            taken = [r for i, r in enumerate(rows) if i not in bad]
            new = reference_points.apply_cone_rows(st.references, taken, parsed, remove_missing=False)
            points = {r["id"].strip() for r in taken}
            multi = sum(1 for p in new.points if p.name in points and len({o.scan for o in p.observations}) >= 2)
            infos = sum(1 for c in checks if c.level == "info")
            summary = (f"{name}: probe values per scan (a scan column), each scan's own frame. {len(taken)} rows "
                       f"taken · {len(points)} cones · {multi} in ≥ 2 scans · {len(bad)} rows not taken"
                       + (f" · {infos} without σ take the file's {st.default_sigma_mm:g} mm" if infos else "") + ".")
            details = "\n".join(f"line {c.row + 2}: {c.text}" for c in checks if c.level != "info")
        else:
            w, checks = import_table(text, source=name)
            new = reference_points.import_world(st.references, w)
            summary = f"{name}: world coordinates (no scan column). {len(w.points)} cones, used as none (estimated)."
            details = "\n".join(f"line {c.row}: {c.text}" for c in checks)
        if self.window.dialogs.run(LongMessage(self.window, "Import reference points", summary, details,
                                           ok="Import")) != QDialog.Accepted:
            return
        try:
            action = record_operation("register.cones.import", values={"file": name, "changes": new.edits[len(st.references.edits):]})
            mpath, _ = reference_points.save_reference_points(self.root, new, based_on=st.based_on, operation=action)
        except (OSError, ValueError) as e:
            raise UserError(f"reference points not saved: {e}") from e
        self.window.status(f"reference points imported from {name} into {mpath.name}", workspace="register")
        self.window.files.inputs_changed(records=("markers",))


    def read_photogrammetry(self) -> None:
        self.window.files.require_editable()
        path = self.window.dialogs.open_file("Read photogrammetry", "Tables (*.csv *.tsv *.txt);;All (*)")
        if path:
            self.read_photogrammetry_file(path)

    def read_photogrammetry_file(self, path: str | Path) -> None:
        """The vendor's CSV read and checked as ``cloudet photogrammetry <project> import`` does (its format and a
        name twice refuse the file; the count, σ and duplicate coordinates are reported),
        then written as that command writes it: the same registration/photogrammetry.json."""
        self.window.files.require_editable()
        path = Path(path)
        self.window.status_now(f"Reading photogrammetry from {path.name} …", workspace="register")
        params = self.params()
        try:
            with files.capture_reads() as records:
                points = photo_edits.read_points_text(files.read_bytes(path).decode("utf-8-sig"), units=params.photogrammetry_units)
        except (OSError, ValueError) as e:
            raise UserError(f"{path.name} not read: {e}") from e
        lines = describe_photogrammetry(points, units=params.photogrammetry_units,
                             default_sigma_mm=params.photogrammetry_sigma_mm)
        catalogue = self.window.project_state.view.catalogue
        based_on = catalogue.photo_digest
        old = catalogue.photo
        was = f", replacing its {len(old.points)} points" if old is not None else ""
        edits = load_point_edits_safe(self.root)
        head = (f"{path.name}: {lines[0]}. Saved to registration/photogrammetry.json{was}"
                + (f"; its {len(edits)} hand edit(s) recorded go with it" if edits else "") + ".")
        if self.window.dialogs.run(LongMessage(self.window, "Read photogrammetry", head, "\n".join(lines[1:]),
                                           ok="Save")) != QDialog.Accepted:
            self.window.status(f"Read {len(points)} photogrammetry points · import cancelled", workspace="register")
            return
        with files.project_writer(self.root):
            if photo_edits.photogrammetry_digest(self.root) != based_on:
                raise UserError("registration/photogrammetry.json changed during confirmation. Read file… again.")
            photos = photogrammetry.PhotoSet(points)
            inputs = record_inputs(self.root, records)
            action = record_operation("register.photo.import", values={"file": path.name, "inputs": inputs,
                                                                      "points": photogrammetry.photogrammetry_payload(photos)})
            with publish_authored_operation(self.root, action, photogrammetry.photogrammetry_update_paths(self.root)) as provenance:
                out = photogrammetry.save_photogrammetry(self.root, photos, inputs=(*inputs, provenance))
            digest = photo_edits.photogrammetry_digest(self.root)
        self.window.project_state.revise_catalogue(photo=photos, photo_digest=digest)
        self.window.status(f"read {len(points)} photogrammetry points into {out.parent.name}/{out.name}"
                        + self._match_note(), workspace="register")
        self.window.files.inputs_changed()


def load_point_edits_safe(root) -> list:
    try:
        return photo_edits.load_point_edits(root)
    except (OSError, ValueError):
        return []
