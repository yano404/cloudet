"""The observations' inputs as the new window enters them (layout design 12-01 evening: the input moved to the
OBSERVATIONS table): the cones' Edit table… and Import…, the photogrammetry's Edit table… and Read file…. One place
for the reading and the saving; the table dialog (:mod:`cloudet.app2.table_dialog`) and the buttons above the table
call it. Every save is made over the file as it was read (another window's save is never overwritten)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QDialog

from cloudet.data.references import references_path
from cloudet.ui.errors import UserError

__all__ = ["Inputs"]


class Inputs:
    def __init__(self, win):
        self.win = win

    @property
    def root(self) -> Path:
        return Path(self.win.project_root)

    def params(self):
        return self.win.settings.registration

    def scan_ids(self) -> list[str]:
        from cloudet.data.scans import known_scan_ids

        return known_scan_ids(self.win.scans)

    # ------------------------------------------------------------------ the table (R1b)

    def edit_table(self, kind: str = "cones", key: tuple | None = None) -> None:
        self.win.require_editable()
        from cloudet.app2.table_dialog import TableDialog

        self.win.refresh_from_disk()
        dlg = TableDialog(self.win, self, kind)
        if key is not None:
            dlg.select(key)
        self.win.run_dialog(dlg)
        self.win.inputs_changed()

    def save_points(self, base, rows, points, *, based_on: str) -> str:
        self.win.require_editable()
        from cloudet.data.photo_edits import apply_rows, save_point_table

        pts, edits = apply_rows(base, rows, points)
        try:
            path = save_point_table(self.root, pts, edits, based_on=based_on)
        except (OSError, ValueError) as e:
            raise UserError(f"photogrammetry not saved: {e}") from e
        return (f"photogrammetry saved: {len(pts.points)} points, {len(edits)} change(s) in {path.parent.name}/"
                f"{path.name}" + self._match_note())

    def save_cones(self, state, world, rows, parsed) -> str:
        self.win.require_editable()
        from cloudet.register.reference_points import apply_rows, save_reference_points
        from cloudet.data.references import References

        base = state.references if world is state.references else References(world.points, world.edits)
        try:
            new = apply_rows(base, rows, parsed)
            mpath, rpath = save_reference_points(self.root, new, based_on=state.based_on)
        except (OSError, ValueError) as e:
            raise UserError(f"reference points not saved: {e}") from e
        return f"reference points saved: {mpath.name} (the observations) and {rpath.parent.name}/{rpath.name}"

    def _match_note(self) -> str:
        if (self.root / "registration" / "photogrammetry_matches.json").is_file():
            return "; match again (Match to stickers): pairs of points that changed stop the adjustment until then"
        return ""

    # ------------------------------------------------------------------ Import… (cones)

    def import_cones(self) -> None:
        self.win.require_editable()
        from cloudet.data.cone_sources import is_polyworks_cones

        paths = [Path(p) for p in self.win.ask_open_files("Import reference points", "Tables (*.csv *.tsv *.txt);;All (*)")]
        if not paths:
            return
        if all(is_polyworks_cones(p.name) for p in paths):
            self.import_polyworks(paths)
        elif len(paths) == 1:
            self.import_cones_text(paths[0].read_text(encoding="utf-8-sig"), paths[0].name)
        else:
            raise UserError("Choose PolyWorks position exports together, or choose one reference table.")

    def import_polyworks(self, paths) -> None:
        self.win.require_editable()
        from cloudet.app2.polyworks_dialog import PolyWorksDialog
        from cloudet.data.objects import now
        from cloudet.register.reference_points import (
            apply_polyworks_cones,
            load_reference_points,
            save_reference_points,
        )
        from cloudet.register.polyworks_cones import apply_mappings, propose_polyworks_mappings
        from cloudet.data.scans import ScanSet, load_scans, save_scans

        self.win.refresh_from_disk()
        scans = self.win.scans
        record = references_path(self.root)
        before = record.read_bytes() if record.is_file() else None
        state = load_reference_points(self.root)
        if state.unfinished:
            raise UserError("Finish the pending save in Edit table… before importing PolyWorks observations.")
        from cloudet.data.markers import load_markers

        proposals = propose_polyworks_mappings(paths, scans, load_markers(self.root) or ())
        dlg = PolyWorksDialog(self.win, proposals, scans)
        if self.win.run_dialog(dlg) != QDialog.Accepted or not dlg.plan or not dlg.plan.observations:
            return
        current_scans = load_scans(self.root)
        if scans != (current_scans if current_scans is not None else ScanSet()):
            raise UserError("Scan definitions changed while previewing the import. Open Import… again.")
        current = record.read_bytes() if record.is_file() else None
        if current != before or load_reference_points(self.root).based_on != state.based_on:
            raise UserError("Reference points changed while previewing the import. Open Import… again.")

        mappings = dlg.mappings()
        decisions = ["default accepted" if (before.position, before.scan_ids) == (after.position, after.scan_ids)
                     and (not before.position_id or after.position_id == before.position_id) else "edited"
                     for before, after in zip(proposals, mappings)]
        new_scans, bound = apply_mappings(scans, mappings, decisions=decisions)
        refs = apply_polyworks_cones(state.references, dlg.plan.observations, new_scans)
        at = now()
        for proposal, mapping, position, decision in zip(proposals, mappings, bound, decisions):
            refs.edits.append({"at": at, "op": "assign PolyWorks file", "target": mapping.path.name,
                               "before": {"position": proposal.position, "scans": list(proposal.scan_ids)},
                               "after": {"position": mapping.position, "position_id": position.position_id,
                                         "scans": list(mapping.scan_ids),
                                         "decided_by": decision}})

        if new_scans != scans:
            save_scans(self.root, new_scans)
        try:
            save_reference_points(self.root, refs, based_on=state.based_on)
        except (OSError, ValueError):
            current = record.read_bytes() if record.is_file() else None
            # Once references.json is written, its existing recovery uses the confirmed scans.
            if new_scans != scans and current == before and load_scans(self.root) == new_scans:
                save_scans(self.root, scans)
            raise
        self.win.inputs_changed()
        self.win.status(f"Imported {len(dlg.plan.observations)} PolyWorks cone observations" +
                        (f" · {' '.join(dlg.plan.notices)}" if dlg.plan.notices else ""))

    def import_cones_text(self, text: str, name: str) -> None:
        """Import… of a file (R1): what it holds said first; probe values replace those of the same scan and ID (the
        others kept), world positions are set (used as none); rows with an error are not taken (said, line by line)."""
        self.win.require_editable()
        from cloudet.register.reference_points import (
            apply_rows,
            check_rows,
            import_world,
            load_reference_points,
            parse_rows,
            save_reference_points,
        )
        from cloudet.data.references import RefPoint, References, import_table
        from cloudet.ui.long_message import LongMessage

        self.win.refresh_from_disk()
        st = load_reference_points(self.root)
        scans = self.scan_ids()
        rows, per_scan = parse_rows(text, source="file")
        for r in rows:
            r["source"] = r["source"].replace("file", name, 1)
        if per_scan:
            keys = {(r["scan"].strip(), r["id"].strip()) for r in rows}
            kept = References([RefPoint(p.name, None, [o for o in p.observations if (o.scan, p.name) not in keys])
                               for p in st.references.points])
            kw = dict(world=st.references, sticker_names=st.sticker_names, also=kept,
                      default_sigma_mm=st.default_sigma_mm)
            _, checks = check_rows(rows, scans, **kw)
            bad = {c.row for c in checks if c.level == "error"}
            taken = [r for i, r in enumerate(rows) if i not in bad]
            parsed, _ = check_rows(taken, scans, **kw)
            new = apply_rows(st.references, taken, parsed, remove_missing=False)
            points = {r["id"].strip() for r in taken}
            multi = sum(1 for p in new.points if p.name in points and len({o.scan for o in p.observations}) >= 2)
            infos = sum(1 for c in checks if c.level == "info")
            summary = (f"{name}: probe values per scan (a scan column), each scan's own frame. {len(taken)} rows "
                       f"taken · {len(points)} cones · {multi} in ≥ 2 scans · {len(bad)} rows not taken"
                       + (f" · {infos} without σ take the file's {st.default_sigma_mm:g} mm" if infos else "") + ".")
            details = "\n".join(f"line {c.row + 2}: {c.text}" for c in checks if c.level != "info")
        else:
            w, checks = import_table(text, source=name)
            new = import_world(st.references, w)
            summary = f"{name}: world coordinates (no scan column). {len(w.points)} cones, used as none (estimated)."
            details = "\n".join(f"line {c.row}: {c.text}" for c in checks)
        if self.win.run_dialog(LongMessage(self.win, "Import reference points", summary, details,
                                           ok="Import")) != QDialog.Accepted:
            return
        try:
            mpath, _ = save_reference_points(self.root, new, based_on=st.based_on)
        except (OSError, ValueError) as e:
            raise UserError(f"reference points not saved: {e}") from e
        self.win.status(f"reference points imported from {name} into {mpath.name}")
        self.win.inputs_changed()

    # ------------------------------------------------------------------ Read file… (photogrammetry, R1a)

    def read_photogrammetry(self) -> None:
        self.win.require_editable()
        path = self.win.ask_open_file("Read photogrammetry", "Tables (*.csv *.tsv *.txt);;All (*)")
        if path:
            self.read_photogrammetry_file(path)

    def read_photogrammetry_file(self, path: str | Path) -> None:
        """The vendor's CSV read and checked as ``cloudet photogrammetry <project> import`` does (its format and a
        name twice refuse the file; the count, σ and duplicate coordinates are reported),
        then written as that command writes it: the same registration/photogrammetry.json."""
        self.win.require_editable()
        from cloudet.data.photo_edits import file_digest, read_points_text
        from cloudet.data.photogrammetry import describe_photogrammetry
        from cloudet.data.files import capture_reads, read_bytes
        from cloudet.data.records import record_inputs
        from cloudet.data.photogrammetry import PhotoSet, load_photogrammetry, save_photogrammetry
        from cloudet.ui.long_message import LongMessage

        path = Path(path)
        self.win.status_now(f"Reading photogrammetry from {path.name} …")
        self.win.refresh_from_disk(precheck=False)
        params = self.params()
        try:
            with capture_reads() as records:
                points = read_points_text(read_bytes(path).decode("utf-8-sig"), units=params.photogrammetry_units)
        except (OSError, ValueError) as e:
            raise UserError(f"{path.name} not read: {e}") from e
        lines = describe_photogrammetry(points, units=params.photogrammetry_units,
                             default_sigma_mm=params.photogrammetry_sigma_mm)
        based_on = file_digest(self.root)
        try:
            old = load_photogrammetry(self.root)
            was = f", replacing its {len(old.points)} points" if old is not None else ""
        except (OSError, ValueError) as e:
            was = f", replacing a file that cannot be read ({e})"
        edits = load_point_edits_safe(self.root)
        head = (f"{path.name}: {lines[0]}. Saved to registration/photogrammetry.json{was}"
                + (f"; its {len(edits)} hand edit(s) recorded go with it" if edits else "") + ".")
        if self.win.run_dialog(LongMessage(self.win, "Read photogrammetry", head, "\n".join(lines[1:]),
                                           ok="Save")) != QDialog.Accepted:
            self.win.status(f"Read {len(points)} photogrammetry points · import cancelled")
            return
        if file_digest(self.root) != based_on:  # saved meanwhile (the other window, the CLI): not overwritten
            raise UserError("registration/photogrammetry.json changed while this was asked: nothing was written; "
                            "Read file… again")
        out = save_photogrammetry(self.root, PhotoSet(points), inputs=record_inputs(self.root, records))
        self.win.status(f"read {len(points)} photogrammetry points into {out.parent.name}/{out.name}"
                        + self._match_note())
        self.win.inputs_changed()


def load_point_edits_safe(root) -> list:
    from cloudet.data.photo_edits import load_point_edits

    try:
        return load_point_edits(root)
    except (OSError, ValueError):
        return []
