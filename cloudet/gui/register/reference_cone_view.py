"""Present a cone's observations, their ownership and registered coordinates."""

import numpy as np

from cloudet.core.se3 import transform_point
from cloudet.data.observation_ownership import ObservationExclusion, observation_owner
from cloudet.gui.common.scene_content import CameraFit, LabelledPoint, SceneContent, Stroke
from cloudet.register import reference_points


CONE_COLOUR = "#b45309"  # Reference cones in the placed view.


def cone_location(owner):
    """Describe where the coordinates belong while retaining the original edit key."""
    if owner.exclusion is ObservationExclusion.UNASSIGNED:
        return owner.exclusion.value
    return owner.storage_scan


class ReferenceConeView:
    """Show reference evidence in the card, tables and placed view."""
    def __init__(self, window):
        self.window = window

    def show(self, data, references) -> None:
        """Show the cone or reading selected in the browser and link its observations."""
        st = references
        dflt = st.default_sigma_mm
        if data[0] == "cones":
            pts = st.references.points
            n_obs = sum(len(p.observations) for p in pts)
            multi = sum(1 for p in pts if len({o.scan for o in p.observations}) >= 2)
            self.window.register_panes.set_card(f"<b>CONES</b> · {len(pts)} cones · {n_obs} probe values · {multi} in ≥ 2 scans<br>"
                              f"world: none (estimated from the scans)<br>σ obs: "
                              f"{'—' if dflt is None else f'{dflt:g} mm'} (file default)",
                              [("Edit in table…", lambda: self.window.register_panes.inputs.edit_table("cones"), "The probe values' table")],
                              tip="σ obs: the file default unless a row has its own")
            self.window.register_panes.table.select_keys([("cone", o.scan, p.name) for p in pts for o in p.observations])
            self.window.placed_view.show_focus(None)
            return
        p = st.references.point(data[1])
        scan = data[2] if data[0] == "cone_obs" else None
        w = "none — estimated from the scans" if p.world is None else (
            f"({p.world.xyz[0]:.3f}, {p.world.xyz[1]:.3f}, {p.world.xyz[2]:.3f}) · used as {p.world.use}")
        obs = next((o for o in p.observations if o.scan == scan), p.observations[0] if p.observations else None)
        sig = "" if obs is None else reference_points.point_sigma_text(obs.covariance)
        sig = f"{sig} mm (this row)" if sig else (f"{dflt:g} mm (file default)" if dflt is not None else "not given")
        src = "" if obs is None else f"<br>source: {obs.source or '—'}" + (f" · {obs.note}" if obs.note else "")
        owners = [observation_owner(self.window.project_state.view.scans, obs, marker=p.name) for obs in p.observations]
        owner = next((owner for owner in owners if owner.storage_scan == scan), owners[0] if owners else None)
        key = owner.record_key if owner else None
        xyz = ""
        if obs is not None and scan is not None and owner.exclusion is not ObservationExclusion.UNASSIGNED:
            xyz = f"<br>{scan}: ({obs.xyz[0]:.3f}, {obs.xyz[1]:.3f}, {obs.xyz[2]:.3f}) in its own frame"
        self.window.register_panes.set_card(f"<b>{p.name}</b> · REFERENCE POINT<br>world: {w}<br>"
                          f"seen in: {', '.join(cone_location(owner).replace('scan_', '') for owner in owners) or '—'}<br>"
                          f"σ obs: {sig}",
                          [("Edit in table…", lambda: self.window.register_panes.inputs.edit_table("cones", key),
                            "The probe values' table, at this row")] if key else [],
                          tip=f"use world as: none (fixed / with σ / start only: not yet)\nobservations: arm probe, each "
                              f"scan's frame{xyz.replace('<br>', chr(10))}{src.replace('<br>', chr(10))}")
        self.window.register_panes.table.select_keys([owner.record_key for owner in owners])
        self._focus_cone(p, owners, scan)

    def _focus_cone(self, reference, owners, selected_scan):
        """Show each registered observation of the same cone."""
        view = self.window.placed_view
        transforms = view.registered()
        points, scans, missing = [], [], []
        unassigned = False
        for row, (observation, owner) in enumerate(zip(reference.observations, owners)):
            transform = owner.saved_pose(transforms)
            if owner.exclusion is ObservationExclusion.UNASSIGNED:
                unassigned = True
                continue
            if transform is None:
                missing.append(observation.scan)
                continue
            position = transform_point(transform, np.asarray(observation.xyz, float))
            points.append(LabelledPoint(
                (reference.name, row), position, CONE_COLOUR, f"{reference.name} · {observation.scan}",
                size=7 if observation.scan == selected_scan else None, symbol="cross",
            ))
            scans.append(observation.scan)
        lines = tuple(Stroke(point.key, np.asarray([points[0].position, point.position]), "black", 3)
                      for point in points[1:])
        label = f"reference point {reference.name}" + (f" (not registered: {', '.join(missing)})" if missing else "")
        if unassigned:
            label += f" ({ObservationExclusion.UNASSIGNED.value})"
        view.show_focus(SceneContent(scans=tuple(scans), points=tuple(points), lines=lines,
                                     fit=CameraFit.MARKS, label=label))
