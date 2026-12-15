"""Offer the same Mark plane actions in the placed Register and Measure views."""

from functools import partial

from cloudet.data.objects import catalogue_face_title
from cloudet.gui.project_selection import PlaneKey
from cloudet.surfaces.mark_guides import MarkGuideChange


def mark_assignment_commands(window, guide, selected, linked, objects, save):
    """Build the commands for the plane indicated by the operator."""
    editable = not window.files.read_only
    workspace = window.workspace

    def guarded(command):
        return (lambda: window.guard(command, workspace=workspace)) if editable else None

    if linked is not None:
        command = partial(save, MarkGuideChange(guide, linked, assign=False))
        actions = [("Unlink Mark plane", guarded(command), f"Remove from {catalogue_face_title(objects, linked)}.")]
    elif selected is not None:
        command = partial(save, MarkGuideChange(guide, selected, assign=True))
        actions = [("Link Mark plane", guarded(command), f"Add to {catalogue_face_title(objects, selected)}.")]
    else:
        actions = [("Select the destination face in the Browser", None)]
    actions.append(("Show in Mark", guarded(partial(window.navigate, "mark", "plane", PlaneKey(guide.scan, guide.plane_id)))))
    return tuple(actions)
