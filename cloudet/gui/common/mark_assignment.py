"""Offer the same Mark plane actions in the placed Register and Measure views."""

from functools import partial

from cloudet.register.mark_guides import MarkGuideChange


class MarkPlaneRequests:
    """Deliver a requested scan and plane after Mark has opened."""

    def __init__(self, activate):
        self._activate = activate
        self._display = None

    def subscribe(self, display):
        """Register the Mark workspace's display callback."""
        self._display = display

    def close(self):
        """Release the callback when Mark is closed."""
        self._display = None

    def show(self, scan, plane):
        """Enter Mark before notifying the page of the requested plane."""
        self._activate("mark")
        if self._display is not None:
            self._display(scan, plane)


def face_title(objects, face_id):
    """Name a face in the scope of its object."""
    face, owner = objects.face(face_id), objects.owner(face_id)
    return face.name if owner is None else f"{owner.name} › {face.name}"


def mark_assignment_commands(window, guide, selected, linked, objects, save):
    """Build the commands for the plane indicated by the operator."""
    editable = not window.files.read_only
    workspace = window.workspace

    def guarded(command):
        return (lambda: window.guard(command, workspace=workspace)) if editable else None

    if linked is not None:
        label = f"Remove from {face_title(objects, linked)}"
        command = partial(save, MarkGuideChange(guide, linked, assign=False))
        actions = [(label, guarded(command))]
    elif selected is not None:
        label = f"Add this Mark plane to {face_title(objects, selected)}"
        command = partial(save, MarkGuideChange(guide, selected, assign=True))
        actions = [(label, guarded(command))]
    else:
        actions = [("Select the destination face in the Browser", None)]
    actions.append(("Show in Mark", guarded(partial(window.mark_plane_requests.show, guide.scan, guide.plane_id))))
    return tuple(actions)
