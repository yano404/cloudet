"""Route selections in the object scene to saved catalogue edits."""

from functools import partial

import numpy as np
from PySide6.QtCore import QSignalBlocker

from cloudet.data.object_storage import objects_path
from cloudet.gui.common.action_menu import action_menu
from cloudet.gui.common.scene_content import CameraFit
from cloudet.gui.common.tree_updates import reveal_tree_key
from cloudet.gui.register.object_scene import ObjectTargetKind, catalogue_scene, face_title
from cloudet.register.mark_guides import assign_mark_guide, remove_mark_guide
from cloudet.register.object_undo import reversible_object_edit


class ObjectSceneActions:
    """Keep the placed view and the Objects tree pointed at the same face."""

    def __init__(self, tab):
        self.tab = tab
        self.window = tab.window
        self.browser = None
        self.face = None
        self.photos = set()

    def load(self, browser):
        """Use the scene and edit versions of one consistent Objects read."""
        self.browser = browser
        self.photos.intersection_update(browser.placed_photo)

    def show(self, face=None):
        """Display placed evidence for the selected catalogue face."""
        if self.browser is None:
            return
        self.face = face
        state = self.window.project_state.view
        scans = tuple(scan.id for scan in state.scans.enabled()
                      if scan.id in state.transforms and self.window.position_visibility.includes(scan.position_key))
        view = self.window.placed_view
        same_scene = view.content is not None and view.content.on_pick == self.pick
        scene = catalogue_scene(self.browser, scans, face, self.photos, on_pick=self.pick,
                                on_context=self.context, fit=CameraFit.KEEP if same_scene else CameraFit.SCENE)
        if same_scene and view.content.scans == scans:
            view.restyle(scene)
        else:
            view.show_focus(scene)

    def pick(self, target):
        """Select the exact indicated plane's face or one photogrammetry point."""
        if target.kind is ObjectTargetKind.PHOTO:
            self.photos.symmetric_difference_update({target.identity})
            self.show(self.face)
        elif target.kind is ObjectTargetKind.FACE:
            self._select_face(target.identity)
        elif linked := self.browser.mark_links.get(target.identity):
            self._select_face(linked)

    def context(self, target, position):
        """Present the applicable assignment commands beside the clicked plane."""
        if target.kind is not ObjectTargetKind.MARK:
            return
        guide = next((guide for guide in self.browser.guides if guide.key == target.identity), None)
        if guide is None:
            return
        commands = self._mark_commands(guide)
        action_menu(self.window.view3d.plotter, position, commands)

    def _mark_commands(self, guide):
        linked = self.browser.mark_links.get(guide.key)
        face = self.face
        editable = not self.window.files.read_only
        commands = []
        if linked is not None:
            title = face_title(self.browser.objects, linked)
            command = partial(self._edit_mark, remove_mark_guide, linked, guide, "Mark plane removal")
            commands.append((f"Remove from {title}", self._guard(command) if editable else None))
        elif face is not None:
            title = face_title(self.browser.objects, face)
            photos = self.browser.objects.face(face).photo
            points = [self.browser.placed_photo[name] for name in photos if name in self.browser.placed_photo]
            if points:
                distance = float(np.median(guide.plane.distances(points)))
                self.window.status(f"{guide.scan} · {distance:.3g} mm from {title} photogrammetry.", workspace="register")
            command = partial(self._edit_mark, assign_mark_guide, face, guide, "Mark plane assignment")
            commands.append((f"Add this Mark plane to {title}", self._guard(command) if editable else None))
        else:
            commands.append(("Select the destination face in the Browser", None))
        commands.append(("Show in Mark", self._guard(partial(self._show_in_mark, guide)) if editable else None))
        return tuple(commands)

    def _show_in_mark(self, guide):
        self.window.set_workspace("mark")
        page = self.window.mark_page
        page.scans.open_scan(guide.scan, on_open=lambda: self.window.project_state.mark.select(guide.plane_id))

    def _select_face(self, identity):
        with QSignalBlocker(self.tab.tree):
            item = reveal_tree_key(self.tab.tree, self.tab.items, ("face", identity))
        if item is not None:
            self.tab.selected(item)

    def _guard(self, command):
        return lambda: self.window.guard(command, workspace="register")

    def _edit_mark(self, edit, face, guide, label):
        root = self.browser.root
        version = dict(self.browser.versions)[objects_path(root)]
        self.save(label, partial(edit, root, face, guide, version))

    def save(self, label, command):
        """Save an edit and add its inverse to the window's Edit menu."""
        self.window.files.require_editable()
        root = self.browser.root
        objects, undo = reversible_object_edit(root, command)
        if undo is not None:
            self.window.edit_history.remember(label, root, partial(self._undo, root, undo))
        self.tab.publish_object_edit(objects)
        self.window.status(f"{label} saved.", workspace="register")

    def _undo(self, root, undo):
        self.tab.publish_object_edit(undo.apply(root))
        self.window.status("Catalogue edit undone.", workspace=self.window.workspace)
