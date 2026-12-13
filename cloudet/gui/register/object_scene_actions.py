"""Route selections in the object scene to saved catalogue edits."""

from functools import partial

from PySide6.QtCore import Qt

from cloudet.gui.common.catalogue_selection import CATALOGUE_TYPES
from cloudet.gui.common.objects_model import REGISTER_ROW_ROLE
from cloudet.gui.common.jobs import JobPurpose, RequestOptions
from cloudet.gui.common.action_menu import action_menu
from cloudet.gui.common.scene_content import CameraFit
from cloudet.gui.common.selection import selected_marks
from cloudet.core.text import counted
from cloudet.gui.project_selection import FaceInputKey, FaceKey, ReferenceConeKey
from cloudet.gui.register.object_scene import (
    ObjectTargetKind, catalogue_scene,
)
from cloudet.gui.register.object_scene_edits import ObjectSceneEdits
from cloudet.gui.register.sticker_pair_edits import StickerPairEdits
from cloudet.gui.register.sticker_pair_scene import pair_scene, pair_view_bounds
from cloudet.gui.common.scene import FOCUS_HALF_MM
from cloudet.data.object_edits import photo_owners


class ObjectSceneActions:
    """Keep the placed view and the Objects tree pointed at the same face."""

    def __init__(self, tab):
        self.tab = tab
        self.window = tab.window
        self.browser = None
        self.face = None
        self.photo_frame = False
        self.show_unassigned_pairs = False
        self.pair_photo = None
        self.edits = ObjectSceneEdits(tab, self.clear_photos)
        self.pair_edits = StickerPairEdits(tab)
        self._outline_version = None
        self._outlines = ()
        self._outline_reads = self.window.job_queue.latest(
            JobPurpose.REQUEST, self._prepare_object_outlines, self._adopt_object_outlines,
            options=RequestOptions(current=self._wants_object_outlines),
        )

    def load(self, browser):
        """Use the scene and edit versions of one consistent Objects read."""
        if browser is not self.browser:
            self.pair_photo = None
        if self.browser is not None and self.browser.root != browser.root:
            self.photo_frame = False
            self.show_unassigned_pairs = False
        self.browser = browser

    @property
    def photos(self):
        """Return the selected points still present in the displayed catalogue."""
        names = self.window.project_state.selection.photo_names
        photo = self.browser.photo if self.browser is not None else None
        return {name for name in names if photo is not None and photo.get(name) is not None}

    def show(self, face=None, *, unassigned=False):
        """Display placed evidence for the selected catalogue face."""
        if self.browser is None:
            return
        changed_face = self.face != face
        self.face = face
        self.show_unassigned_pairs = unassigned
        state = self.window.project_state.view
        scans = tuple(scan.id for scan in state.scans.enabled()
                      if not self.photo_frame and scan.id in state.transforms
                      and self.window.position_visibility.includes(scan.position_key))
        self._request_object_outlines(state, scans)
        view = self.window.placed_view
        same_scene = view.content is not None and view.content.on_pick == self.pick
        scene = catalogue_scene(self.browser, scans, face, self.photos, on_pick=self.pick,
                                on_context=self.context, on_region=self.select_photos, on_escape=self.escape,
                                photo_frame=self.photo_frame, guides=self._outlines,
                                fit=CameraFit.KEEP if same_scene and view.content.scans == scans else CameraFit.SCENE)
        layout = self.browser.pairing
        names = self._visible_pair_names()
        if layout is not None and names is not None:
            if self.pair_photo not in layout.matchable or self.pair_photo not in names or self.window.files.read_only:
                self.pair_photo = None
            scene = pair_scene(scene, layout, names, self.photos, self.pair_photo)
        else:
            self.pair_photo = None
        if same_scene and view.content.scans == scans:
            view.restyle(scene)
        else:
            view.show_focus(scene)
        if changed_face and face is not None and layout is not None:
            bounds = pair_view_bounds(layout, self.browser.objects.face(face).photo, minimum_half_mm=FOCUS_HALF_MM)
            self._focus_pair_view(bounds)

    def _request_object_outlines(self, view, scans):
        planes = tuple(plane for plane in view.catalogue.mark_planes if plane.scan in scans)
        version = tuple((plane.scan, plane.record.plane_id, plane.record.version) for plane in planes)
        version += tuple((scan, view.transforms[scan].tobytes()) for scan in scans)
        wanted = self._outline_reads.wanted
        if self._outline_version == version or (wanted is not None and wanted.versions == version):
            return
        self._outlines = ()
        self._outline_version = None
        if not planes:
            self._outline_version = version
            self._outline_reads.cancel()
            return
        state = self.window.project_state
        self._outline_reads.request(state.request("Object outlines", scans, version))

    def _wants_object_outlines(self, request):
        return self.tab.shows_objects() and self.window.project_state.accepts(request)

    def _prepare_object_outlines(self, request):
        state = self.window.project_state
        view = state.view
        scans = request.selection
        transforms = {scan: view.transforms[scan] for scan in scans if scan in view.transforms}
        planes, cache = view.catalogue.mark_planes, state.mark_guides

        # The outline cache checks the attachments before and after sampling.
        return lambda job: cache.place_guides(planes, transforms, cancelled=job.cancelled)

    def _adopt_object_outlines(self, request, worker):
        if worker.error is not None:
            self.window.status(f"Could not read Mark outlines: {worker.error}", workspace="register")
            return
        self._outline_version = request.versions
        self._outlines = worker.result
        selected = self.window.project_state.selection.first(CATALOGUE_TYPES)
        if not isinstance(selected, ReferenceConeKey):
            self.show(self.face, unassigned=self.show_unassigned_pairs)

    def _focus_pair_view(self, bounds):
        if bounds is not None:
            centre, half_extent = bounds
            self.window.view3d.focus_at(centre, half_extent=half_extent)

    def _visible_pair_names(self):
        if self.photo_frame or self.browser.pairing is None:
            return None
        if self.face is not None:
            return tuple(self.browser.objects.face(self.face).photo)
        if self.show_unassigned_pairs:
            return tuple(name for name in self.browser.pairing.photo
                         if self.browser.objects.face_of_photo(name) is None)
        return None

    def pick(self, target, modifiers=Qt.NoModifier):
        """Select the exact indicated plane's face or one photogrammetry point."""
        if target.kind is ObjectTargetKind.STICKER:
            if self.pair_photo is not None:
                self.pair_edits.link(self.browser, self.pair_photo, target.identity)
            return
        face = self._target_face(target)
        if target.kind is ObjectTargetKind.PHOTO:
            names = selected_marks(self.photos, (target.identity,), modifiers)
            clicked = None if modifiers & Qt.ShiftModifier else target.identity
            self._set_photos(names, clicked=clicked)
        elif face is not None:
            self._select_face(face)

    def select_photos(self, targets, modifiers=Qt.NoModifier):
        """Highlight the photogrammetry points inside the completed rectangle."""
        self._set_photos(selected_marks(self.photos, (target.identity for target in targets),
                                        modifiers, rectangle=True))

    def show_photo(self, name=None):
        """Show selected photo points, using their own frame when unregistered."""
        if self.browser is None:
            return
        self.photo_frame = not self.browser.placed_photo
        if name is None:
            self.show(self.face, unassigned=self.show_unassigned_pairs)
        else:
            self._set_photos({name}, primary=name)
            if self.browser.pairing is not None:
                self._focus_pair_view(pair_view_bounds(self.browser.pairing, (name,)))

    def disarm_pairing(self):
        """Cancel the armed sticker link when the Browser selection changes."""
        self.pair_photo = None

    def show_selected_photos(self, *, focus=False):
        """Show the shared photo selection in its frame."""
        names = self.photos
        if names and self.browser is not None:
            self.photo_frame = not self.browser.placed_photo
            self._show_photo_selection()
            if focus and len(names) == 1 and self.browser.pairing is not None:
                self._focus_pair_view(pair_view_bounds(self.browser.pairing, names))

    def clear_photos(self):
        """Clear the shared selection following a catalogue edit."""
        self.disarm_pairing()
        self.window.project_state.select_photo_points(())
        self.tab.present_catalogue_selection()

    def _set_photos(self, names, *, clicked=None, primary=None):
        available = self._visible_pair_names()
        matchable = self.browser.pairing.matchable if available is not None else ()
        self.pair_photo = clicked if clicked in names and clicked in (available or ()) and clicked in matchable else None
        if self.pair_photo is not None:
            names = {self.pair_photo}
        self.window.project_state.select_photo_points(names, primary=primary or clicked)
        self.tab.present_catalogue_selection(scroll=True)
        if self.pair_photo is not None:
            message = "Click a hollow sticker to pair it, or right-click the point to move it."
        elif names:
            message = f"{counted(len(names), 'photogrammetry point')} selected · right-click to move"
        else:
            message = "Click or drag with the selection modifier to select photogrammetry points."
        self.window.status(message, workspace="register")

    def _show_photo_selection(self):
        faces = (self.browser.objects.face_of_photo(name) for name in self.photos)
        sources = {face.id if face is not None else None for face in faces}
        if not sources:
            face = self.face
        else:
            face = next(iter(sources)) if len(sources) == 1 else None
        self.show(face, unassigned=sources == {None})

    def _target_face(self, target):
        if target.kind is ObjectTargetKind.FACE:
            return target.identity
        if target.kind is ObjectTargetKind.MARK:
            return self.browser.mark_links.get(target.identity)
        if target.kind is not ObjectTargetKind.PHOTO:
            return None
        face = self.browser.objects.face_of_photo(target.identity)
        return face.id if face is not None else None

    def context(self, target, position):
        """Present the applicable assignment commands beside the clicked plane."""
        if self.tab.reads.wanted is not None:
            self.edits.show_updating()
            return
        face = self._target_face(target)
        names = self.photos
        if target.kind is ObjectTargetKind.PHOTO and target.identity not in names:
            names = {target.identity}
        commands = self._face_commands(face, names)
        if names:
            commands.extend(self._photo_commands(tuple(sorted(names))))
        if target.kind is ObjectTargetKind.PHOTO:
            commands.extend(self.pair_edits.commands(self.browser, target.identity))
        if target.kind is ObjectTargetKind.MARK:
            guide = next((guide for guide in self._outlines if guide.key == target.identity), None)
            if guide is not None:
                commands.extend(self.edits.mark_commands(self.browser, self.face, guide))
        action_menu(self.window.view3d.plotter, position, commands)

    def browser_context(self, position):
        """Offer the same commands for a face or photo point in the Browser."""
        tree = self.tab.tree
        key = tree.indexAt(position).data(REGISTER_ROW_ROLE)
        if self.browser is None or not key or key[0] not in ("face", "photo"):
            return
        if self.tab.reads.wanted is not None:
            self.edits.show_updating()
            return
        if key[0] == "face":
            commands = self._face_commands(key[1], self.photos)
        else:
            owner = self.browser.objects.face_of_photo(key[1])
            names = self.photos if key[1] in self.photos else {key[1]}
            commands = self._face_commands(owner.id if owner is not None else None, names)
            commands.extend(self._photo_commands(tuple(sorted(names))))
            commands.extend(self.pair_edits.commands(self.browser, key[1]))
        action_menu(tree, tree.viewport().mapToGlobal(position), commands)

    def _face_commands(self, face, names):
        browser = self.browser
        objects = browser.objects
        editable = not self.window.files.read_only
        commands = []
        if face is not None:
            scopes, blocked = self.edits.face_destinations(browser, face)
            can_move = len(blocked) < len(scopes)
            tip = "Choose an object in the list." if can_move else "No other object can receive this face."
            move = self._guard(partial(self.edits.move_face, browser, face, scopes, blocked)) if editable and can_move else None
            delete = self._guard(partial(self.edits.delete_face, browser, face)) if editable else None
            commands.extend((("Move face to another object…", move, tip), ("Delete face", delete)))
            names = names or objects.face(face).photo
        if face is not None or names:
            names = tuple(sorted(names))
            requested = set(names)
            can_move_points = requested and any(not requested <= set(other.photo) for _, other in objects.faces())
            move = self._guard(partial(self.edits.move_photos, browser, names)) if editable and can_move_points else None
            commands.append(("Move points to…", move, "Choose a receiving face for the photogrammetry points."))
        return commands

    def _photo_commands(self, names):
        objects = self.browser.objects
        owners = photo_owners(objects, names)
        commands = []
        if len(owners) == 1:
            owner = owners.pop()
            title = objects.object(owner).name if owner is not None else "Unassigned"
            edit = partial(self.edits.new_face, self.browser, names, title)
            commands.append((f"New face from {counted(len(names), 'point')}…",
                             self._guard(edit) if not self.window.files.read_only else None,
                             f"Create a face in {title} with the chosen points."))
        else:
            commands.append(("Select points from one object to create a face", None))
        if any(self.browser.photo.get(name).use for name in names):
            exclude = partial(self.edits.exclude_photo, self.browser, names)
            matches = self.browser.matches
            paired = sum(pair.photo in names for pair in matches.used_pairs()) if matches is not None else 0
            label = "Don't use this point" if len(names) == 1 else "Don't use these points"
            tip = f"Also exclude {counted(paired, 'sticker pair')}." if paired else "Exclude the points from Adjust."
            commands.append((label,
                             self._guard(exclude) if not self.window.files.read_only else None, tip))
        return commands

    def escape(self):
        """Cancel an armed edit, or clear the current scene selection."""
        if self.pair_photo is not None:
            self.pair_photo = None
            self.show(self.face, unassigned=self.show_unassigned_pairs)
            self.window.status("Sticker pairing cancelled.", workspace="register")
            return
        self.window.project_state.update_selection(CATALOGUE_TYPES, ())
        self.tab.present_catalogue_selection()
        self.window.register_panes.set_card("")

    def _select_face(self, identity):
        self.window.project_state.update_selection((FaceInputKey, FaceKey, ReferenceConeKey), (FaceKey(identity),))
        self.tab.present_catalogue_selection()

    def _guard(self, command):
        return lambda: self.window.guard(command, workspace="register")
