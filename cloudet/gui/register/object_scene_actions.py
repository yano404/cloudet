"""Route selections in the object scene to saved catalogue edits."""

from functools import partial

from PySide6.QtCore import QSignalBlocker

from cloudet.gui.common.action_menu import action_menu
from cloudet.gui.common.mark_assignment import face_title
from cloudet.gui.common.scene_content import CameraFit
from cloudet.gui.common.text import counted
from cloudet.gui.common.tree_updates import reveal_tree_key
from cloudet.gui.register.face_placement import FacePlacement
from cloudet.gui.register.object_scene import (
    ObjectTargetKind, catalogue_scene,
)
from cloudet.gui.register.object_scene_edits import ObjectSceneEdits
from cloudet.gui.register.sticker_pair_edits import StickerPairEdits
from cloudet.gui.register.sticker_pair_scene import pair_scene, pair_view_bounds
from cloudet.register.constants import FOCUS_HALF_MM
from cloudet.register.object_edits import photo_owners


class ObjectSceneActions:
    """Keep the placed view and the Objects tree pointed at the same face."""

    def __init__(self, tab):
        self.tab = tab
        self.window = tab.window
        self.browser = None
        self.face = None
        self.photos = set()
        self.photo_frame = False
        self.show_unassigned_pairs = False
        self.pair_photo = None
        self.edits = ObjectSceneEdits(tab, lambda: self.photos.clear())
        self.pair_edits = StickerPairEdits(tab)
        self.face_moves = FacePlacement(tab, self.edits)

    def bind_keys(self):
        """Use Escape to cancel the armed face transfer."""
        self.window.keys.add_view_keys("register", self.window.view3d.plotter, {"Escape": self.cancel_move})

    def load(self, browser):
        """Use the scene and edit versions of one consistent Objects read."""
        if browser is not self.browser:
            self.pair_photo = None
        if self.browser is not None and self.browser.root != browser.root:
            self.photos.clear()
            self.face_moves.reset()
            self.photo_frame = False
            self.show_unassigned_pairs = False
        self.browser = browser
        points = browser.photo.points if browser.photo is not None else ()
        self.photos.intersection_update(point.name for point in points)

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
        view = self.window.placed_view
        same_scene = view.content is not None and view.content.on_pick == self.pick
        scene = catalogue_scene(self.browser, scans, face, self.photos, on_pick=self.pick,
                                on_context=self.context, on_region=self.select_photos, photo_frame=self.photo_frame,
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

    def show_pair(self, name):
        """Bring the chosen photo measurement and its sticker into view."""
        layout = self.browser.pairing if self.browser is not None else None
        if layout is None or name not in layout.photo:
            return False
        self.photo_frame = False
        self.pair_photo = None
        face = self.browser.objects.face_of_photo(name)
        self.photos = {name}
        self.show(face.id if face is not None else None, unassigned=face is None)
        self._focus_pair_view(pair_view_bounds(layout, (name,)))
        return True

    def pick(self, target, _modifiers=None):
        """Select the exact indicated plane's face or one photogrammetry point."""
        if target.kind is ObjectTargetKind.STICKER:
            if not self.face_moves.pending and self.pair_photo is not None:
                self.pair_edits.link(self.browser, self.pair_photo, target.identity)
            return
        face = self._target_face(target)
        if self.face_moves.pending:
            if face is not None:
                self.face_moves.complete(self.browser, face)
            return
        if target.kind is ObjectTargetKind.PHOTO:
            self._set_photos(self.photos ^ {target.identity}, clicked=target.identity)
        elif face is not None:
            self._select_face(face)

    def select_photos(self, targets):
        """Highlight the photogrammetry points inside the completed rectangle."""
        if not self.face_moves.pending:
            self._set_photos({target.identity for target in targets})

    def show_photo(self, name=None):
        """Show selected photo points, using their own frame when unregistered."""
        if self.browser is None:
            return
        self.photo_frame = not self.browser.placed_photo
        if name is None:
            self.show(self.face, unassigned=self.show_unassigned_pairs)
        elif not self.show_pair(name):
            self._set_photos({name}, select_face=False)

    def _set_photos(self, names, *, select_face=True, clicked=None):
        self.photos = names
        available = self._visible_pair_names()
        matchable = self.browser.pairing.matchable if available is not None else ()
        self.pair_photo = clicked if clicked in names and clicked in (available or ()) and clicked in matchable else None
        if self.pair_photo is not None:
            self.photos = {self.pair_photo}
        source = self._photo_source()
        if source is not None and select_face:
            self._select_face(source)
        else:
            self.show(self.face, unassigned=self.show_unassigned_pairs)
        if self.pair_photo is not None:
            message = "Click a hollow sticker to pair it, or right-click a face to move the photo point there."
        elif names:
            message = f"{counted(len(names), 'photogrammetry point')} selected · right-click a face to move them there"
        else:
            message = "Click or drag with the selection modifier to select photogrammetry points."
        self.window.status(message, workspace="register")

    def _photo_source(self):
        objects = self.browser.objects
        faces = (objects.face_of_photo(name) for name in self.photos)
        source = {face.id if face is not None else None for face in faces}
        return source.pop() if len(source) == 1 else None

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
        commands = []
        if self.photos:
            commands.extend(self._photo_commands(face))
        elif face is not None:
            commands.append(("Move this face to the object I click next", self._guard(lambda: self.face_moves.begin(self.browser, face))
                             if not self.window.files.read_only else None))
        if target.kind is ObjectTargetKind.PHOTO:
            commands.extend(self.pair_edits.commands(self.browser, target.identity))
        if target.kind is ObjectTargetKind.MARK:
            guide = next((guide for guide in self.browser.guides if guide.key == target.identity), None)
            if guide is not None:
                commands.extend(self.edits.mark_commands(self.browser, self.face, guide))
        action_menu(self.window.view3d.plotter, position, commands)

    def _photo_commands(self, face):
        names = tuple(sorted(self.photos))
        objects = self.browser.objects
        owners = photo_owners(objects, names)
        commands = []
        if face is not None and any(name not in objects.face(face).photo for name in names):
            title = face_title(objects, face)
            commands.append((f"Move {len(names)} photogrammetry points here ({title})",
                             self._catalogue_command("Photogrammetry move", "move photo", names, face)))
        if len(owners) == 1:
            owner = owners.pop()
            title = objects.object(owner).name if owner is not None else "Unassigned"
            edit = partial(self.edits.new_face, self.browser, names, title)
            commands.append((f"New face under {title} from these {len(names)} points…",
                             self._guard(edit) if not self.window.files.read_only else None))
        else:
            commands.append(("Select points from one object to create a face", None))
        if any(self.browser.photo.get(name).use for name in names):
            exclude = partial(self.edits.exclude_photo, self.browser, names)
            matches = self.browser.matches
            paired = sum(pair.photo in names for pair in matches.used_pairs()) if matches is not None else 0
            label = "Leave them out of the adjustment"
            if paired:
                label += f" · {paired} paired with stickers, so those pairs are left out too"
            commands.append((label,
                             self._guard(exclude) if not self.window.files.read_only else None))
        return commands

    def cancel_move(self):
        """Return to ordinary selection without writing."""
        if not self.face_moves.cancel() and self.pair_photo is not None:
            self.pair_photo = None
            self.show(self.face, unassigned=self.show_unassigned_pairs)
            self.window.status("Sticker pairing cancelled.", workspace="register")

    def _catalogue_command(self, label, operation, target, value):
        edit = partial(self.edits.save_catalogue, self.browser, label, operation, target, value)
        return self._guard(edit) if not self.window.files.read_only else None

    def _select_face(self, identity):
        with QSignalBlocker(self.tab.tree):
            item = reveal_tree_key(self.tab.tree, self.tab.items, ("face", identity))
        if item is not None:
            self.tab.selected(item)

    def _guard(self, command):
        return lambda: self.window.guard(command, workspace="register")
