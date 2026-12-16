"""Apply object, face and photogrammetry assignment commands."""

from copy import deepcopy
from functools import partial

from cloudet.data.files import project_writer
from cloudet.data.settings import load_settings
from cloudet.surfaces import catalogue_edits
from cloudet.register.object_tree import require_browser_inputs
from cloudet.register.photo_matching import match_project
from cloudet.data.objects import Objects
from cloudet.gui.common.object_dialogs import ask_text


class ObjectActions:
    """Run the Objects Browser's explicit catalogue and matching commands."""

    def __init__(self, tab):
        self.tab = tab
        self.window = tab.window

    def edit(self, op: str, target, value=None) -> None:
        """Apply a catalogue edit and refresh the Browser with its saved result."""
        self.window.files.require_editable()

        view = self.window.project_state.view
        root, snapshot = view.root, view.catalogue.objects or Objects()
        message = f"{op}: {value}" if target is None and op == "new object" else f"{op}: {target}"
        if value is not None and (target is not None or op != "new object"):
            message += f" → {value}"
        message += " (objects.json)"
        command = partial(catalogue_edits.edit_objects, root, op, deepcopy(target), deepcopy(value), snapshot=snapshot)
        start_catalogue_edit(self.tab, root, op.capitalize(), command, snapshot.saved_version, completed=message)

    def create(self) -> None:
        """Apply the project's name rules to unassigned photogrammetry points."""
        self.window.files.require_editable()
        self.window.name_rules.create_from_names()

    def ask_rename(self, what: str, target: str, old: str) -> None:
        """Save a new display name for the selected object or face."""
        name = ask_text(self.window, f"Rename the {what}", f"New name of {old}:", old)
        if name is not None and name.strip() != old:
            self.edit(f"rename {what}", target, name)

    def new_object(self) -> None:
        """Ask for a name and create the object in the current catalogue."""
        self.window.files.require_editable()
        name = ask_text(self.window, "New object", "Name (e.g. chamber, floor, rail):")
        if name and name.strip():
            self.edit("new object", None, name.strip())

    def match(self) -> None:
        """Start matching from the project's current registration settings."""
        self.window.files.require_editable()

        title = "Matching photogrammetry points to stickers …"
        self.window.status_now(title, workspace="register")
        root = self.window.project_state.view.root
        self.window.edit_history.start_edit_work(title, self._match_steps(root), workspace="register", label="Match to stickers")

    def _match_steps(self, root):
        try:
            result = yield partial(_match_current_inputs, root)
        except (OSError, ValueError) as error:
            self.window.status(f"Points could not be matched: {error}", workspace="register")
            return
        self.tab.after_stickers_saved(f"{len(result.used_pairs())} points matched, RMS {result.rms_mm * 1e3:.0f} µm · "
                               f"{len(result.unmatched_photo)} without a counterpart · Undo", adopted={"matches": result})


def _match_current_inputs(root):
    with project_writer(root):
        settings = load_settings(root)
        return match_project(root, settings.registration, near_mm=settings.rules.photo_near_mm)


def start_catalogue_edit(tab, root, label, command, previous_version, *, browser=None, notices=(),
                         completed=None, after_change=None):
    """Save one catalogue change through the Register work sequence and its Undo capture."""
    window = tab.window

    def current_project():
        return not window.closed and window.project_state.view.root == root

    def steps():
        try:
            objects = yield partial(_save_catalogue_edit, root, browser, command)
        except (OSError, KeyError, ValueError) as error:
            if current_project():
                window.status(f"{label} could not be saved. {error}", workspace="register")
            return
        if not current_project():
            return
        changed = objects.saved_version != previous_version
        messages = [completed or f"{label} saved."] if changed or not notices else []
        message = " ".join([*messages, *dict.fromkeys(notices)])
        if changed:
            tab.publish_object_edit(objects, completed=message)
            if after_change is not None:
                after_change()
        else:
            window.status(message, workspace="register")

    title = f"{label} …"
    window.status_now(title, workspace="register")
    window.edit_history.start_edit_work(title, steps(), workspace="register")


def _save_catalogue_edit(root, browser, command):
    with project_writer(root):
        if browser is not None:
            require_browser_inputs(browser)
        return command()
