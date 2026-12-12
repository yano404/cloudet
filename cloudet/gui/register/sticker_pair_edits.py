"""Save edits indicated in the sticker scene and register their inverse."""

from functools import partial

from cloudet.data.files import project_writer
from cloudet.gui.common.object_dialogs import ask_text
from cloudet.register.matching import edit_project_match
from cloudet.register.object_tree import require_browser_inputs


class StickerPairEdits:
    """Change the pair shown in Objects and refresh the saved evidence."""

    def __init__(self, tab):
        self.tab = tab
        self.window = tab.window

    def link(self, browser, photo, sticker):
        """Pair a clicked photo point with the clicked free sticker."""
        def outcome(edit):
            pair = next(pair for pair in edit.after.used_pairs() if pair.photo == photo)
            prior = browser.pairing.segments.get(photo)
            before = "" if prior is None else f" (was {prior.distance_mm:.2f} mm)"
            return f"{photo} paired with the sticker {pair.distance_mm:.2f} mm away{before} · Undo"

        self._edit(browser, "link", photo, sticker, "Paired in the 3D view", outcome)

    def commands(self, browser, photo):
        """Offer actions on the displayed pair without presenting a target list."""
        if browser.matches is None:
            return []
        pair = next((pair for pair in browser.matches.pairs if pair.photo == photo), None)
        if pair is None:
            return []
        options = [("include", "Use this sticker pair again")] if pair.excluded else [
            ("exclude", "Leave this sticker pair out of Adjust")]
        if pair.fixed and not pair.excluded:
            options.append(("unlink", "Unlink this hand-made pair"))
        editable = not self.window.files.read_only
        return [(title + "…", partial(self._ask, browser, pair, operation, title) if editable else None)
                for operation, title in options]

    def _ask(self, browser, pair, operation, title):
        def apply():
            why = ask_text(self.window, title, "Reason", write_button="Apply")
            if why and why.strip():
                self._edit(browser, operation, pair.photo, pair.marker, why,
                           lambda _edit: f"{title} · {pair.photo} · Undo")
        self.window.guard(apply, workspace="register")

    def _edit(self, browser, operation, photo, sticker, reason, outcome):
        self.window.files.require_editable()
        if browser.root != self.window.project_state.view.root:
            return
        if self.tab.reads.wanted is not None:
            self.window.status("Updating… try again in a moment.", workspace="register")
            return
        try:
            with project_writer(browser.root):
                require_browser_inputs(browser)
                result = edit_project_match(browser.root, operation, photo, marker=sticker, reason=reason)
        except (OSError, ValueError) as error:
            self.window.status(f"Pair could not be changed. {error}", workspace="register")
            return
        self.window.edit_history.remember("Sticker pair", browser.root, partial(self._undo, browser.root, result))
        self._refresh(outcome(result))

    def _undo(self, root, result):
        result.undo(root)
        self._refresh("Sticker pairing undone.")

    def _refresh(self, message):
        self.window.files.inputs_changed(precheck=False)
        self.window.register_panes.precheck.after_reload(announce=False)
        if self.window.workspace == "register":
            self.tab.refresh(completed=message)
        else:
            self.window.status(message, workspace=self.window.workspace)
