"""Save edits indicated in the sticker scene and register their inverse."""

from functools import partial

from PySide6.QtWidgets import QMessageBox

from cloudet.data.files import project_writer
from cloudet.gui.common.edit_history import UndoRecord
from cloudet.gui.common.object_dialogs import ask_text
from cloudet.register.match_layout import LONG_PAIR_MM, PairSegment
from cloudet.register.matching import edit_project_match
from cloudet.register.object_tree import require_browser_inputs


class StickerPairEdits:
    """Change the pair shown in Objects and refresh the saved evidence."""

    def __init__(self, tab):
        self.tab = tab
        self.window = tab.window

    def link(self, browser, photo, sticker):
        """Pair a clicked photo point with the clicked free sticker."""
        layout = browser.pairing
        distance = PairSegment(photo, sticker, layout.photo[photo], layout.stickers[sticker]).distance_mm
        if distance > LONG_PAIR_MM and not self._confirm_distant_pair(distance):
            return

        def outcome(matches):
            pair = next(pair for pair in matches.used_pairs() if pair.photo == photo)
            prior = browser.pairing.segments.get(photo)
            before = "" if prior is None else f" (was {prior.distance_mm:.2f} mm)"
            return f"{photo} paired with the sticker {pair.distance_mm:.2f} mm away{before} · Undo"

        self._edit(browser, "link", photo, sticker, "Paired in the 3D view", outcome)

    def _confirm_distant_pair(self, distance):
        box = QMessageBox(QMessageBox.Question, "Pair with this sticker",
                          f"This sticker is {distance:.1f} mm away. Pair anyway?",
                          QMessageBox.Yes | QMessageBox.Cancel, self.window)
        box.button(QMessageBox.Yes).setText("Pair anyway")
        box.setDefaultButton(QMessageBox.Cancel)
        return self.window.dialogs.run(box) == QMessageBox.Yes

    def commands(self, browser, photo):
        """Offer actions on the displayed pair without presenting a target list."""
        if browser.matches is None:
            return []
        pair = next((pair for pair in browser.matches.pairs if pair.photo == photo), None)
        if pair is None:
            return []
        options = [("include", "Use this pair", "Include this sticker pair in Adjust again.")] if pair.excluded else [
            ("exclude", "Don't use this pair", "Exclude this sticker pair from Adjust.")]
        if pair.fixed and not pair.excluded:
            options.append(("unlink", "Unlink this pair", "Remove the manually made pairing."))
        editable = not self.window.files.read_only
        return [(title + "…", partial(self._ask, browser, pair, operation, title) if editable else None, tip)
                for operation, title, tip in options]

    def _ask(self, browser, pair, operation, title):
        def apply():
            why = ask_text(self.window, title, "Why?", write_button="Apply", empty_hint="Enter a reason")
            if why and why.strip():
                self._edit(browser, operation, pair.photo, pair.marker, why,
                           partial(_pair_outcome, operation, pair.photo))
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
                matches, restore = edit_project_match(browser.root, operation, photo, marker=sticker, reason=reason)
        except (OSError, ValueError) as error:
            self.window.status(f"Pair could not be changed. {error}", workspace="register")
            return
        self.window.edit_history.record(UndoRecord(
            "Sticker pair", browser.root, restore,
            lambda saved, _workspace: self.tab.after_stickers_saved("Sticker pairing undone.",
                                                                    adopted={"matches": saved}),
            operation_id=restore.operation_id,
        ))
        self.tab.after_stickers_saved(outcome(matches), adopted={"matches": matches})



def _pair_outcome(operation, photo, matches):
    if operation == "exclude":
        excluded = sum(pair.excluded for pair in matches.pairs)
        return f"{photo}'s pair left out of Adjust ({excluded} left out) · Undo"
    result = "used again in Adjust" if operation == "include" else "unlinked"
    return f"{photo}'s pair {result} · Undo"
