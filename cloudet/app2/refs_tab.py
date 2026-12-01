"""The original Reference points tab (:class:`cloudet.ui.register_browser.RegisterBrowserPanel`), moved
into the new window as it is: the same tree, Import…, Paste rows, Edit table… (its dialog, checks and save). Only
the tab is built here (not the old Objects page), and the card goes to the window's card below the tabs."""

from __future__ import annotations

from cloudet.ui.register_browser import RegisterBrowserPanel

__all__ = ["RefsTab"]


class RefsTab(RegisterBrowserPanel):
    def __init__(self, win):
        super().__init__(win)
        self.page = self._build_refs()
        self.ref_card.hide()  # the window's card shows it
        self.ref_card_text = ""
        self.ref_card.setText = self._card  # what the reused code writes on its card goes to the window's

    def _card(self, text: str) -> None:
        self.ref_card_text = text
        if self.win.tabs.currentWidget() is self.page:
            self.win.set_card(text.replace("\n", "<br>"))

    def shown(self) -> None:
        self.reload_references()
        self._card(self.ref_card_text)

    def _run(self, dlg) -> int:
        return self.win.run_dialog(dlg)

    def _save(self, refs) -> bool:
        """As the reused tab saves, but only over the markers.json the edited state was read from: the current
        window may have saved cones meanwhile (this window has no Mark to ask, as the reused tab asks its own),
        and they must not be dropped. Refused: read again, said; the edit is made again."""
        from cloudet.objects.reference_points import save_reference_points
        from cloudet.ui.errors import UserError

        based_on = self._state.based_on if self._state is not None else None
        try:
            mpath, rpath = save_reference_points(self.win.project_root, refs, based_on=based_on)
        except (OSError, ValueError) as e:  # ChangedMeanwhile among them: read again, said
            self.reload_references()
            raise UserError(f"reference points not saved: {e}") from e
        self.win.status(f"reference points saved: {mpath.name} (the observations) and "
                        f"{rpath.parent.name}/{rpath.name}")
        self.reload_references()
        return True

    # the reused panel's project / tab plumbing belongs to the current window: not used here
    def sync_project(self) -> None:
        self._state = None

    def on_tab(self) -> None:
        self.shown()
