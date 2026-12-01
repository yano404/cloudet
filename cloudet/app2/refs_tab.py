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

    # the reused panel's project / tab plumbing belongs to the current window: not used here
    def sync_project(self) -> None:
        self._state = None

    def on_tab(self) -> None:
        self.shown()
