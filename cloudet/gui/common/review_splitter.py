"""Synchronize the splitters that share a map axis."""

from PySide6.QtWidgets import QSplitter

from cloudet.gui.common.appearance import SEPARATOR_PX


class ReviewSplitter(QSplitter):
    """A splitter with the docks' grab (7 px, thin to the eye); ``partner``: another splitter kept at the same
    sizes (dragged, or set by setSizes)."""

    partner = None
    leads = False  # on a resize, the leading one of two partners sets the sizes, the other follows

    def __init__(self, orientation, linked: bool = False):
        super().__init__(orientation)
        self.setHandleWidth(SEPARATOR_PX)
        self.setChildrenCollapsible(False)
        self.setObjectName("reviewSplitter")
        if linked:
            self.splitterMoved.connect(lambda *_: self._sync())

    def setSizes(self, sizes) -> None:  # noqa: N802 (Qt's name)
        """Apply these sizes and synchronize the linked splitter."""
        super().setSizes(sizes)
        self._sync()

    def _sync(self) -> None:
        partner = self.partner
        if partner is not None and partner.sizes() != self.sizes():
            QSplitter.setSizes(partner, self.sizes())

    def resizeEvent(self, ev) -> None:  # noqa: N802 (Qt's name)
        super().resizeEvent(ev)
        partner = self.partner
        if partner is None:
            return
        if self.leads:
            self._sync()
        elif partner.sizes() != self.sizes() and sum(partner.sizes()) == sum(self.sizes()):
            QSplitter.setSizes(self, partner.sizes())
