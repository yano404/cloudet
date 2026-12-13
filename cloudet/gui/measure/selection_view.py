"""Coordinate the catalogue choice displayed in Measure's panes."""

from cloudet.gui.common.mark_assignment import face_title
from cloudet.gui.measure.browser import face_sources_text
from cloudet.gui.measure.catalogue_selection import CatalogueRow, CatalogueSelection
from cloudet.gui.measure.stages import MeasureStage


class MeasureSelectionView:
    """Own the selected catalogue row and the offered Mark plane."""

    def __init__(self, page):
        self.page = page
        self.window = page.window
        self.choice = None
        self.mark_guide = None

    def face_name(self, identity):
        """Describe the face in its object's scope."""
        return face_title(self.page.objects, identity)

    def source_order(self, scan, label):
        """Put scan sources in catalogue order and photogrammetry last."""
        catalogue = self.window.project_state.view.scans.scans
        rank = next((index for index, entry in enumerate(catalogue) if entry.id == scan), len(catalogue))
        return scan is None, rank, scan or "", label

    @property
    def selected_face(self):
        """The face selected for edits, Pick and the result panes."""
        return self.choice.face_id if self.choice is not None else None

    def select(self, key):
        """Adopt one catalogue choice and present it to all Measure panes."""
        previous = self.selected_face
        version = self.window.project_state.view.input_revision
        choice = CatalogueSelection.resolve(self.page.objects, key, version)
        self.choice = choice
        self.mark_guide = None
        self.page.add_mark_plane.hide()
        self.page.edits.select(choice)
        self._show_catalogue_choice(choice)
        face = choice.face if choice is not None else None
        title = "" if choice is None else choice.face_title
        if face is not None and face.id != previous:
            self.page.assembly.choose_face(face.id)
            acquisition = self.page.face_search.result(face.id)
            if acquisition is not None and acquisition.sticker_names:
                names = ", ".join(acquisition.sticker_names)
                self.window.status(f"{title}: Mark plane linked by paired stickers ({names}).", workspace="measure")
        self.page.next_pick.show_destination(title)
        self.page.inspection.select_face(self.selected_face)
        self.page.faces.select(choice)
        self.page.faces.card.setVisible(self.page.stage is MeasureStage.INSPECT and face is not None)
        self.page.refresh_face_guides()

    def _show_catalogue_choice(self, choice):
        text = ""
        owner = choice.owner if choice is not None else None
        if choice is not None:
            if choice.kind is CatalogueRow.UNASSIGNED:
                text = "Unassigned"
            elif choice.kind is CatalogueRow.OBJECT:
                text = owner.name
            else:
                text = f"{choice.face_title}\n{face_sources_text(choice.face)}"
                if choice.source is not None and (index := choice.source.index_in(choice.face.sources)) is not None:
                    text += "\n" + choice.face.sources[index].label()
        self.page.browser.show_card(text.partition("\n")[0])
        self.page.selection.setText(text)
        self.page.selection.setVisible(bool(text) and self.selected_face is None)
        self.page.assembly.select_object(owner.id if owner is not None else None)
        self.page.update_nominal()

    def choose_mark_guide(self, key):
        """Offer the selected Mark plane as a source for the current face."""
        if self.page.stage is not MeasureStage.FACES:
            return
        self.mark_guide = next((guide for guide in self.page.face_search.guides.marks if guide.key == key), None)
        self.page.add_mark_plane.setVisible(self.mark_guide is not None and self.selected_face is not None)
        self.page.add_mark_plane.setEnabled(not self.window.files.read_only)
        if self.mark_guide is not None:
            self.window.status(f"Mark plane {self.mark_guide.title} on {self.mark_guide.scan} selected.", workspace="measure")
