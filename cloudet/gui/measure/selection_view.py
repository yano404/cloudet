"""Coordinate the catalogue choice displayed in Measure's panes."""

from cloudet.data.objects import catalogue_face_title
from cloudet.gui.common.catalogue_selection import MEASURE_TYPES
from cloudet.gui.measure.browser import face_sources_text
from cloudet.gui.measure.catalogue_selection import CatalogueRow, CatalogueSelection
from cloudet.gui.measure.stages import MeasureStage
from cloudet.gui.project_selection import CircleKey, ConstructionKey, PlaneKey


class MeasureSelectionView:
    """Present the shared catalogue selection and the offered Mark plane."""

    def __init__(self, page):
        self.page = page
        self.window = page.window

    def face_name(self, identity):
        """Describe the face in its object's scope."""
        return catalogue_face_title(self.page.objects, identity)

    @property
    def choice(self):
        """Resolve the chosen catalogue item in the displayed revision."""
        state = self.window.project_state
        return CatalogueSelection.resolve(self.page.objects, state.selection.first(MEASURE_TYPES),
                                          state.view.input_revision)

    @property
    def selected_face(self):
        """The face selected for edits, Pick and the result panes."""
        choice = self.choice
        return choice.face_id if choice is not None else None

    @property
    def offered_mark_guide(self):
        """Resolve the selected Mark plane as a guide for the current face."""
        current = self.window.project_state.selection.current
        if isinstance(current, PlaneKey) and self.page.stage is MeasureStage.FACES:
            return next((guide for guide in self.page.face_search.guides.marks
                         if guide.key == (current.scan, current.identity)), None)
        return None

    def present_choice(self, previous_key):
        """Present the shared catalogue selection to the Measure panes."""
        version = self.window.project_state.view.input_revision
        previous = CatalogueSelection.resolve(self.page.objects, previous_key, version)
        choice = self.choice
        self.page.edits.refresh_actions()
        self._show_catalogue_choice(choice)
        face = choice.face if choice is not None else None
        title = "" if choice is None else choice.face_title
        construction = self.window.project_state.selection.first(ConstructionKey)
        changed_result = construction != previous_key and (
            construction is not None or isinstance(previous_key, ConstructionKey)
        )
        if self.page.stage is MeasureStage.BUILD and changed_result:
            self.page.timeline.show_result_selection(construction.identity if construction is not None else None)
        if face is not None and (previous is None or face.id != previous.face_id):
            acquisition = self.page.face_search.result(face.id)
            if self.page.stage is MeasureStage.FACES and acquisition is not None and acquisition.sticker_names:
                names = ", ".join(acquisition.sticker_names)
                self.window.status(f"{title}: Mark plane linked by paired stickers ({names}).", workspace="measure")
        self.page.next_pick.show_destination(title)
        self.page.next_pick.setVisible(face is not None and self.page.stage is MeasureStage.FACES)
        self.page.inspection.select_face(self.selected_face)
        self.page.faces.select(choice)
        self.page.faces.card.setVisible(self.page.stage is not MeasureStage.BUILD and face is not None)
        self.page.refresh_face_guides()

    def _show_catalogue_choice(self, choice):
        text = ""
        owner = choice.owner if choice is not None else None
        if choice is not None:
            if choice.kind is CatalogueRow.UNASSIGNED:
                text = "Unassigned"
            elif choice.kind is CatalogueRow.OBJECT:
                text = owner.name
            elif self.page.stage is MeasureStage.BUILD:
                text = f"{choice.face_title}\n{face_sources_text(choice.face)}"
                if choice.source is not None and (index := choice.source.index_in(choice.face.sources)) is not None:
                    text += "\n" + choice.face.sources[index].label()
        self.page.browser.show_card(text)
        self.page.assembly.select_object(owner.id if owner is not None else None)
        self.page.update_nominal()

    def choose_mark_guide(self, key):
        """Offer the selected Mark plane as a source for the current face."""
        if self.page.stage is not MeasureStage.FACES:
            return
        self.window.project_state.update_selection((PlaneKey, CircleKey), (key,) if key is not None else ())
        guide = self.offered_mark_guide
        if guide is not None:
            self.window.status(f"Mark plane {guide.title} on {guide.scan} selected.", workspace="measure")

    def present_mark_guide(self):
        """Offer the assignment while both its face and its plane are available."""
        self.page.add_mark_plane.setVisible(self.offered_mark_guide is not None and self.selected_face is not None)
        self.page.add_mark_plane.setEnabled(not self.window.files.read_only)
