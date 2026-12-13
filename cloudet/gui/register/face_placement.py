"""Move a face to the object indicated by a second scene selection."""


class FacePlacement:
    """Keep the chosen face and its catalogue until it is moved or cancelled."""

    def __init__(self, tab, edits):
        self.tab = tab
        self.window = tab.window
        self.edits = edits
        self._choice = None

    @property
    def pending(self):
        """Whether the next face click is a destination choice."""
        return self._choice is not None

    def begin(self, browser, face):
        """Remember the catalogue from which the face was chosen."""
        self._choice = browser, face
        self.window.status("Click a face of the destination object, or press Esc to cancel.", workspace="register")

    def destinations(self, browser, face):
        """Describe possible destinations and those already holding the same face name."""
        objects = browser.objects
        owner = objects.owner(face)
        name = objects.face(face).name
        scopes = {other.id if other is not None else None: other
                  for other, _ in objects.faces() if other is not owner}
        blocked = tuple(other.name if other is not None else "Unassigned" for other in scopes.values()
                        if objects.face_name_taken(name, other))
        return len(blocked) < len(scopes), blocked

    def reset(self):
        """Forget the pending move before changing project."""
        self._choice = None

    def cancel(self):
        """Tell the user that the pending move has ended."""
        if not self.pending:
            return False
        self.reset()
        self.window.status("Face move cancelled.", workspace="register")
        return True

    def complete(self, current_browser, destination):
        """Move the face if the catalogue and destination still permit it."""
        browser, face = self._choice
        if self.tab.reads.wanted is not None:
            self.edits.show_updating()
            return
        if browser is not current_browser:
            self.cancel()
            self.window.status("The object scene changed. Choose the face to move again.", workspace="register")
            return
        objects = browser.objects
        owner = objects.owner(destination)
        if objects.owner(face) == owner:
            self.window.status("Choose a face of another object.", workspace="register")
            return
        name = objects.face(face).name
        if objects.face_name_taken(name, owner):
            label = owner.name if owner is not None else "Unassigned"
            self.window.status(f"{label} already has a face named {name}. Choose another object.", workspace="register")
            return
        self.reset()
        self.edits.save_catalogue(browser, "Face move", "move face", face, owner.id if owner is not None else None)
