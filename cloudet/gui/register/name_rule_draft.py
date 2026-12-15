"""Hold the editable name rules separately from the saved catalogue."""

from dataclasses import dataclass, field
from itertools import count
import re

from cloudet.data.name_rules import FaceRule, NameRules, ObjectRule
from cloudet.gui.common.catalogue_rows import RuleRow
from cloudet.gui.project_selection import FaceKey, ObjectKey


@dataclass
class DraftRule:
    """An editable rule, or a saved object's name offered as a starting point."""

    identity: int
    name: str
    token: str
    numbers: str
    origin: str | None
    faces: list["DraftRule"] = field(default_factory=list)

    @property
    def placeholder(self):
        """Whether this item was supplied by the catalogue without a rule."""
        return self.origin is not None

    @property
    def untouched(self):
        """Whether this item still reports only a saved name."""
        return self.origin == self.name and not self.token.strip() and not self.faces


class NameRuleDraft:
    """Read and edit rules in input order while the view can sort independently."""

    def __init__(self):
        self._identifiers = count()
        self.objects = []

    def _item(self, name="", token="", numbers="", *, placeholder=False):
        return DraftRule(next(self._identifiers), name, token, numbers, name if placeholder else None)

    def load_rules(self, rules):
        """Replace the draft with the supplied rules in their saved order."""
        self.objects = [self._item(obj.name, ", ".join(obj.symbols)) for obj in rules.objects]
        for row, rule in zip(self.objects, rules.objects):
            row.faces = [self._item(face.name, face.letter, face.numbers) for face in rule.faces]

    def match_catalogue(self, objects):
        """Offer saved names alongside the user's draft without changing rules."""
        catalogue = {obj.name: {face.name for face in obj.faces} for obj in objects.objects}
        for obj in self.objects:
            current_faces = catalogue.get(obj.name, set())
            obj.faces[:] = [face for face in obj.faces if not face.untouched or face.name in current_faces]
        self.objects[:] = [obj for obj in self.objects if not obj.untouched or obj.name in catalogue]
        by_name = {obj.name: obj for obj in self.objects}
        for name, faces in catalogue.items():
            row = by_name.get(name)
            if row is None:
                row = self._item(name, placeholder=True)
                self.objects.append(row)
            listed = {face.name for face in row.faces}
            row.faces.extend(self._item(face, placeholder=True) for face in sorted(faces - listed))

    def locate(self, key):
        """Find a draft item and its owning object by its stable editor key."""
        for obj in self.objects:
            if obj.identity == key:
                return obj, obj
            for face in obj.faces:
                if face.identity == key:
                    return obj, face
        return None, None

    def create_object(self):
        """Add a blank object after the previously entered rules."""
        row = self._item()
        self.objects.append(row)
        return row.identity

    def create_face(self, key):
        """Add a blank face to the selected draft object."""
        owner, _ = self.locate(key)
        if owner is None:
            return None
        row = self._item(numbers="rest")
        owner.faces.append(row)
        return row.identity

    def remove_rule(self, key):
        """Remove one object or face from the draft only."""
        owner, row = self.locate(key)
        if row is not None:
            (self.objects if owner is row else owner.faces).remove(row)

    def edit_rule(self, key, column, value):
        """Set a text column without changing the order of evaluation."""
        _, row = self.locate(key)
        if row is None or not 0 <= column < 3:
            return False
        field_name = ("name", "token", "numbers")[column]
        if getattr(row, field_name) == value:
            return False
        setattr(row, field_name, value)
        return True

    @property
    def has_authored_rules(self):
        """Whether the draft includes rules that need a name pattern."""
        return any(not item.placeholder or item.token.strip() for item in self.objects)

    def read_rules(self, pattern):
        """Validate the editor's values and assemble the rules to apply."""
        rules = []
        for obj in self.objects:
            symbols = tuple(dict.fromkeys(token for token in re.split(r"[,\s]+", obj.token.strip()) if token))
            if obj.placeholder and not symbols and not any(face.token.strip() for face in obj.faces):
                continue
            faces = tuple(FaceRule(face.name.strip(), face.token.strip(), face.numbers.strip() or "rest")
                          for face in obj.faces if not face.placeholder or face.token.strip())
            rules.append(ObjectRule(obj.name.strip(), symbols, faces))
        return NameRules(tuple(rules), pattern)

    def visible_rows(self, objects, totals, colours):
        """Attach each draft row to its saved counterpart when there is one."""
        names = {obj.name: obj for obj in objects.objects}
        represented = set()

        def identity(item, saved):
            if saved is not None and saved not in represented:
                represented.add(saved)
                return saved
            return ("rule", item.identity)

        rows = []
        for obj in self.objects:
            saved_object = names.get(obj.name)
            face_ids = {} if saved_object is None else {face.name: face.id for face in saved_object.faces}
            saved_key = ObjectKey(saved_object.id) if saved_object else None
            row_id = identity(obj, saved_key)
            faces = []
            for face in obj.faces:
                saved_face = FaceKey(face_ids[face.name]) if row_id == saved_key and face.name in face_ids else None
                total = totals[obj.name.strip(), face.name.strip()]
                faces.append(RuleRow(identity(face, saved_face), face.identity, (face.name, face.token, face.numbers, total),
                                     (None, colours["{face}"], colours["{num}"], None)))
            values = (obj.name, obj.token, obj.numbers, sum(face.values[3] for face in faces))
            rows.append(RuleRow(row_id, obj.identity, values, (None, colours["{sym}"], None, None), tuple(faces)))
        return tuple(rows)
