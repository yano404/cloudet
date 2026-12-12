"""Read and save the explicit object-face choices for the planes from Mark."""

from dataclasses import dataclass

from cloudet.data.files import project_reader, project_writer
from cloudet.data.objects import Objects
from cloudet.data.object_storage import load_objects
from cloudet.register.assign import assign_mark_planes
from cloudet.register.object_edits import save_mark_assignments
from cloudet.register.object_inputs_view import mark_planes


@dataclass(frozen=True)
class MarkChoices:
    """The planes, available faces and saved choices shown to the operator."""

    marks: tuple
    objects: Objects
    previous: dict


def read_mark_choices(root, rules):
    """Capture the set of choices against a consistent set of source records."""
    with project_reader(root):
        objects = load_objects(root) or Objects()
        marks = tuple(mark_planes(root, values=rules))
        return MarkChoices(marks, objects, assign_mark_planes(objects, marks).given)


def apply_mark_choices(root, rules, selection, assignments):
    """Apply the user's choices if the planes are still the ones they saw."""
    with project_writer(root):
        if tuple(mark_planes(root, values=rules)) != selection.marks:
            raise ValueError("Mark planes changed while the table was open. Open Mark planes… again.")
        return save_mark_assignments(root, selection.marks, selection.previous, assignments)
