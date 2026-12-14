"""Keep the object and face assignments confirmed from the name-rule preview."""

from dataclasses import asdict

from cloudet.data.object_faces import Face
from cloudet.data.operations.catalogue_photos import APPLY_NAME_RULES
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.records import edit_timestamp


def record_rule_assignments(objects, rows, known, rules, *, at=None):
    """Apply the accepted suggestions and record their exact assignments."""
    owner_ids = {owner.name: owner.id for owner in objects.objects}
    face_ids = {(owner.id, face.name): face.id for owner, face in objects.faces() if owner is not None}
    filled = {name for _, face in objects.faces() for name in face.photo}
    owners, faces, assignments = [], [], {}
    for row in rows:
        match = row.suggestion
        if match is None or row.name not in known or row.name in filled or row.name in assignments:
            continue
        if match.object_name not in owner_ids:
            owner_id = objects.allocate_object_id()
            owner_ids[match.object_name] = owner_id
            owners.append({"id": owner_id, "name": match.object_name, "symbol": match.symbol})
        owner_id = owner_ids[match.object_name]
        key = owner_id, match.face_name
        if key not in face_ids:
            face_id = objects.allocate_face_id()
            face_ids[key] = face_id
            faces.append({"id": face_id, "owner": owner_id, "name": match.face_name, "direction": match.direction,
                          "made": {"by": "photo-names", "at": at or edit_timestamp()}})
        assignments[row.name] = face_ids[key]
    if not assignments:
        return None
    values = {"object_creations": owners, "face_creations": faces, "assignments": assignments,
              "settings": {"name_rules": asdict(rules)}}
    apply_rule_assignments(objects, values)
    return _rule_assignments_operation(values)


def _rule_assignments_operation(values):
    owners, faces, assignments = values["object_creations"], values["face_creations"], values["assignments"]
    face_creations = {face["id"] for face in faces}
    owner_creations = {owner["id"] for owner in owners}
    targets = (*(f"photo:{name}" for name in assignments),
               *(f"face:{identity}" for identity in dict.fromkeys(assignments.values()) if identity not in face_creations),
               *(f"object:{identity}" for identity in dict.fromkeys(face["owner"] for face in faces)
                 if identity not in owner_creations))
    created = (*(f"object:{owner['id']}" for owner in owners), *(f"face:{face['id']}" for face in faces))
    return record_operation(APPLY_NAME_RULES, targets=targets, values=values, creates=created)


def apply_rule_assignments(objects, values):
    """Place only previously unassigned points, using the IDs fixed at confirmation."""
    assignments = values["assignments"]
    for name in assignments:
        if objects.face_of_photo(name) is not None:
            raise ValueError(f"{name} was assigned before these rules were applied.")
    for owner in values["object_creations"]:
        objects.add_object(owner["name"], oid=owner["id"], symbol=owner["symbol"], record_edit=False)
    for saved in values["face_creations"]:
        identity = saved["id"]
        if objects.allocate_face_id(identity) != identity:
            raise ValueError(f"Face {identity} already exists.")
        face = Face(identity, saved["name"], saved["direction"], made=saved["made"])
        objects.add_face(face, saved["owner"])
    for name, face_id in assignments.items():
        objects.place_photo(name, face_id, allow_unassigned=True)
        objects.photo_assignment_methods[name] = "rule"
