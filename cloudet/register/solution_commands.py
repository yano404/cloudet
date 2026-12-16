"""Keep an adjustment as a named solution."""

from dataclasses import asdict
from pathlib import Path

from cloudet.data.files import project_writer
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.data.overlap_exclusions import exclusions_doc
from cloudet.data.registration_files import covariance_path, load_registration, perfect_photogrammetry_path, transforms_path
from cloudet.data import solution_catalogue
from cloudet.data.solution_catalogue import check_solution_name, next_solution_id, solution_names_path
from cloudet.data.solutions import SavedSolution, record_solution, save_solution, solutions_dir
from cloudet.register.adjustment_inputs import observation_kinds
from cloudet.register.registration_serialization import prepare_registration


def keep_solution(root: str | Path, res, versions: dict, *, name: str = "", note: str = "") -> tuple[SavedSolution, str]:
    """Save an adjustment (:class:`cloudet.register.results.RegistrationResult`) as a solution: kept
    (transforms_<id>.json, not the one in use), then its record — once the record is written it is saved — then its
    name. Returns (the solution, why the name was not given: "" when it was). ``versions``: the inputs' versions
    taken when the adjustment read them. The name is checked before anything is written."""
    with project_writer(root):
        if name:
            name = check_solution_name(root, name)
        prepared = prepare_registration(root, res)
        sid = next_solution_id(root)
        record_solution(sid, versions)  # its inputs readable, before anything is written
        action = record_operation("register.solution.keep", creates=(f"solution:{sid}",),
                                  values={"name": name, "note": note})
        targets = (transforms_path(root, sid), covariance_path(root, sid), perfect_photogrammetry_path(root, sid),
                   solutions_dir(root) / f"{sid}.json")
        if name:
            targets = (*targets, solution_names_path(root))
        name_failure = ""
        with publish_project_actions(root, (action,), targets) as provenance:
            named_registration = prepared.for_solution(sid, provenance)
            named_registration.publish()
            doc = load_registration(root, sid)
            sol = _kept_solution(res, doc, sid, note, transforms_path(root, sid).name)
            save_solution(root, sol, inputs=named_registration.record.inputs)
            if name:
                try:
                    solution_catalogue.initialize_solution_name(root, sid, name, inputs=(provenance,))
                except (OSError, ValueError) as error:
                    name_failure = str(error)
        return sol, name_failure


def _kept_solution(result, doc, identity, note, transforms):
    markers = getattr(result, "markers", None)
    left = sorted([row.scan, row.marker, row.kind] for row in markers or () if not row.use)
    return record_solution(identity, {}, note=note, adjustment_id=doc["adjustment_id"],
                           transforms=transforms, settings=asdict(result.params), kinds=observation_kinds(result.params),
                           excluded_edges=exclusions_doc(result.edge_exclusions), excluded_scans=list(result.excluded),
                           left_out_markers=left,
                           **({"observation_versions": doc["observation_versions"]} if "observation_versions" in doc
                              else {"inputs_unknown": True}))
