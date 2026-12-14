"""Keep an adjustment and switch the active solution."""

from dataclasses import asdict, replace
from pathlib import Path

from cloudet.data.files import project_writer
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.data.pose_files import active_adjustment_id
from cloudet.data.overlap_exclusions import exclusions_doc
from cloudet.data.registration_files import (ACTIVE_SOLUTION, covariance_path, load_registration,
                                              perfect_photogrammetry_path, registration_identity,
                                              require_converged_solution, transforms_path)
from cloudet.data import solution_catalogue
from cloudet.data.solution_catalogue import check_solution_name, next_solution_id, solution_doc
from cloudet.data.solutions import SavedSolution, record_solution, save_solution, solutions_dir


def keep_solution(root: str | Path, res, versions: dict, *, name: str = "", note: str = "",
                  adjustment_action=None) -> tuple[SavedSolution, str]:
    """Save an adjustment (:class:`cloudet.register.results.RegistrationResult`) as a solution: kept
    (transforms_<id>.json, not the one in use), then its record — once the record is written it is saved — then its
    name. Returns (the solution, why the name was not given: "" when it was). ``versions``: the inputs' versions
    taken when the adjustment read them. The name is checked before anything is written."""
    with project_writer(root):
        from cloudet.register.results import save_registration

        if name:
            name = check_solution_name(root, name)
        sid = next_solution_id(root)
        record_solution(sid, versions)  # its inputs readable, before anything is written
        action = record_operation("register.solution.keep", creates=(f"solution:{sid}",),
                                  values={"name": name, "note": note, "versions": versions})
        targets = (transforms_path(root, sid), covariance_path(root, sid), perfect_photogrammetry_path(root, sid),
                   solutions_dir(root) / f"{sid}.json")
        actions = (action,) if adjustment_action is None else (adjustment_action, action)
        with publish_project_actions(root, actions, targets) as provenance:
            published = replace(res, inputs=(*res.inputs, provenance))
            save_registration(root, published, name=sid)
            doc = load_registration(root, sid)
            sol = _kept_solution(published, doc, sid, versions, note, transforms_path(root, sid).name)
            save_solution(root, sol, inputs=published.inputs)
        if name:
            try:
                solution_catalogue.initialize_solution_name(root, sid, name, inputs=(provenance,))
            except (OSError, ValueError) as e:
                return sol, str(e)
        return sol, ""



def _kept_solution(result, doc, identity, versions, note, transforms):
    from cloudet.register.adjustment_inputs import observation_kinds

    markers = getattr(result, "markers", None)
    left = sorted([row.scan, row.marker, row.kind] for row in markers or () if not row.use)
    return record_solution(identity, versions, note=note, adjustment_id=doc["adjustment_id"],
                           transforms=transforms, settings=asdict(result.params), kinds=observation_kinds(result.params),
                           excluded_edges=exclusions_doc(result.edge_exclusions), excluded_scans=list(result.excluded),
                           left_out_markers=left,
                           **({"observation_versions": doc["observation_versions"]} if "observation_versions" in doc else {}))

def use_in_measure(root: str | Path, sid: str) -> dict:
    """Make a solution the one Measure uses (transforms.json): the one before kept in previous/. Refused when its
    adjustment is not whole."""
    with project_writer(root):
        from cloudet.register.results import use_kept

        if sid == ACTIVE_SOLUTION:
            raise ValueError("the solution in use is in use already")
        doc = solution_doc(root, sid)
        require_converged_solution(doc)
        adjustment = registration_identity(root, doc, sid)
        action = record_operation("register.solution.use", targets=(f"solution:{sid}", f"adjustment:{adjustment}"),
                                  values={"previous_adjustment": active_adjustment_id(root, load_registration(root))})
        return use_kept(root, sid, retain_in_use=True, operation=action)
