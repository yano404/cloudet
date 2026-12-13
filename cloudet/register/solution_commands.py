"""Keep an adjustment and switch the active solution."""

from dataclasses import asdict
from pathlib import Path

from cloudet.data.files import project_writer
from cloudet.data.overlap_exclusions import exclusions_doc
from cloudet.data.registration_files import ACTIVE_SOLUTION, load_registration, require_converged_solution, transforms_path
from cloudet.data import solution_catalogue
from cloudet.data.solution_catalogue import check_solution_name, keep_in_use, next_solution_id, solution_doc
from cloudet.data.solutions import SavedSolution, record_solution, save_solution


def keep_solution(root: str | Path, res, versions: dict, *, name: str = "", note: str = "") -> tuple[SavedSolution, str]:
    """Save an adjustment (:class:`cloudet.register.results.RegistrationResult`) as a solution: kept
    (transforms_<id>.json, not the one in use), then its record — once the record is written it is saved — then its
    name. Returns (the solution, why the name was not given: "" when it was). ``versions``: the inputs' versions
    taken when the adjustment read them. The name is checked before anything is written."""
    with project_writer(root):
        from cloudet.register.adjustment_inputs import observation_kinds
        from cloudet.register.results import save_registration

        if name:
            name = check_solution_name(root, name)
        sid = next_solution_id(root)
        record_solution(sid, versions)  # its inputs readable, before anything is written
        save_registration(root, res, name=sid)
        doc = load_registration(root, sid)
        markers = getattr(res, "markers", None)
        left = sorted([o.scan, o.marker, o.kind] for o in (markers.observations if markers is not None else ())
                      if not o.use)
        sol = record_solution(sid, versions, note=note, adjustment_id=doc["adjustment_id"],
                              transforms=transforms_path(root, sid).name, settings=asdict(res.params),
                              kinds=observation_kinds(res.params), excluded_edges=exclusions_doc(res.edge_exclusions),
                              excluded_scans=list(res.excluded), left_out_markers=left,
                              **({"observation_versions": doc["observation_versions"]} if "observation_versions" in doc else {}))
        save_solution(root, sol, inputs=getattr(res, "inputs", ()))  # saved from here on
        if name:
            try:
                solution_catalogue.rename_solution(root, sid, name)
            except (OSError, ValueError) as e:
                return sol, str(e)
        return sol, ""


def use_in_measure(root: str | Path, sid: str) -> dict:
    """Make a solution the one Measure uses (transforms.json): the one before kept in previous/. Refused when its
    adjustment is not whole."""
    with project_writer(root):
        from cloudet.register.results import use_kept

        if sid == ACTIVE_SOLUTION:
            raise ValueError("the solution in use is in use already")
        require_converged_solution(solution_doc(root, sid))
        keep_in_use(root)  # the one in use without a record is kept as a solution before it leaves Measure
        return use_kept(root, sid)
