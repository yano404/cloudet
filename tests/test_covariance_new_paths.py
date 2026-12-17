"""Detect direct covariance expressions in newly added Register and Measure code."""

import ast
from collections import Counter
from hashlib import sha256
from textwrap import dedent

from tests.support.source_files import python_sources
from tests.test_covariance_paths import (
    ROOT,
    _called_name,
    _direct_congruence,
    _direct_einsum,
    _expanded_relative_variance,
)


def _assignments(function):
    values = {}
    counts = Counter()
    for node in ast.walk(function):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    values[target.id] = node.value
                    counts[target.id] += 1
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) and isinstance(node.target, ast.Name):
            values[node.target.id] = node.value
            counts[node.target.id] += 1
    return {name: value for name, value in values.items() if counts[name] == 1 and value is not None}


def _expand(node, values, aliases, chain=()):
    if len(chain) > 8:
        return node
    if isinstance(node, ast.Name) and node.id in values and node.id not in chain:
        return _expand(values[node.id], values, aliases, (*chain, node.id))
    if isinstance(node, ast.BinOp):
        return ast.BinOp(_expand(node.left, values, aliases, chain), node.op,
                         _expand(node.right, values, aliases, chain))
    if isinstance(node, ast.Call) and len(node.args) == 2 and _called_name(node, aliases) == "matmul":
        left, right = (_expand(argument, values, aliases, chain) for argument in node.args)
        return ast.BinOp(left, ast.MatMult(), right)
    return node


def _recognized_expressions(module, function):
    aliases = {alias.asname or alias.name: alias.name for node in ast.walk(module)
               if isinstance(node, ast.ImportFrom) for alias in node.names}
    values = _assignments(function)
    for node in ast.walk(function):
        if isinstance(node, ast.Call):
            if _called_name(node, aliases) == "scan_block":
                yield "individual pose covariance block", node
            if _direct_einsum(node, aliases):
                yield "covariance einsum", node
        if isinstance(node, (ast.BinOp, ast.Call)):
            expanded = _expand(node, values, aliases)
            if _direct_congruence(expanded):
                yield "covariance product", expanded
            if _expanded_relative_variance(expanded):
                yield "expanded relative variance", expanded


def _find_direct_expressions(root):
    found = Counter()
    for layer in ("register", "measure"):
        for path in python_sources(root / layer):
            module = ast.parse(path.read_text(encoding="utf-8"))
            for function in ast.walk(module):
                if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                for kind, expression in _recognized_expressions(module, function):
                    digest = sha256(ast.dump(expression).encode()).hexdigest()[:12]
                    found[str(path.relative_to(root)), function.name, kind, digest] += 1
    return found


def _uses_direct_eigenvalues(expression, values, aliases, visited):
    for node in ast.walk(expression):
        if isinstance(node, ast.Call) and _called_name(node, aliases) == "eigvalsh":
            return True
        if isinstance(node, ast.Name) and node.id in values and node.id not in visited:
            if _uses_direct_eigenvalues(values[node.id], values, aliases, visited | {node.id}):
                return True
    return False


def _direct_spectral_sigmas(root):
    for path in python_sources(root):
        module = ast.parse(path.read_text(encoding="utf-8"))
        aliases = {alias.asname or alias.name: alias.name for node in ast.walk(module)
                   if isinstance(node, ast.ImportFrom) for alias in node.names}
        for function in ast.walk(module):
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            values = _assignments(function)
            for node in ast.walk(function):
                if isinstance(node, ast.Call) and _called_name(node, aliases) == "sqrt" and node.args:
                    if _uses_direct_eigenvalues(node.args[0], values, aliases, set()):
                        yield str(path.relative_to(root)), function.name


def test_spectral_standard_deviations_use_the_shared_covariance_spectrum():
    """A new calculation should reuse the shared covariance spectral functions."""
    assert not list(_direct_spectral_sigmas(ROOT))


def test_spectral_scanner_follows_split_expressions_without_reporting_rank(tmp_path):
    (tmp_path / "new_comparison.py").write_text(dedent("""
        from math import sqrt as root
        from numpy.linalg import eigvalsh as spectrum

        def raw(covariance):
            values = spectrum(covariance)
            highest = max(values[-1], 0.)
            return root(highest)

        def rank(information):
            values = spectrum(information)
            return sum(values > 0.)

        def independent(covariance, variance):
            values = spectrum(covariance)
            return values[-1], root(variance)
    """), encoding="utf-8")
    assert list(_direct_spectral_sigmas(tmp_path)) == [("new_comparison.py", "raw")]


# Record only the reviewed operations outside this change. The expression
# digest and count ensure a new operation is detected even in these functions.
EXISTING_EXPRESSIONS = {
    ("measure/face_covariance.py", "_shared_gain", "covariance product", "978853c4ea6c"):
        (1, "least-squares coordinates that remain free after exact constraints"),
    ("measure/face_covariance.py", "_shared_gain", "covariance product", "a47a46e05566"):
        (1, "least-squares particular solution of the exact constraints"),
    ("measure/face_covariance.py", "_shared_gain", "covariance product", "bc6a807b6504"):
        (1, "project the particular solution into residual coordinates"),
    ("measure/measure_photo.py", "_fit_heights", "covariance product", "623834612afe"):
        (1, "height covariance used by the photo plane's two linear solves"),
    ("measure/measure_survey.py", "_scan_source", "covariance product", "34e36909e064"):
        (1, "change the chart of a fitted scan plane; listed separately for review"),
    ("measure/photogrammetry_seed.py", "candidate", "covariance product", "015f3a1183c0"):
        (1, "test whether transformed photo points fall within the candidate face"),
    ("register/adjustment_observations.py", "prediction_test", "covariance product", "58c2f1819401"):
        (1, "recover an observation covariance from its observed information directions"),
    ("register/adjustment_observations.py", "report", "covariance product", "bc9ae67b8f28"):
        (1, "chi-square statistic using the residual and observation information"),
    ("register/adjustment_projection.py", "_cone_shift_statistics", "covariance product", "d6963e058882"):
        (1, "direction uncertainty of the adjustment's fitted cone shift"),
    ("register/adjustment_projection.py", "report_adjustment", "covariance product", "49deae55a069"):
        (1, "rotate the adjustment covariance into its saved datum"),
    ("register/adjustment_solver.py", "_normal_equations", "covariance product", "e7c0a5dcd1e3"):
        (2, "accumulate the observation's squared weighted residual"),
    ("register/gap_uncertainty.py", "_sample_coefficients", "covariance product", "7b4bf88163c9"):
        (1, "joint covariance of individual scan planes for median sampling"),
    ("register/gap_uncertainty.py", "_sample_coefficients", "individual pose covariance block", "7823e936f03d"):
        (1, "assemble individual scan planes for the existing median sampling model"),
    ("register/observation_linearization.py", "group_test", "covariance product", "93c7d1c4314e"):
        (1, "whiten the adjustment diagnostic's residual covariance"),
    ("register/observation_linearization.py", "group_test", "covariance product", "b03ebc9b0319"):
        (1, "form the inverse square root used for whitening"),
    ("register/observation_linearization.py", "prediction_test", "covariance product", "bbb8c3e97a6d"):
        (1, "observation prediction covariance for the adjustment diagnostic"),
    ("register/observation_linearization.py", "quick_tests", "covariance product", "3e1ec81e89c4"):
        (1, "leverages in the adjustment's individual observation diagnostic"),
    ("register/photo_share.py", "perfect_photogrammetry_covariance", "covariance product", "70de30594c83"):
        (1, "cross covariance with the latent contribution used in photo diagnostics"),
    ("register/solution_align.py", "kabsch", "covariance product", "f7817b22120d"):
        (1, "assemble a proper rotation from the singular vectors"),
}


def test_new_comparisons_do_not_copy_covariance():
    """The scanner follows new files and functions in both comparison layers."""
    accepted = Counter({key: limit for key, (limit, _reason) in EXISTING_EXPRESSIONS.items()})
    new = _find_direct_expressions(ROOT) - accepted
    assert not new, sorted(new.items())


def test_scanner_follows_new_files_and_split_products(tmp_path):
    folder = tmp_path / "register"
    folder.mkdir()
    (folder / "future.py").write_text(dedent("""
        from numpy import matmul as multiply
        from cloudet.core.pose_uncertainty import scan_block as read_block

        def comparison(pose, gradient, scan):
            covariance = read_block(pose, scan, scan)
            first = multiply(gradient, covariance)
            return first @ gradient.T

        def model(gain, points, axes):
            return points @ axes, gain @ gain.T
    """), encoding="utf-8")
    expressions = _find_direct_expressions(tmp_path)
    assert {(path, function, kind) for path, function, kind, _digest in expressions} == {
        ("register/future.py", "comparison", "individual pose covariance block"),
        ("register/future.py", "comparison", "covariance product"),
    }
