"""Guard the shared numerical boundaries for survey and registration covariance."""

import ast
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1] / "cloudet"


def _called_name(call, aliases):
    function = call.func
    if isinstance(function, ast.Name):
        return aliases.get(function.id, function.id)
    if isinstance(function, ast.Attribute):
        return function.attr
    return None


def _matmul(node):
    return isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult)


def _transpose(node):
    return (isinstance(node, ast.Attribute) and node.attr == "T"
            or isinstance(node, ast.Call) and _called_name(node, {}) == "transpose")


def _direct_congruence(node):
    if not _matmul(node):
        return False
    if _matmul(node.left):
        return _transpose(node.right) or ast.dump(node.left.left) == ast.dump(node.right)
    return _matmul(node.right) and (_transpose(node.right.right) or ast.dump(node.left) == ast.dump(node.right.right))


def _direct_einsum(node, aliases):
    if _called_name(node, aliases) != "einsum" or not node.args or not isinstance(node.args[0], ast.Constant):
        return False
    notation = node.args[0].value
    if not isinstance(notation, str):
        return False
    inputs, _, output = notation.replace(" ", "").partition("->")
    groups = inputs.split(",")
    if len(groups) != 3 or not all(len(group) == 2 for group in groups):
        return False
    left, middle, right = groups
    return (left[1] == middle[0] and middle[1] == right[1]
            and output in (left[0] + right[0], left[0]) and (len(output) == 2 or left[0] == right[0]))


def _expanded_relative_variance(node):
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Sub):
        return False
    entries = []
    for field in ast.walk(node):
        if isinstance(field, ast.Subscript) and isinstance(field.slice, ast.Tuple) and len(field.slice.elts) == 2:
            first, second = (ast.dump(index) for index in field.slice.elts)
            entries.append((ast.dump(field.value), first, second))
    for matrix, first, second in entries:
        if first != second and (matrix, first, first) in entries and (matrix, second, second) in entries:
            return True
    return False


def _covariance_operations(module, function):
    aliases = {alias.asname or alias.name: alias.name for node in ast.walk(module)
               if isinstance(node, ast.ImportFrom) for alias in node.names}
    calls, bypasses = set(), set()
    for node in ast.walk(function):
        if isinstance(node, ast.Call):
            name = _called_name(node, aliases)
            calls.add(name)
            if name == "scan_block":
                bypasses.add("individual pose covariance blocks")
            if _direct_einsum(node, aliases):
                bypasses.add("direct covariance einsum")
        if _direct_congruence(node):
            bypasses.add("direct covariance matrix product")
        if _expanded_relative_variance(node):
            bypasses.add("expanded relative variance")
    return calls, bypasses


def test_comparisons_use_core_covariance():
    """Covariance in the reviewed comparison paths goes through the shared core."""
    paths = {
        "core/pose_uncertainty.py": {"point_covariance": "propagate_covariance",
                                     "largest_point_sigma": "point_covariance",
                                     "scan_pose_covariance": "propagate_covariance",
                                     "relative_pose_covariance": "scan_pose_covariance",
                                     "gap_pose_variance": "relative_pose_covariance"},
        "register/face_comparison.py": {"gap_summary": "scan_pose_covariance"},
        "register/gap_tilt.py": {"gap_tilt_sigmas": "scan_pose_covariance"},
        "register/overlap_analysis.py": {"_tilt": "relative_pose_covariance"},
        "measure/face_covariance.py": {"shared_face_errors": "conditional_covariance",
                                        "_source_covariance": "project_shared_errors",
                                        "covariance_parts_of_source": "project_shared_errors",
                                        "project_shared_errors": ("project_selected_covariance", "propagate_variances"),
                                        "project_selected_covariance": "propagate_covariance",
                                        "combine_face": "project_shared_errors"},
        "measure/source_comparison.py": {"_photo_points": "project_shared_errors",
                                          "_compare_sources": "_residual_covariance",
                                          "_residual_covariance": "project_shared_errors",
                                          "_investigation": "project_shared_errors"},
        "measure/assembly_covariance.py": {"assembly_covariance_parts": "shared_error_basis"},
        "measure/survey_assembly.py": {"_propagate": ("compose_derivatives", "_propagate_shared", "propagate_covariance"),
                                        "_propagate_shared": ("compose_derivatives", "project_selected_covariance")},
    }
    for relative, functions in paths.items():
        module = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
        definitions = {node.name: node for node in module.body if isinstance(node, ast.FunctionDef)}
        for name, common in functions.items():
            calls, bypasses = _covariance_operations(module, definitions[name])
            assert not bypasses, (relative, name, bypasses)
            expected = (common,) if isinstance(common, str) else common
            assert set(expected) <= calls, (relative, name, expected)


def test_covariance_rule_recognizes_bypasses():
    """The rule identifies covariance expressions and leaves geometry and Gram matrices alone."""
    module = ast.parse(dedent("""
        from cloudet.core.pose_uncertainty import scan_block as block
        from cloudet.core.covariance_numerics import propagate_covariance as propagate
        import numpy as np

        def raw(pose, matrix, jacobian, a, b):
            blocks = block(pose, a, a) + block(pose, b, b) - block(pose, a, b) - block(pose, b, a)
            result = jacobian @ blocks @ jacobian.T
            variance = matrix[a, a] + matrix[b, b] - 2 * matrix[a, b]
            diag = np.einsum("ak,kl,al->a", jacobian, matrix, jacobian)
            return result, variance, diag

        def model(axes, points, gain):
            transformed = points @ axes
            gram = gain @ gain.T
            return transformed, gram

        def common(jacobian, covariance):
            return propagate(jacobian, covariance, "comparison")
    """))
    raw, model, common = [node for node in module.body if isinstance(node, ast.FunctionDef)]
    assert _covariance_operations(module, raw)[1] == {
        "individual pose covariance blocks", "direct covariance matrix product",
        "expanded relative variance", "direct covariance einsum",
    }
    assert not _covariance_operations(module, model)[1]
    calls, bypasses = _covariance_operations(module, common)
    assert "propagate_covariance" in calls
    assert not bypasses
