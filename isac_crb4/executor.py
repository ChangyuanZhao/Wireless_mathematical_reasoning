"""
Executor — runs a list of operations sequentially with SymPy.
=============================================================
Includes all semantic guards from isac_crb3 plus result quality warnings.
Stops at the first failure and reports it so the patcher can fix it.
"""

import re as _re
from typing import Optional

from common import StepRecord
from operations import execute_operation, _SP_BUILTINS


# =============================================================================
# Workspace helpers
# =============================================================================

def _user_vars(workspace: dict) -> dict:
    skip = set(_SP_BUILTINS.keys()) | {"__builtins__"}
    return {k: v for k, v in workspace.items()
            if k not in skip and not k.startswith("_")}


def _revert_workspace(workspace: dict, history: list[StepRecord],
                      dep_graph: dict, revert_var: str) -> list[str]:
    """Remove revert_var and all transitively dependent variables."""
    to_remove: set[str] = set()
    queue = {revert_var}
    while queue:
        var = queue.pop()
        if var in to_remove:
            continue
        to_remove.add(var)
        for v, deps in dep_graph.items():
            if var in deps and v not in to_remove:
                queue.add(v)
    for var in to_remove:
        workspace.pop(var, None)
        dep_graph.pop(var, None)
    history[:] = [r for r in history if r.store_as not in to_remove]
    return sorted(to_remove)


# =============================================================================
# Dependency tracking
# =============================================================================

def _extract_deps(operation: str, args: dict, workspace: dict) -> set[str]:
    user_var_names = set(_user_vars(workspace).keys())

    def _scan(s: str) -> set[str]:
        found = set()
        for v in user_var_names:
            if _re.search(r'\b' + _re.escape(v) + r'\b', str(s)):
                found.add(v)
        return found

    def _arg(key: str) -> set[str]:
        v = args.get(key, "")
        return {v} & user_var_names if v else set()

    if operation == "diff":
        return _arg("expr") | _arg("var")
    elif operation == "define_expr":
        return _scan(args.get("expr", ""))
    elif operation in ("sum_index", "sum_m"):
        return (_scan(args.get("summand_expr", ""))
                | _scan(args.get("index", ""))
                | _scan(args.get("lower", ""))
                | _scan(args.get("upper", "")))
    elif operation == "conj_inner":
        return _arg("a") | _arg("b")
    elif operation in ("re_part", "simplify", "expand", "factor"):
        return _arg("expr")
    elif operation == "scalar_mult":
        return _arg("expr") | _scan(args.get("scalar_expr", ""))
    elif operation == "substitute":
        return (_arg("expr")
                | _scan(args.get("old_expr", ""))
                | _scan(args.get("new_expr", "")))
    elif operation in ("matrix_det", "matrix_inv"):
        return _arg("mat")
    elif operation == "matrix_add":
        return _arg("mat1") | _arg("mat2")
    elif operation == "build_matrix":
        return _arg("e11") | _arg("e12") | _arg("e21") | _arg("e22")
    elif operation == "extract_diag":
        return _arg("mat")
    return set()


# =============================================================================
# Semantic result quality checks
# =============================================================================

def _check_result_warnings(op_name: str, store_as: str, result) -> list[str]:
    s = str(result)
    warns = []

    if "zoo" in s:
        warns.append(
            f"CRITICAL: '{store_as}' contains 'zoo' (complex infinity). "
            "The formula likely has an unhandled division-by-zero. Fix this step."
        )

    # det = 0: singular FIM, cannot be inverted
    if op_name == "matrix_det" and s.strip() == "0":
        warns.append(
            f"WARNING: '{store_as}' = 0 — this FIM is singular and cannot be inverted. "
            "This is often physically correct (e.g. single-snapshot FDA where all inner "
            "products share the same Σm² factor). "
            "Do NOT call matrix_inv on this FIM. "
            "Instead, look in the scenario for a fusion or multi-snapshot step: "
            "build the combined FIM (matrix_add of two FIMs, or define_expr the combined "
            "elements), whose determinant will be nonzero, then invert that."
        )

    is_fim = store_as.startswith("F_")
    noise_present = any(nv in s for nv in ("sigma_sq", "N_0", "N0"))
    try:
        import sympy as _sp
        is_zero = (result == 0)
    except Exception:
        is_zero = (s == "0")

    if is_fim and not noise_present and not is_zero:
        warns.append(
            f"WARNING: '{store_as}' looks like a FIM term but contains no noise "
            "variable (sigma_sq or N_0). The Slepian-Bangs formula needs 1/sigma^2."
        )

    if op_name == "re_part" and ("re(" in s or "im(" in s):
        warns.append(
            f"WARNING: '{store_as}' still contains unevaluated re()/im() after re_part. "
            "SymPy could not compute the real part — expression too complex."
        )

    if is_fim and "Piecewise" in s:
        warns.append(
            f"WARNING: '{store_as}' contains Piecewise (geometric-series closed form). "
            "This will not simplify cleanly in matrix operations."
        )

    if store_as.startswith("CRB_") and "Abs(" in s:
        warns.append(
            f"WARNING: '{store_as}' contains Abs() — use alpha_sq instead of Abs(alpha)**2."
        )

    return warns


# =============================================================================
# Execute plan
# =============================================================================

def execute_plan(
    operations: list[dict],
    workspace: dict,
    helper_defs: dict,
    required_outputs: list[str],
    step_offset: int = 0,
) -> tuple[list[StepRecord], Optional[tuple]]:
    """
    Execute an ordered list of operation dicts sequentially.

    Returns:
        history    : list of StepRecord (one per executed operation)
        failure    : (step_idx, op_dict, error_str) if a step failed, else None

    Stops at the FIRST failure so the patcher can fix from that point.
    """
    import sympy as _sp
    history: list[StepRecord] = []
    dep_graph: dict[str, set[str]] = {}

    for local_idx, op_dict in enumerate(operations):
        step_idx  = step_offset + local_idx + 1
        store_as  = op_dict.get("store_as") or ""
        op_name   = op_dict.get("operation", "")
        args      = op_dict.get("args", {})
        just      = op_dict.get("justification", "")

        print(f"\n{'─'*60}")
        print(f"[Step {step_idx}] {op_name}  →  {store_as}")
        print(f"  args: {args}")

        # ── Handle revert ──────────────────────────────────────────────
        if op_name == "revert":
            var = args.get("var", "")
            if var and var in _user_vars(workspace):
                removed = _revert_workspace(workspace, history, dep_graph, var)
                print(f"  [REVERT] Removed: {removed}")
            else:
                print(f"  [REVERT] '{var}' not found — skipping.")
            continue

        if not store_as:
            print("  [SKIP] No store_as.")
            continue

        # ── Pre-execution guards ───────────────────────────────────────
        try:
            uv = _user_vars(workspace)

            # Guard 1: build_matrix — FIM elements must be scaled
            if op_name == "build_matrix":
                for key in ("e11", "e12", "e21", "e22"):
                    vname = args.get(key, "")
                    if vname in uv:
                        val = uv[vname]
                        if val == 0:
                            continue
                        s = str(val)
                        if "sigma_sq" not in s and "alpha_sq" not in s:
                            raise ValueError(
                                f"ScalingError: FIM element '{vname}' lacks sigma_sq/alpha_sq. "
                                f"Apply scalar_mult with 2*alpha_sq/sigma_sq before build_matrix."
                            )

            # ── Execute ────────────────────────────────────────────────
            result     = execute_operation(op_name, args, workspace)
            result_str = str(result)
            short_str  = result_str[:200] + ("..." if len(result_str) > 200 else "")

            # Guard 2: suspicious zero derivative
            if op_name == "diff" and result == 0:
                expr_name = args.get("expr", "")
                var_name  = args.get("var", "")
                expr_text = str(workspace.get(expr_name, expr_name))
                for hname, rhs in helper_defs.items():
                    if hname in expr_text and _re.search(
                        r'\b' + _re.escape(var_name) + r'\b', rhs
                    ):
                        raise ValueError(
                            f"DependencyError: diff={0} but helper '{hname}' depends on "
                            f"'{var_name}'. Define '{hname}' with define_expr first."
                        )

            # Guard 3: CRB must be scalar
            if "CRB" in store_as and isinstance(result, _sp.MatrixBase):
                raise ValueError(
                    f"TypeError: '{store_as}' is a Matrix but CRB must be a scalar. "
                    "Use extract_diag(FIM_inv, i) to get the scalar CRB."
                )

            # Overwrite check
            if store_as in _user_vars(workspace):
                old_val = workspace[store_as]
                try:
                    diff = result - old_val
                    equiv = (
                        diff == 0
                        or _sp.expand(diff) == 0
                        or _sp.simplify(diff) == 0
                        or str(_sp.expand(result)) == str(_sp.expand(old_val))
                    )
                    if equiv:
                        print(f"  [OK] {store_as} updated (equivalent)")
                    else:
                        raise ValueError(
                            f"OverwriteError: '{store_as}' exists and new value differs.\n"
                            f"  old: {str(old_val)[:100]}\n"
                            f"  new: {str(result)[:100]}\n"
                            "Use a different variable name or revert first."
                        )
                except TypeError:
                    if str(result) == str(old_val):
                        print(f"  [OK] {store_as} updated (identical)")
                    else:
                        raise ValueError(
                            f"OverwriteError: '{store_as}' exists. Cannot verify. "
                            "Use a different name."
                        )
            else:
                print(f"  [OK] {store_as} = {short_str}")

            workspace[store_as] = result

            # Track dependencies
            deps = _extract_deps(op_name, args, workspace)
            deps.discard(store_as)
            dep_graph[store_as] = deps

            # Semantic warnings
            result_warns = _check_result_warnings(op_name, store_as, result)
            warn_str = "\n".join(result_warns)
            for w in result_warns:
                print(f"  [WARN] {w[:120]}")

            history.append(StepRecord(
                step=step_idx, operation=op_name, store_as=store_as,
                args=args, justification=just, result_str=result_str,
                passed=True, warnings=warn_str,
            ))

        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            print(f"  [ERROR] {err_msg}")
            history.append(StepRecord(
                step=step_idx, operation=op_name, store_as=store_as,
                args=args, justification=just, result_str="",
                passed=False, error=err_msg,
            ))
            return history, (local_idx, op_dict, err_msg)

    # All operations succeeded
    return history, None
