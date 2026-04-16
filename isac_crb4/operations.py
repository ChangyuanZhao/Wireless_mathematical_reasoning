"""
SymPy operation library — the "tools" the LLM strategist can invoke.

Each operation takes:
  op_name : str   — operation name
  args    : dict  — operation-specific arguments
  workspace: dict — the shared namespace of computed SymPy objects

Returns the SymPy result, or raises on error.
The result is stored in workspace[store_as] by the pipeline.
"""

import sympy as sp


# Seed namespace: always available for expression evaluation
_SP_BUILTINS = {
    "sp": sp,
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
    "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt,
    "Abs": sp.Abs, "conjugate": sp.conjugate,
    "re": sp.re, "im": sp.im,
    # Aliases so LLM can use operation names as functions inside define_expr
    "re_part": sp.re, "im_part": sp.im, "conj": sp.conjugate,
    "I": sp.I, "pi": sp.pi, "E": sp.E, "oo": sp.oo,
    "Symbol": sp.Symbol, "symbols": sp.symbols,
    "Matrix": sp.Matrix, "Sum": sp.Sum,
    "diff": sp.diff, "simplify": sp.simplify,
    "expand": sp.expand, "factor": sp.factor,
    "Rational": sp.Rational,
}


def _eval_expr(expr_str: str, workspace: dict):
    """Evaluate an expression string in the workspace context."""
    # 'lambda' is a Python keyword — replace with 'lam' (wavelength convention)
    expr_str = str(expr_str).replace("lambda", "lam")
    ns = {**_SP_BUILTINS, **workspace}
    try:
        return eval(expr_str, ns)
    except Exception as e:
        raise ValueError(f"Cannot evaluate expression '{expr_str}': {e}")


def _get(name: str, workspace: dict):
    """Retrieve a variable from the workspace, or evaluate as a literal/expression."""
    if name in workspace:
        return workspace[name]
    # Allow numeric literals like '0', '1', '-1' directly
    try:
        return _eval_expr(name, workspace)
    except Exception:
        pass
    available = [k for k in workspace if not k.startswith("_")
                 and k not in _SP_BUILTINS]
    raise NameError(
        f"Variable '{name}' not in workspace.\n"
        f"Available: {available}"
    )


def execute_operation(op_name: str, args: dict, workspace: dict):
    """
    Dispatch to the correct SymPy operation.
    Returns the computed SymPy object.
    """

    # ── Symbol / expression setup ──────────────────────────────────────────

    if op_name == "define_symbol":
        name = args["name"]
        assumptions = args.get("assumptions", {})
        return sp.Symbol(name, **assumptions)

    elif op_name == "define_expr":
        return _eval_expr(args["expr"], workspace)

    # ── Calculus ───────────────────────────────────────────────────────────

    elif op_name == "diff":
        expr = _get(args["expr"], workspace)
        var  = _get(args["var"],  workspace)
        return sp.diff(expr, var)

    # ── Inner products and sums ────────────────────────────────────────────

    elif op_name == "conj_inner":
        a = _get(args["a"], workspace)
        b = _get(args["b"], workspace)
        return sp.conjugate(a) * b

    elif op_name in ("sum_index", "sum_m"):
        # Backward-compatible generic summation over any integer index.
        index_name = args.get("index") or args.get("m", "m")
        index = workspace.get(index_name) or sp.Symbol(index_name, integer=True)
        lower    = _eval_expr(str(args["lower"]),    workspace)
        upper    = _eval_expr(str(args["upper"]),    workspace)
        summand  = _eval_expr(args["summand_expr"],  {**workspace, index_name: index})
        return sp.Sum(summand, (index, lower, upper)).doit()

    # ── Real part and scaling ──────────────────────────────────────────────

    elif op_name == "re_part":
        expr = _get(args["expr"], workspace)
        return sp.re(expr)

    elif op_name == "scalar_mult":
        scalar = _eval_expr(args["scalar_expr"], workspace)
        expr   = _get(args["expr"], workspace)
        return sp.expand(scalar * expr)

    # ── Matrix operations ──────────────────────────────────────────────────

    elif op_name == "build_matrix":
        e11 = _get(args["e11"], workspace)
        e12 = _get(args["e12"], workspace)
        e21 = _get(args["e21"], workspace)
        e22 = _get(args["e22"], workspace)
        return sp.Matrix([[e11, e12], [e21, e22]])

    elif op_name == "matrix_add":
        m1 = _get(args["mat1"], workspace)
        m2 = _get(args["mat2"], workspace)
        return m1 + m2

    elif op_name == "matrix_det":
        mat = _get(args["mat"], workspace)
        # Preserve the exact determinant without forcing a global expand.
        # Full expansion is often much slower and is not needed for correctness.
        return mat.det()

    elif op_name == "matrix_inv":
        mat = _get(args["mat"], workspace)
        # For 2x2, use the exact adjugate formula and avoid eager expand/simplify.
        # This keeps the result mathematically identical while reducing expression swell.
        if mat.shape == (2, 2):
            a, b, c, d = mat[0,0], mat[0,1], mat[1,0], mat[1,1]
            det = a*d - b*c
            return sp.Matrix([
                [d / det,  -b / det],
                [-c / det, a / det],
            ])
        return mat.inv()

    elif op_name == "extract_diag":
        mat = _get(args["mat"], workspace)
        i   = int(args["i"])
        # Return the exact diagonal entry. Callers can request simplify explicitly.
        return mat[i, i]

    # ── Simplification ─────────────────────────────────────────────────────

    elif op_name == "simplify":
        expr = _get(args["expr"], workspace)
        return sp.simplify(expr)

    elif op_name == "expand":
        expr = _get(args["expr"], workspace)
        return sp.expand(expr)

    elif op_name == "factor":
        expr = _get(args["expr"], workspace)
        return sp.factor(expr)

    elif op_name == "substitute":
        expr    = _get(args["expr"], workspace)
        old     = _eval_expr(args["old_expr"], workspace)
        new     = _eval_expr(args["new_expr"], workspace)
        return expr.subs(old, new)

    # ── Unknown ────────────────────────────────────────────────────────────

    else:
        raise ValueError(
            f"Unknown operation '{op_name}'. "
            f"Valid operations: define_symbol, define_expr, diff, conj_inner, "
            f"sum_index, sum_m, re_part, scalar_mult, build_matrix, matrix_add, matrix_det, "
            f"matrix_inv, extract_diag, simplify, expand, factor, substitute, done"
        )
