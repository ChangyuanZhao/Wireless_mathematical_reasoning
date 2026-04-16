"""
Patcher — fixes a failed operation and regenerates the rest of the plan.
=========================================================================
When executor.execute_plan() reports a failure at step k, the patcher:
  1. Shows the LLM: original plan, history up to k-1, failed step + error, workspace state
  2. Asks for corrected operations from step k onwards
  3. Returns the corrected suffix (merged with already-successful prefix)
"""

from common import DEFAULT_MODEL, MAX_TOKENS_PATCH, call_llm, _try_parse_json, StepRecord, strip_thinking
from operations import _SP_BUILTINS


PATCHER_SYSTEM = """You are an expert ISAC signal processing mathematician fixing a SymPy derivation.

A derivation plan was executed by SymPy and failed at one step. Your job:
  1. Understand why the step failed.
  2. Output CORRECTED operations starting from the failed step.
     You may also revise subsequent steps if needed.

## Output format — JSON object, nothing else
{
  "reasoning": "Why the step failed and what the fix is.",
  "operations": [
    {"store_as": "...", "operation": "...", "args": {...}, "justification": "..."},
    ...
  ]
}

The operations list replaces the failed step and everything after it.
Variables computed before the failure are already in the workspace — do not recompute them.

## Operation vocabulary (same as planner) — key args shown
define_expr   args: {"expr": "...sympy expression string..."}
diff          args: {"expr": "var_name", "var": "var_name"}
conj_inner    args: {"a": "var_name", "b": "var_name"}
sum_index     args: {"summand_expr": "...expr...", "index": "m", "lower": "0", "upper": "M-1"}
re_part       args: {"expr": "var_name"}
scalar_mult   args: {"scalar_expr": "2*alpha_sq/sigma_sq", "expr": "var_name"}
build_matrix  args: {"e11": "var_name", "e12": "var_name", "e21": "var_name", "e22": "var_name"}
matrix_add    args: {"mat1": "var_name", "mat2": "var_name"}
matrix_det    args: {"mat": "var_name"}
matrix_inv    args: {"mat": "var_name"}
extract_diag  args: {"mat": "var_name", "i": 0}
simplify      args: {"expr": "var_name"}
substitute    args: {"expr": "var_name", "old_expr": "...", "new_expr": "..."}

Special: revert {"var": "name"} — removes a variable and all dependents from workspace.
Use revert only if a previously computed variable is wrong and must be redone.

## Rules
- All required outputs must appear as store_as in your corrected operations.
- FIM elements must contain sigma_sq or N_0.
- Leave polynomial sums as polynomials in M, N, etc.
- CRB values are scalars — use extract_diag, not matrix operations directly.

## Singular FIM (det = 0 or NonInvertibleMatrixError)
If the FIM determinant is 0, this is often physically correct (e.g. single-snapshot
FDA, single-sensor range-only). Do NOT try to fix it by simplifying the FIM elements
— the singularity is a mathematical fact, not a computation error.
Instead: look at the scenario for a fusion or multi-snapshot step. Build the combined
FIM (matrix_add or direct define_expr of combined elements), whose determinant will
be nonzero, and invert that instead.
"""


def generate_patch(
    client,
    model: str,
    scenario: str,
    workspace: dict,
    original_ops: list[dict],
    history: list[StepRecord],
    failed_local_idx: int,
    failed_op: dict,
    error_msg: str,
    required_outputs: list[str],
    patch_attempt: int = 1,
) -> list[dict]:
    """
    Generate corrected operations from the failed step onwards.
    Returns a list of operation dicts (the corrected suffix).
    """
    # Workspace state at failure point (user vars only)
    skip = set(_SP_BUILTINS.keys()) | {"__builtins__"}
    ws_lines = [
        f"  {k} = {str(v)[:100]}"
        for k, v in workspace.items()
        if k not in skip and not k.startswith("_")
    ]
    ws_str = "\n".join(ws_lines) if ws_lines else "  (empty)"

    # Successful history summary
    ok_hist = [r for r in history if r.passed]
    hist_lines = [
        f"  Step {r.step}: {r.operation}({r.store_as}) → {r.result_str[:80]}"
        for r in ok_hist[-10:]   # last 10 successful steps
    ]
    hist_str = "\n".join(hist_lines) if hist_lines else "  (none)"

    # Warning summary from recent steps
    recent_warns = [
        f"  Step {r.step} ({r.store_as}): {r.warnings}"
        for r in ok_hist[-5:] if r.warnings
    ]
    warn_str = "\n".join(recent_warns)

    # Remaining original operations (from failed step onwards)
    remaining_ops = original_ops[failed_local_idx:]
    remaining_str = json_ops_summary(remaining_ops[:10])  # show up to 10

    req_str = ", ".join(required_outputs) if required_outputs else "(see scenario)"
    missing = [r for r in required_outputs if r not in workspace]
    missing_str = ", ".join(missing) if missing else "(none)"

    user_msg = (
        f"## Scenario\n{scenario}\n\n"
        f"## Required outputs\n  {req_str}\n\n"
        f"## Missing required outputs\n  {missing_str}\n\n"
        f"## Workspace at failure point\n{ws_str}\n\n"
        f"## Recent successful steps\n{hist_str}\n\n"
        + (f"## Warnings from recent results\n{warn_str}\n\n" if warn_str else "")
        + f"## Failed step\n"
        f"  operation : {failed_op.get('operation')}\n"
        f"  store_as  : {failed_op.get('store_as')}\n"
        f"  args      : {failed_op.get('args')}\n"
        f"  error     : {error_msg}\n\n"
        f"## Original plan from this step onwards\n{remaining_str}\n\n"
        f"Patch attempt {patch_attempt}. Output corrected operations from the failed step onwards."
    )

    messages = [
        {"role": "system", "content": PATCHER_SYSTEM},
        {"role": "user",   "content": user_msg},
    ]

    for attempt in range(3):
        print(f"  [Patcher] Generating patch (attempt {attempt+1})...")
        response, _usage = call_llm(client, messages, model, MAX_TOKENS_PATCH)
        response = strip_thinking(response)
        result = _try_parse_json(response)

        if isinstance(result, dict) and "operations" in result:
            ops = result["operations"]
            reasoning = result.get("reasoning", "")
            if reasoning:
                print(f"  [Patcher] Fix: {reasoning[:200]}")
            print(f"  [Patcher] Patch has {len(ops)} operations.")
            return ops

        if isinstance(result, list):
            print(f"  [Patcher] Got bare array with {len(result)} operations.")
            return result

        messages.append({"role": "assistant", "content": response})
        messages.append({
            "role": "user",
            "content": 'Output ONLY the JSON object with "reasoning" and "operations" keys.',
        })

    print("  [Patcher] WARNING: could not parse patch. Returning empty patch.")
    return []


def json_ops_summary(ops: list[dict]) -> str:
    """Format operation list for display in prompt (condensed)."""
    import json as _json
    lines = []
    for i, op in enumerate(ops):
        lines.append(
            f"  {i+1}. {op.get('operation','?')} → {op.get('store_as','?')}"
            f"  args={_json.dumps(op.get('args',{}))[:80]}"
        )
    return "\n".join(lines) if lines else "  (none)"


# Keep import available
import json
