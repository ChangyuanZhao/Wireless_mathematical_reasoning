"""
Pipeline — isac_crb: Plan-then-Execute architecture
=====================================================
Phase 0 : Analyzer  — extract symbols, pre-seed workspace
Phase 1 : Planner   — LLM generates the FULL derivation plan in one shot
Phase 2 : Executor  — SymPy executes the plan sequentially
Phase 3 : Patcher   — on failure, LLM corrects from the failed step (max N attempts)

vs isac_crb3:
  isac_crb3: 60 single-step LLM calls (blind, myopic)
  isac_crb: 1 planner call + (0..N) patcher calls on failures

Usage:
    python pipeline.py --scenario s01
    python pipeline.py --scenario scenarios/s01_nearfield_ula.py
"""

import os
import sys
import json
import argparse
import glob as _glob
import importlib.util
import re as _re

from common import (
    DEFAULT_MODEL,
    MAX_TOKENS_PLAN,
    MODEL_ALIASES,
    StepRecord,
    create_llm_client,
    model_provider,
    resolve_model_name,
    token_env_var_for_model,
)
from analyzer import analyze_and_seed
from planner import generate_plan
from executor import execute_plan, _user_vars
from patcher import generate_patch
from operations import _SP_BUILTINS


MAX_PATCH_ATTEMPTS = 3


# =============================================================================
# Helpers
# =============================================================================

def _init_workspace() -> dict:
    import sympy as sp
    ws = dict(_SP_BUILTINS)
    ws["__builtins__"] = {}
    return ws


def _parse_required_outputs(scenario: str) -> list[str]:
    match = _re.search(
        r'Required outputs.*?:(.*?)(?:\n\n|\n###|\Z)',
        scenario, _re.DOTALL | _re.IGNORECASE
    )
    if not match:
        return []
    return _re.findall(r'\b([A-Za-z_][A-Za-z0-9_]*)\b', match.group(1))


def _parse_helper_definitions(scenario: str) -> dict[str, str]:
    helpers: dict[str, str] = {}
    for raw_line in scenario.splitlines():
        line = raw_line.strip()
        if not line or "=" not in line:
            continue
        lhs, rhs = line.split("=", 1)
        lhs = lhs.strip(); rhs = rhs.strip()
        if not rhs:
            continue
        m = _re.match(r'^([A-Za-z_][A-Za-z0-9_]*)', lhs)
        if not m:
            continue
        name = m.group(1)
        if name.startswith(("F_", "CRB_")):
            continue
        helpers[name] = rhs
    return helpers


# =============================================================================
# Main derivation
# =============================================================================

def run_derivation(
    client,
    model: str,
    scenario: str,
) -> tuple[dict, list[StepRecord], str]:
    """
    Full plan-then-execute derivation.
    Returns (workspace, history, planner_reasoning).
    """
    workspace    = _init_workspace()
    history: list[StepRecord] = []

    # ── Phase 0: Analyze ──────────────────────────────────────────────
    print("\n[Phase 0] Analyzing scenario...")
    params = analyze_and_seed(client, model, scenario, workspace)

    required   = _parse_required_outputs(scenario)
    helper_defs = _parse_helper_definitions(scenario)
    if required:
        print(f"[Required outputs] {required}")

    # ── Phase 1: Plan ─────────────────────────────────────────────────
    print("\n[Phase 1] Generating derivation plan...")
    planner_reasoning, ops = generate_plan(client, model, scenario, workspace, params, required)

    if not ops:
        print("[ERROR] Planner returned empty plan. Aborting.")
        return workspace, history, planner_reasoning

    # ── Phase 2 + 3: Execute + Patch ──────────────────────────────────
    full_ops     = ops
    patch_count  = 0
    step_offset  = 0

    while True:
        print(f"\n[Phase 2] Executing plan ({len(full_ops)} operations)...")
        step_hist, failure = execute_plan(
            full_ops, workspace, helper_defs, required, step_offset
        )
        history.extend(step_hist)
        step_offset += len(step_hist)

        if failure is None:
            print("\n[Executor] All operations completed successfully.")
            break

        failed_local_idx, failed_op, error_msg = failure
        print(f"\n[Executor] Failed at local step {failed_local_idx+1}: {error_msg[:120]}")

        if patch_count >= MAX_PATCH_ATTEMPTS:
            print(f"[GIVE UP] Max patch attempts ({MAX_PATCH_ATTEMPTS}) reached.")
            break

        patch_count += 1
        print(f"\n[Phase 3] Generating patch (attempt {patch_count}/{MAX_PATCH_ATTEMPTS})...")

        corrected_suffix = generate_patch(
            client, model, scenario, workspace,
            full_ops, history,
            failed_local_idx, failed_op, error_msg,
            required, patch_attempt=patch_count,
        )

        if not corrected_suffix:
            print("[Patcher] Empty patch — giving up.")
            break

        full_ops = corrected_suffix

    # ── Check missing required outputs ────────────────────────────────
    uv = _user_vars(workspace)
    missing = [r for r in required if r not in uv]
    if missing:
        print(f"\n[WARNING] Required outputs still missing: {missing}")
    else:
        print(f"\n[DONE] All required outputs computed: {required}")

    return workspace, history, planner_reasoning


# =============================================================================
# Save and print
# =============================================================================

def save_results(
    workspace: dict,
    history: list[StepRecord],
    path: str,
    status: str = "completed",
    error: str = "",
    required_outputs: list[str] | None = None,
    planner_reasoning: str = "",
):
    import sympy
    required_outputs = required_outputs or []
    uv = _user_vars(workspace)
    missing = [n for n in required_outputs if n not in uv]
    if status == "completed" and missing:
        status = "incomplete"

    data = {
        "status":             status,
        "error":              error,
        "planner_reasoning":  planner_reasoning,
        "required_outputs":   required_outputs,
        "missing_outputs":    missing,
        "steps": [
            {
                "step":          r.step,
                "operation":     r.operation,
                "store_as":      r.store_as,
                "args":          r.args,
                "justification": r.justification,
                "result":        r.result_str,
                "passed":        r.passed,
                "error":         r.error,
                "warnings":      r.warnings,
            }
            for r in history
        ],
        "final_workspace": {
            k: str(v)
            for k, v in uv.items()
            if isinstance(v, (sympy.Basic, sympy.MatrixBase))
        },
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[Saved] {path}")


def print_summary(workspace: dict, history: list[StepRecord]):
    import sympy
    sep = "=" * 60
    n_ok  = sum(r.passed for r in history)
    n_err = sum(not r.passed for r in history)
    print(f"\n{sep}\nDerivation Summary\n{sep}")
    print(f"  Steps: {len(history)}  OK: {n_ok}  Errors: {n_err}")

    uv = _user_vars(workspace)
    crb_vars = {k: v for k, v in uv.items() if "CRB" in k.upper()}
    if crb_vars:
        print("\n  CRB Results:")
        for k, v in crb_vars.items():
            print(f"    {k} = {v}")
    else:
        print("\n  [No CRB results found]")

    print(f"\n  Final workspace:")
    for k, v in uv.items():
        if isinstance(v, (sympy.Basic, sympy.MatrixBase)):
            print(f"    {k} = {str(v)[:120]}")
    print(sep)


# =============================================================================
# Entry point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="ISAC CRB derivation — plan-then-execute (isac_crb)"
    )
    parser.add_argument("--model",       default=DEFAULT_MODEL)
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Print supported short model aliases and exit",
    )
    parser.add_argument("--token",       default=None)
    parser.add_argument("--scenario",    default=None,
                        help="Path to scenario .py/.txt or short label like 's01'")
    parser.add_argument("--label",       default=None)
    parser.add_argument("--outdir",      default="outputs")
    parser.add_argument("--plan-tokens", type=int, default=None,
                        help="Override MAX_TOKENS_PLAN (default: %(default)s)")
    args = parser.parse_args()

    if args.list_models:
        print("Supported model aliases:")
        for alias, target in sorted(MODEL_ALIASES.items()):
            print(f"  {alias:<16} -> {target}")
        print("\nYou can also pass any full Hugging Face or DeepSeek API model id to --model.")
        return

    if not args.scenario:
        parser.error("the following arguments are required: --scenario")

    # Override plan token budget if specified
    import common as _common
    if args.plan_tokens is not None:
        _common.MAX_TOKENS_PLAN = args.plan_tokens

    resolved_model = resolve_model_name(args.model)
    provider = model_provider(resolved_model)

    token_env = token_env_var_for_model(resolved_model)
    token = args.token or os.environ.get(token_env)
    if not token:
        print(f"[ERROR] {token_env} not set.")
        sys.exit(1)

    # Resolve scenario path
    spath = args.scenario
    label = args.label
    if not os.path.exists(spath):
        here    = os.path.dirname(os.path.abspath(__file__))
        pattern = os.path.join(here, "scenarios", f"{spath}*.py")
        matches = sorted(_glob.glob(pattern))
        if not matches:
            print(f"[ERROR] No scenario file matching '{spath}'")
            sys.exit(1)
        spath = matches[0]
        print(f"  [Scenario] Resolved: {spath}")

    if spath.endswith(".py"):
        spec = importlib.util.spec_from_file_location("_sc", spath)
        mod  = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        scenario = mod.SCENARIO
        if label is None and hasattr(mod, "LABEL"):
            label = mod.LABEL
    else:
        scenario = open(spath).read()

    if label is None:
        label = "default"

    model_short = resolved_model.split("/")[-1]
    plan_tag    = f"plan{_common.MAX_TOKENS_PLAN}"
    outdir      = os.path.join(args.outdir, model_short, plan_tag, label)
    os.makedirs(outdir, exist_ok=True)
    out_path    = os.path.join(outdir, "derivation.json")

    try:
        client = create_llm_client(resolved_model, token)
    except ImportError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    print("=" * 60)
    print("ISAC CRB — Plan-then-Execute (isac_crb)")
    print("=" * 60)
    print(f"  Label   : {label}")
    print(f"  Model   : {resolved_model}")
    if resolved_model != args.model:
        print(f"  Alias   : {args.model}")
    print(f"  Provider: {provider}")
    print(f"  Outdir  : {outdir}")
    print("=" * 60)

    required_outputs = _parse_required_outputs(scenario)  # parse from SCENARIO string directly

    workspace:         dict = {}
    history:           list[StepRecord] = []
    planner_reasoning: str = ""
    run_status = "completed"
    run_error  = ""

    try:
        workspace, history, planner_reasoning = run_derivation(client, resolved_model, scenario)
    except Exception as e:
        run_status = "exception"
        run_error  = f"{type(e).__name__}: {e}"
        print(f"[FATAL] {run_error}")
    finally:
        save_results(
            workspace, history, out_path,
            status=run_status, error=run_error,
            required_outputs=required_outputs,
            planner_reasoning=planner_reasoning,
        )
        print_summary(workspace, history)

    crb_found = any("CRB" in k.upper() for k in _user_vars(workspace))
    missing   = [n for n in required_outputs if n not in _user_vars(workspace)]
    if run_status != "completed" or missing or not crb_found:
        sys.exit(1)


if __name__ == "__main__":
    main()
