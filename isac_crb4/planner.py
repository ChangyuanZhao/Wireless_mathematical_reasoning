"""
Planner — LLM generates the full derivation plan in one shot.
=============================================================
Architecture difference vs isac_crb3:
  isac_crb3: LLM proposes ONE operation per turn (blind single-step)
  isac_crb4: LLM writes the FULL derivation plan upfront, then SymPy executes it

The planner prompt asks the LLM to:
  1. Reason through the complete derivation in plain mathematics (scratchpad)
  2. Translate that reasoning into an ordered list of SymPy operations

This gives the LLM global context over the entire derivation, avoiding the
local myopia and loop patterns seen in isac_crb3.
"""

import json
import re as _re

import common as _common
from common import DEFAULT_MODEL, call_llm, _try_parse_json, strip_thinking


# =============================================================================
# Prompt
# =============================================================================

PLANNER_SYSTEM = """You are an expert ISAC (Integrated Sensing and Communication) signal processing mathematician.

## Your task
Given a scenario, plan the COMPLETE CRB derivation as an ordered list of SymPy operations.

## Workflow — do this in two passes inside the "reasoning" field
Pass 1: Write the full mathematical derivation in plain notation.
  - Show every formula, derivative, and intermediate step.
  - Identify which SymPy operations map to each step.
  - Decide on variable names before you commit to them.

Pass 2: Translate pass 1 into the "operations" array.
  - Every step from pass 1 becomes one (or a few) operations.
  - All required outputs must appear as store_as values.

## Output format — TWO clearly separated blocks

First, write your full mathematical derivation in free text between these tags:
<REASONING>
...your complete derivation in plain math notation...
</REASONING>

Then, output ONLY the JSON operations array between these tags (no reasoning inside):
<PLAN>
[
  {
    "store_as": "variable_name",
    "operation": "operation_name",
    "args": { ... },
    "justification": "one line"
  },
  ...
]
</PLAN>

IMPORTANT: The <PLAN> block must contain ONLY a valid JSON array. No prose, no comments.

## Operation vocabulary

### Symbol / expression setup
define_symbol
  args: {"name": "R", "assumptions": {"positive": true}}
  Assumption guide:
    positive=true   → distances, frequencies, speeds, spacings, variances
    real=true       → angles (theta, phi), signed quantities
    integer+positive → array sizes M, N, K, L
    complex=true    → channel coefficients (alpha)
  Use "lam" (not "lambda"). Do NOT redefine symbols already in the workspace.

define_expr
  args: {"expr": "sp.exp(sp.I * m * (psi - xi * R))"}
  Evaluated in workspace context. Use sp.sin, sp.cos, sp.exp, sp.pi, sp.I.
  Imaginary unit: ALWAYS write sp.I (never j, i, or sqrt(-1)).

### Calculus
diff
  args: {"expr": "phi_m", "var": "theta"}
  Differentiates workspace[expr] with respect to workspace[var].

### Inner products and sums
conj_inner
  args: {"a": "da_dtheta", "b": "da_dR"}
  Computes sp.conjugate(workspace[a]) * workspace[b].

sum_index
  args: {"summand_expr": "d_phi_m_d_theta**2", "index": "m", "lower": "0", "upper": "M-1"}
  summand_expr is evaluated in workspace context.
  Use for any index: m, k, l, p, q, n.

### Real part and scaling
re_part
  args: {"expr": "inner_tt"}
  Takes sp.re(workspace[expr]).

scalar_mult
  args: {"scalar_expr": "2*alpha_sq/sigma_sq", "expr": "sum_tt"}
  Computes sp.expand(scalar * workspace[expr]).

### Matrix operations
build_matrix
  args: {"e11": "F_tt", "e12": "F_tr", "e21": "F_tr", "e22": "F_rr"}
  Builds 2×2 SymPy Matrix.

matrix_add
  args: {"mat1": "FIM1", "mat2": "FIM2"}

matrix_det
  args: {"mat": "FIM"}

matrix_inv
  args: {"mat": "FIM"}

extract_diag
  args: {"mat": "FIM_inv", "i": 0}
  Gets workspace[mat][i,i] (0-indexed).

### Simplification
simplify   args: {"expr": "CRB_theta"}   — expr is a VARIABLE NAME, not an expression string
expand     args: {"expr": "F_tt"}
factor     args: {"expr": "det_F"}
substitute args: {"expr": "F_tt", "old_expr": "old", "new_expr": "new"}

## Rules

### Workspace
- All scenario symbols are ALREADY defined (analyzer pre-seeded them).
  Do NOT re-define them with define_symbol.
- phi_m is pre-seeded as the real phase (no sp.I). Use it directly.
- Only use define_symbol for genuinely new helper symbols (rare).
- Name helpers that appear in the scenario (psi, xi, u, v, f_k) with define_expr
  BEFORE differentiating any expression that uses them.

### Correctness
- FIM elements must contain sigma_sq or N_0 (Slepian-Bangs scaling).
- Leave polynomial sums as polynomials in M, N, K — do NOT substitute
  closed-form sum identities (e.g. sum(m^2) = M(M-1)(2M-1)/6).
  SymPy will expand these correctly; identities cause substitution loops.
- CRB values are scalars, not matrices. Use extract_diag on the inverse FIM.
- For 2×2 FIM with elements F_11, F_12, F_22:
    CRB_1 = F_22 / det_F,  CRB_2 = F_11 / det_F   (scalar_mult with 1/det_F)

### Plan completeness
- Your operations list must be self-contained: every required output
  must appear as a store_as in the list.
- Order matters: define variables before using them.
- Prefer fewer, cleaner steps over many small redundant steps.
"""


# =============================================================================
# Generate plan
# =============================================================================

def generate_plan(
    client,
    model: str,
    scenario: str,
    workspace: dict,
    params: list[dict],
    required_outputs: list[str],
) -> tuple[str, list[dict]]:
    """
    Ask LLM to produce a full derivation plan.
    Returns (reasoning, ops).
    """
    from operations import _SP_BUILTINS

    # Build workspace summary (user-defined vars only)
    skip = set(_SP_BUILTINS.keys()) | {"__builtins__"}
    ws_lines = [
        f"  {k} = {str(v)[:100]}"
        for k, v in workspace.items()
        if k not in skip and not k.startswith("_")
    ]
    ws_str = "\n".join(ws_lines) if ws_lines else "  (symbols only — no expressions yet)"

    # Rename note
    renames = [(p["scenario_name"], p["var"]) for p in (params or [])
               if p.get("scenario_name") and p.get("var") != p.get("scenario_name")]
    rename_str = ""
    if renames:
        lines = ["## Symbol renames (use workspace names in all expressions)"]
        for sn, vn in renames:
            lines.append(f"  '{sn}'  →  {vn}")
        rename_str = "\n".join(lines) + "\n\n"

    req_str = ", ".join(required_outputs) if required_outputs else "(see scenario)"

    user_msg = (
        f"## Scenario\n{scenario}\n\n"
        + rename_str
        + f"## Required outputs\n  {req_str}\n\n"
        + f"## Current workspace (pre-seeded by analyzer)\n{ws_str}\n\n"
        "Plan the complete derivation. Output the JSON object."
    )

    messages = [
        {"role": "system", "content": PLANNER_SYSTEM},
        {"role": "user",   "content": user_msg},
    ]

    for attempt in range(3):
        print(f"  [Planner] Generating plan (attempt {attempt+1})...")
        response, _usage = call_llm(client, messages, model, _common.MAX_TOKENS_PLAN)
        response = strip_thinking(response)

        reasoning, ops = _parse_tagged_response(response)
        if ops:
            if reasoning:
                print(f"  [Planner] Reasoning ({len(reasoning)} chars): {reasoning[:200]}...")
            print(f"  [Planner] Plan has {len(ops)} operations.")
            _print_plan(ops)
            return reasoning, ops

        # Retry
        messages.append({"role": "assistant", "content": response})
        messages.append({
            "role": "user",
            "content": (
                "Your response could not be parsed. "
                "Output EXACTLY two tagged blocks:\n"
                "<REASONING>\n...derivation...\n</REASONING>\n"
                "<PLAN>\n[...JSON array of operations...]\n</PLAN>\n"
                "The <PLAN> block must contain ONLY a valid JSON array, nothing else."
            ),
        })

    print("[Planner] WARNING: could not parse plan. Returning empty plan.")
    return "", []


def _parse_tagged_response(text: str) -> tuple[str, list]:
    """Extract reasoning and ops from <REASONING>...</REASONING> <PLAN>...</PLAN> tags.
    Falls back to bare JSON array/object if tags are missing."""
    reasoning = ""
    m = _re.search(r"<REASONING>(.*?)</REASONING>", text, _re.DOTALL)
    if m:
        reasoning = m.group(1).strip()

    # Try <PLAN> tag first
    m = _re.search(r"<PLAN>(.*?)</PLAN>", text, _re.DOTALL)
    if m:
        raw = m.group(1).strip()
        # strip markdown fences inside tag
        raw = _re.sub(r"```(?:json)?\s*", "", raw).replace("```", "").strip()
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return reasoning, parsed
            if isinstance(parsed, dict) and "operations" in parsed:
                return reasoning, parsed["operations"]
        except json.JSONDecodeError:
            pass

    # Fallback: bare JSON from full response
    result = _try_parse_json(text)
    if isinstance(result, list):
        return reasoning, result
    if isinstance(result, dict) and "operations" in result:
        return result.get("reasoning", reasoning), result["operations"]

    return reasoning, []


def _print_plan(ops: list[dict]):
    for i, op in enumerate(ops):
        store = op.get("store_as", "?")
        name  = op.get("operation", "?")
        just  = op.get("justification", "")[:60]
        print(f"    {i+1:2d}. {name:15s} → {store:<25s}  {just}")
