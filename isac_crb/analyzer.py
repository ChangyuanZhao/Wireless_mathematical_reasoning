from __future__ import annotations

"""
Analyzer — Extract scenario parameters and pre-populate workspace
=================================================================
Before derivation begins, the LLM reads the scenario and outputs
a list of parameters with:
  - Python-safe variable name (e.g. "lam" for wavelength, not "lambda")
  - SymPy assumptions (real, positive, integer, complex)
  - Brief description

Only base symbols are seeded into the workspace. Intermediate expressions are
not pre-injected, so the strategist retains responsibility for choosing the
derivation path.
"""

import os
import sys
import json
import argparse

import sympy as sp

from common import (
    DEFAULT_MODEL, MAX_TOKENS_STRATEGY, MODEL_ALIASES,
    call_llm, create_llm_client, extract_json_object,
    resolve_model_name, token_env_var_for_model,
)


ANALYZER_SYSTEM = """You are a signal processing parameter extractor.

Given a scenario description for an ISAC (Integrated Sensing and Communication)
CRB derivation, output a JSON object with two keys: "symbols" and "expressions".

## Part 1: "symbols"
Extract ALL scalar parameters and variables. For each output:
  - "var":          Python-safe variable name (see naming rules below)
  - "scenario_name": the name as written in the scenario (e.g. "lambda", "sigma^2")
  - "assumptions":  one of "real", "positive", "integer_positive", "complex", "integer"
  - "description":  one short phrase

### Naming rules
- Use only ASCII letters, digits, underscores.
- "lambda" -> "lam"        (lambda is a Python keyword)
- "sigma^2" or "sigma_sq"  -> "sigma_sq"
- "Delta_f" or "Δf"        -> "Delta_f"
- summation index m        -> "m"  (integer, no positivity constraint)
- array size M, N, K, L    -> keep as-is (integer_positive)

### Assumption rules
- "positive":         distances (R, d), frequencies (f_c, Delta_f, lam, c),
                      variances (sigma_sq), bandwidths, spacings — anything > 0
- "real":             angles (theta, phi), signed real quantities
- "integer_positive": array sizes (M, N, K, L)
- "integer":          summation indices (m, n, k) — may be zero or negative
- "complex":          channel coefficients (alpha, h), complex gains

Include alpha_sq whenever alpha appears (always needed for FIM scaling).
Do NOT include derived quantities (FIM elements, CRB) — only scenario parameters.
Do NOT include helper quantities that are explicitly defined as functions of other
variables in the scenario, such as:
  psi = ...,
  xi = ...,
  u = ...,
  v = ...,
  f_k = ...,
  t_k = ...,
  A(theta) = ...
These are dependent expressions, not base symbols.

## Part 2: "expressions"
To preserve derivation autonomy, return an empty list:
  "expressions": []

Do not precompute steering phases, steering vectors, helper geometries, or any
other intermediate expressions from the scenario. The strategist will decide
which intermediate quantities to introduce later.

### Output format — a JSON object, nothing else
{
  "symbols": [
    {"var": "lam",      "scenario_name": "lambda",   "assumptions": "positive",         "description": "wavelength"},
    {"var": "theta",    "scenario_name": "theta",    "assumptions": "real",             "description": "angle of arrival"},
    {"var": "R",        "scenario_name": "R",        "assumptions": "positive",         "description": "range"},
    {"var": "d",        "scenario_name": "d",        "assumptions": "positive",         "description": "antenna spacing"},
    {"var": "M",        "scenario_name": "M",        "assumptions": "integer_positive", "description": "number of antennas"},
    {"var": "m",        "scenario_name": "m",        "assumptions": "integer",          "description": "antenna index"},
    {"var": "sigma_sq", "scenario_name": "sigma^2",  "assumptions": "positive",         "description": "noise variance"},
    {"var": "alpha",    "scenario_name": "alpha",    "assumptions": "complex",          "description": "complex channel gain"},
    {"var": "alpha_sq", "scenario_name": "|alpha|^2","assumptions": "positive",         "description": "channel gain squared magnitude"}
  ],
  "expressions": []
}
"""


def _assumptions_kwargs(assumption_str: str) -> dict:
    mapping = {
        "positive":         {"positive": True},
        "real":             {"real": True},
        "integer_positive": {"positive": True, "integer": True},
        "integer":          {"integer": True},
        "complex":          {"complex": True},
    }
    return mapping.get(assumption_str, {})


def analyze_scenario(
    client: InferenceClient,
    model: str,
    scenario: str,
) -> dict:
    """
    Ask LLM to extract scenario parameters.
    Returns a dict with keys "symbols" (list) and "expressions" (list).
    """
    messages = [
        {"role": "system", "content": ANALYZER_SYSTEM},
        {"role": "user",   "content": f"Scenario:\n{scenario}\n\nOutput the JSON object."},
    ]

    import re
    from common import _fix_json_escapes, strip_thinking
    for attempt in range(3):
        response, _usage = call_llm(client, messages, model, MAX_TOKENS_STRATEGY)
        response = strip_thinking(response)

        text = re.sub(r"```(?:json)?\s*", "", response).replace("```", "").strip()

        # Try JSON object (new format)
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1:
            raw = text[start:end+1]
            for candidate in (raw, _fix_json_escapes(raw)):
                try:
                    result = json.loads(candidate)
                    if isinstance(result, dict) and "symbols" in result:
                        return result
                except json.JSONDecodeError:
                    pass

        # Fall back: try JSON array (old format)
        start, end = text.find("["), text.rfind("]")
        if start != -1 and end != -1:
            raw = text[start:end+1]
            for candidate in (raw, _fix_json_escapes(raw)):
                try:
                    params = json.loads(candidate)
                    if isinstance(params, list) and params:
                        return {"symbols": params, "expressions": []}
                except json.JSONDecodeError:
                    pass

        messages.append({"role": "assistant", "content": response})
        messages.append({"role": "user", "content": "Output ONLY the JSON object with 'symbols' and 'expressions' keys. No prose."})

    print("[Analyzer] WARNING: could not parse analyzer output.")
    return {"symbols": [], "expressions": []}


def seed_workspace(params: list[dict], workspace: dict) -> list[tuple]:
    """
    Define SymPy symbols for each extracted parameter and inject into workspace.
    Returns list of (var, assumptions, description) for display.
    """
    defined = []
    for p in params:
        var  = p.get("var", "")
        desc = p.get("description", "")
        astr = p.get("assumptions", "positive")
        if not var:
            continue
        kwargs = _assumptions_kwargs(astr)
        sym = sp.Symbol(var, **kwargs)
        workspace[var] = sym
        defined.append((var, astr, desc))
    return defined


def analyze_and_seed(
    client: InferenceClient,
    model: str,
    scenario: str,
    workspace: dict,
) -> list[dict]:
    """
    Full pipeline: analyze scenario → extract params → seed workspace.
    Returns the raw symbol param list (for saving/display and rename notes).
    """
    print("[Analyzer] Extracting scenario parameters and signal model...")
    result = analyze_scenario(client, model, scenario)

    params = result.get("symbols", [])
    if not params:
        print("[Analyzer] No parameters extracted — workspace not seeded.")
        return []

    # Step 1: define all symbols
    defined_syms = seed_workspace(params, workspace)
    print(f"[Analyzer] Defined {len(defined_syms)} symbols:")
    for var, astr, desc in defined_syms:
        print(f"  {var:<15} ({astr:<18}) — {desc}")

    print("[Analyzer] Intermediate expressions are not pre-seeded.")

    return params


# =============================================================================
# Standalone
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",    default=DEFAULT_MODEL)
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Print supported short model aliases and exit",
    )
    parser.add_argument("--token",    default=None)
    parser.add_argument("--scenario", default=None)
    args = parser.parse_args()

    if args.list_models:
        print("Supported model aliases:")
        for alias, target in sorted(MODEL_ALIASES.items()):
            print(f"  {alias:<16} -> {target}")
        print("\nYou can also pass any full Hugging Face or DeepSeek API model id to --model.")
        return

    if not args.scenario:
        parser.error("the following arguments are required: --scenario")

    resolved_model = resolve_model_name(args.model)
    token_env = token_env_var_for_model(resolved_model)
    token = args.token or os.environ.get(token_env)
    if not token:
        print(f"[ERROR] {token_env} not set.")
        sys.exit(1)

    if args.scenario.endswith(".py"):
        import importlib.util
        spec = importlib.util.spec_from_file_location("_sc", args.scenario)
        mod  = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        scenario = mod.SCENARIO
    else:
        scenario = open(args.scenario).read()

    try:
        client = create_llm_client(resolved_model, token)
    except ImportError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    import sympy as sp
    from operations import _SP_BUILTINS
    workspace = dict(_SP_BUILTINS)

    params = analyze_and_seed(client, resolved_model, scenario, workspace)
    print(f"\nFull param list:\n{json.dumps(params, indent=2)}")


if __name__ == "__main__":
    main()
