# isac_crb

`isac_crb` is a cleaned, self-contained project for CRB derivation in wireless sensing and ISAC scenarios using LLM planning plus SymPy execution.

This version keeps only the core code and reference derivations. Experimental outputs, figures, spreadsheets, and temporary verification scripts are intentionally excluded. Only the five selected scenarios are retained, and they are renumbered into a contiguous `s01`-`s05` set.

## Structure

```text
isac_crb/
├── pipeline.py
├── analyzer.py
├── planner.py
├── executor.py
├── patcher.py
├── operations.py
├── common.py
├── scenarios/
│   ├── s01_nearfield_ula.py
│   ├── s02_fda_range_angle.py
│   ├── s03_clutter_limited_crb.py
│   ├── s04_3d_nearfield_localization.py
│   └── s05_doppler_acceleration.py
└── answer/
    ├── s01.md
    ├── s02.md
    ├── s03.md
    ├── s04.md
    └── s05.md
```

## Scenario Renaming

| New ID | Original ID | File |
|---|---|---|
| `s01` | `s01` | `s01_nearfield_ula.py` |
| `s02` | `s02` | `s02_fda_range_angle.py` |
| `s03` | `s06` | `s03_clutter_limited_crb.py` |
| `s04` | `s07` | `s04_3d_nearfield_localization.py` |
| `s05` | `s08` | `s05_doppler_acceleration.py` |

## Setup

Install dependencies from the repository root:

```bash
pip install -r requirements.txt
```

Set your Hugging Face token:

```bash
export HF_TOKEN=...
```

For DeepSeek official API models, set:

```bash
export DEEPSEEK_API_KEY=...
```

## Usage

```bash
cd isac_crb
python pipeline.py --scenario s01
python pipeline.py --scenario s03 --model Qwen/Qwen2.5-72B-Instruct
python pipeline.py --scenario s01 --model deepseek-r1
```

Short model aliases currently supported:

```text
qwen2.5-72b  -> Qwen/Qwen2.5-72B-Instruct
deepseek-r1  -> deepseek-reasoner
```

You can inspect aliases from the CLI:

```bash
python pipeline.py --list-models
```

Outputs are written by default to:

```text
outputs/{model_name}/plan{N}/{scenario_label}/derivation.json
```

## Notes

- `planner.py` generates a full derivation plan in one shot.
- `executor.py` executes the SymPy operations sequentially with semantic guards.
- `patcher.py` repairs failed suffixes instead of regenerating the entire derivation.
- `scenarios/` is bundled inside the repository and no longer depends on external shared directories.
