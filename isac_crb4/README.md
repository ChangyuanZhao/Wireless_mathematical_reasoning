# isac_crb4

精简后的自包含版 `isac_crb4`，用于用 LLM + SymPy 自动推导 ISAC/雷达感知场景下的 CRB。

这个版本只保留核心代码，不包含实验结果、统计图、xlsx 汇总或临时验证脚本；场景也只保留当前使用的 5 个，并重命名为连续编号。

## 目录

```text
isac_crb4/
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

## 场景重命名

| 新编号 | 原编号 | 文件 |
|---|---|---|
| `s01` | `s01` | `s01_nearfield_ula.py` |
| `s02` | `s02` | `s02_fda_range_angle.py` |
| `s03` | `s06` | `s03_clutter_limited_crb.py` |
| `s04` | `s07` | `s04_3d_nearfield_localization.py` |
| `s05` | `s08` | `s05_doppler_acceleration.py` |

## 运行

先安装依赖：

```bash
pip install -r requirements.txt
```

设置 Hugging Face token：

```bash
export HF_TOKEN=...
```

运行示例：

```bash
cd isac_crb4
python pipeline.py --scenario s01
python pipeline.py --scenario s03 --model Qwen/Qwen2.5-72B-Instruct
```

输出默认写入：

```text
outputs/{model_name}/plan{N}/{scenario_label}/derivation.json
```

## 说明

- `planner.py` 负责一次性生成完整推导计划。
- `executor.py` 按顺序执行 SymPy 操作，并做语义检查。
- `patcher.py` 在失败时让 LLM 只修补失败后的步骤。
- `scenarios/` 已内置在仓库内，不再依赖外部共享目录。
