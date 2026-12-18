# AgriFlyNav: A Vision-and-Language Navigation Benchmark for Agricultural UAVs

Official benchmark documentation, core protocol & metric package, dataset schemas, representative episode samples, dual-rater instruction audit records, and paper-table reproduction scripts accompanying the manuscript:

> **AgriFlyNav: A vision-and-language navigation benchmark for agricultural UAVs**  
> Rui Ming, Qinglong Rao, Yuanzhen Ou, Cancan Song, Rui Jiang\*, Qiang Lu, Haibo Luo, Zhiyan Zhou\*  
> *Submitted to Smart Agricultural Technology (Elsevier)*

## Repository Contents

This repository provides all lightweight code, configurations, sample episodes, audit records, and verified result summaries required to inspect the dataset structure, verify every evaluation metric and agent protocol rule, and reproduce the paper's statistical tables and human-audit analyses:

- **`agriflynav/`**: Clean, self-contained reference Python package aligned with Sections 3–4 of the manuscript:
  - `actions.py`: Seven-action discrete UAV interface (`FORWARD`, `TURN_LEFT`, `TURN_RIGHT`, `ASCEND`, `DESCEND`, `LOOK_DOWN`, `STOP`), physical step sizes (`2.0 m` horizontal, `1.0 m` vertical, `±15°` yaw, `-15°` gimbal), altitude bounds `[2.0 m, 30.0 m]`, and 10-step macro-action cap.
  - `agent_core.py`: Exact AgriFly-Agent prompt template (`Qwen/Qwen2.5-VL-3B-Instruct`), two-line `KEYFRAME`/`ACTION` parser, FIFO compact visual memory (`K = 2` event-driven Eq. 7, plus `K = 0` and uniform `stride = 3` ablation modes), privileged `+Terminal` candidate selection (nearest-start tie-breaking, uniform active top-1 retention, `20 m` stop trigger), and the 12-decision early-stop guard (`STOP → FORWARD`).
  - `metrics.py`: Exact implementations of `NE` (2D horizontal), `SR`/`OSR` (Eq. 1), `SPL`, `nDTW`/`SDTW` (3D XYZ, Eqs. 2–3), terminal `Visible`, `[0, 1] × [0, 1]` normalized bounding-box centering `V&C` (Eqs. 4–5), `Mask_pct`, `SR∧Vis`, `SR∧V&C`, 95% Wilson CIs, exact two-sided McNemar tests, Cohen's κ, Gwet's AC1, and paired bootstrap tests.
- **`configs/`**: Formal JSON specifications of the action space, closed-loop tracks (`Onboard-only` vs. privileged `+Terminal`), QLoRA training hyperparameters (`NF4`, `r=16`, `α=32`, dropout `0.05`, `lr=2e-5`, 2 epochs, greedy decoding, ~18 h on 24 GB RTX 4090), and the 6-split corpus (`3,000` episodes, `76,915` keyframes, `72` unique simulated farms).
- **`data_samples/`**: Complete JSONL/segmentation schema (`episode_schema.md`) and 10 real `test_unseen` episodes (2 per task across all five agricultural tasks).
- **`audit/`**: Four-criterion dual-rater audit rubric, independent Rater A / Rater B CSV sheets across 50 stratified `test_unseen` episodes spanning all 11 held-out scenes, agreement summary JSON, and the 50 non-templated operator instructions.
- **`results_summary/`**: Verified JSON summaries for all closed-loop runs (Tables 5–10), full 5-split threshold sensitivity grids (`3–50 m`, `>0 px` to `>=2.0%`, `0.10–0.50`), fixed-path stopping counterfactual diagnostics, and 72-scene agronomic diagnostics.
- **`evaluation/` & `tests/`**: Zero-dependency verification scripts and unit tests (`unittest` / `pytest` compatible).

> **Full Asset Release:** Large packaged assets—including the 72 UE5–AirSim agricultural farm binaries, full 3,000-episode archive (`76,915` synchronized RGB/depth/segmentation frames), and fine-tuned model checkpoints—will be released via public archival storage (Hugging Face / Zenodo) and linked here upon manuscript acceptance.

## Quick Verification & Reproduction

Requires **Python 3.9+** (standard library only; no GPU or simulator required):

```bash
# 1. Run unit tests for actions, prompt/parser, K=2 visual memory, early-stop guard, and metrics
python3 -m unittest discover -s tests -v

# 2. Validate sample episode schema and AgriFly-Agent prompt formatting
python3 evaluation/verify_sample_episodes.py

# 3. Reproduce 50-episode dual-rater audit stats (94.0% executability, Gwet's AC1 = 0.936, 27.1 mean words)
python3 evaluation/verify_audit_stats.py

# 4. Reproduce & cross-check paper Tables 6, 8, 9, threshold grid, counterfactuals, and 72-scene diagnostics
python3 evaluation/reproduce_paper_tables.py
```

## Benchmark Overview

| Split | Episodes | Keyframes | Scenes | Role |
| :--- | ---: | ---: | ---: | :--- |
| `train` | 1,137 | 28,322 | 38 | Model training |
| `val_seen` | 297 | 7,096 | 38 | Checkpoint selection (shared training scenes) |
| `val_unseen` | 465 | 12,041 | 11 | Unseen-scene analysis |
| `test_unseen` | 465 | 12,050 | 11 | Primary held-out scene evaluation |
| `unseen_crop` | 469 | 12,135 | 11 | Crop-variation generalization |
| `unseen_layout` | 167 | 5,271 | 1 | Large-field layout stress test |
| **Total** | **3,000** | **76,915** | **72 unique** | |

## Evaluation Tracks

All closed-loop experiments strictly separate two tracks:
1. **`Onboard-only` (standard protocol)**: Policy receives only the language instruction, current onboard RGB image (`640 × 360`, `90°` HFOV), low-level flight state (altitude, heading, gimbal attitude), and previous action (plus optional compact visual memory).
2. **`+Terminal` (privileged stopping track)**: Adds structured scene inventory and simulator-provided UAV pose solely for endpoint grounding and `STOP` triggering within a `20 m` horizontal radius (subject to the 12-decision early-stop guard).

## License

Code, schemas, and audit records in this repository are released under the MIT License. See `LICENSE` for details.
