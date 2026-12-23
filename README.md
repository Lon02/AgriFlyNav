# AgriFlyNav

Official repository for **AgriFlyNav: A vision-and-language navigation benchmark for agricultural UAVs**  
*Rui Ming, Qinglong Rao, Yuanzhen Ou, Cancan Song, Rui Jiang\*, Qiang Lu, Haibo Luo, Zhiyan Zhou\**  
*Under revision at Smart Agricultural Technology*

## Overview

**AgriFlyNav** is a closed-loop benchmark for language-guided unmanned aerial vehicle (UAV) navigation in agricultural environments, built with Unreal Engine 5 and AirSim. It comprises **3,000 episodes** (76,915 reference keyframes) across **72 simulated farms** and five agricultural task types—crop inspection, anomaly localization, facility navigation, landmark navigation, and long-horizon navigation—organized into seen and held-out scene, crop, and layout splits. Beyond route fidelity and horizontal arrival, the benchmark evaluates mask-based terminal target visibility and centering to distinguish arriving near a target from obtaining a well-framed inspection view.

This review-stage release provides the clean core Python package, protocol and training configurations, episode and segmentation schemas, representative `test_unseen` sample episodes, the 50-episode dual-rater instruction audit records and non-templated operator instructions, and verification scripts over the closed-loop experiment summaries. Large UE5 simulation assets, the full 3,000-episode dataset, and trained model checkpoints will be released through this repository upon acceptance.

## Quick Verification

All checks run with **Python 3.9+ (standard library only)** and require no external downloads:

```bash
python3 -m unittest discover -s tests -v     # Core unit tests (actions, memory, stopping, metrics, statistics)
python3 evaluation/verify_sample_episodes.py # Validate 10 sample test_unseen episodes and prompt formatting
python3 evaluation/verify_audit_stats.py     # Reproduce 50-episode dual-rater audit and operator-instruction stats
python3 evaluation/reproduce_paper_tables.py # Cross-check Table 6, Table 8, Table 9, counterfactuals, and diagnostics
```

## Benchmark Summary

### Splits and Evaluation Roles

| Split | Episodes | Keyframes | Scenes | Role |
| :--- | ---: | ---: | ---: | :--- |
| `train` | 1,137 | 28,322 | 38 | Model training |
| `val_seen` | 297 | 7,096 | 38 | Checkpoint selection |
| `val_unseen` | 465 | 12,041 | 11 | Unseen-scene analysis |
| `test_unseen` | 465 | 12,050 | 11 | Primary held-out evaluation |
| `unseen_crop` | 469 | 12,135 | 11 | Crop-variation evaluation |
| `unseen_layout` | 167 | 5,271 | 1 | Single-scene exploratory evaluation |
| **Total** | **3,000** | **76,915** | **72 unique** | |

### Action Interface and Evaluation Tracks

- **Action space (7 discrete actions):** `FORWARD` (2 m), `TURN_LEFT` / `TURN_RIGHT` (15°), `ASCEND` / `DESCEND` (1 m within `[2, 30]` m), `LOOK_DOWN` (15° gimbal pitch), and `STOP` (macro-actions capped at 10 atomic steps; execution-side early-stop guard converts `STOP` requests during the first 12 decisions to `FORWARD`).
- **`Onboard-only` (standard track):** Policy receives only the natural-language instruction, current onboard RGB (`640 × 360`), low-level flight state (altitude, heading, gimbal attitude), previous action, and optional visual memory (`K = 2`).
- **`+Terminal` (privileged stopping track):** Retains the same learned flight policy and adds structured scene inventory and simulator UAV pose strictly for endpoint grounding and `STOP` overrides within a 20 m horizontal radius of the selected candidate's inventory position.

## Headline Results (`test_unseen`, N = 465)

Unified closed-loop comparison on the primary held-out split (`Linux UE5–AirSim`, RTX 3090 `bfloat16`; corresponding to Manuscript **Table 6**):

| Track & Method | NE (m) ↓ | SR [95% CI] (%) ↑ | OSR (%) ↑ | nDTW (%) ↑ | Vis (%) ↑ | V&C (%) ↑ | SR∧Vis (%) ↑ | Coll. (%) ↓ | Lat. (ms) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Onboard-only* — Qwen2.5-VL-3B (ZS) | 455.70 | 0.00 [0.00, 0.82] | 3.23 | 0.59 | 16.13 | 0.43 | 0.00 | 0.43 | 1081 |
| *Onboard-only* — Qwen3-VL-8B (ZS) | 600.51 | 0.00 [0.00, 0.82] | 12.47 | 0.61 | 1.94 | 0.00 | 0.00 | 1.29 | 872 |
| *Onboard-only* — OpenFly-Agent-7B (ZS) | 490.94 | 0.00 [0.00, 0.82] | 0.22 | 0.46 | 22.15 | 0.00 | 0.00 | 0.22 | 1272 |
| *Onboard-only* — AgriFly-Agent | 403.04 | 0.00 [0.00, 0.82] | 3.87 | 2.02 | 1.72 | 0.00 | 0.00 | 0.22 | 984 |
| *+Terminal* — AgriFly-Agent | 398.13 | 1.72 [0.87, 3.36] | 4.95 | 2.52 | 5.16 | 0.22 | 1.08 | 0.43 | 847 |

*Notes:* `ZS` denotes zero-shot evaluation; brackets report 95% Wilson confidence intervals. Run `python3 evaluation/reproduce_paper_tables.py` to inspect visual-memory and instruction ablations (Table 8), multi-split results and threshold sensitivity (Table 9), fixed-path stopping counterfactuals, and 72-scene entity multiplicity statistics.

## Repository Contents and Release Plan

| Resource | Status | Location | Description |
| :--- | :--- | :--- | :--- |
| Core Python package | **Public now** | `agriflynav/` | 7-action interface (`actions.py`), prompt parser, `K=2` FIFO visual memory, candidate scoring & stopping guard (`agent_core.py`), navigation/view metrics & statistical tests (`metrics.py`) |
| Protocol & split configs | **Public now** | `configs/` | Action-space, evaluation protocol, QLoRA training settings, and split manifest JSONs |
| Schemas & episode samples | **Public now** | `data_samples/` | Episode/segmentation schema documentation and 10 representative `test_unseen` sample episodes (2 per task) |
| Human audit & rewrites | **Public now** | `audit/` | Dual-rater audit rubric, Rater A/B ratings on 50 stratified `test_unseen` episodes, agreement JSON, and 50 non-templated operator instructions |
| Result summaries & checks | **Public now** | `results_summary/`, `evaluation/`, `tests/` | Verified closed-loop experiment JSONs, table/audit verification scripts, and unit tests |
| Full dataset, UE5 assets & weights | **Upon acceptance** | Linked here | Large UE5 simulation environments, full 3,000-episode multimodal dataset, and trained model checkpoints |

## Citation

If you find this benchmark or evaluation protocol useful, please cite:

```bibtex
@article{ming2026agriflynav,
  title   = {AgriFlyNav: A vision-and-language navigation benchmark for agricultural UAVs},
  author  = {Ming, Rui and Rao, Qinglong and Ou, Yuanzhen and Song, Cancan and Jiang, Rui and Lu, Qiang and Luo, Haibo and Zhou, Zhiyan},
  journal = {Smart Agricultural Technology},
  year    = {2026},
  note    = {Under revision}
}
```

## License

Released under the [MIT License](LICENSE).
