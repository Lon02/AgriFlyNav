# AgriFlyNav

Official repository for **AgriFlyNav: A vision-and-language navigation benchmark for agricultural UAVs**  
*Rui Ming, Qinglong Rao, Yuanzhen Ou, Cancan Song, Rui Jiang\*, Qiang Lu, Haibo Luo, Zhiyan Zhou\**  
*Submitted to Smart Agricultural Technology*

---

## Repository Structure

| Directory | Contents |
| :--- | :--- |
| `agriflynav/` | Core Python package: 7-action interface (`actions.py`), prompt, visual memory & stopping logic (`agent_core.py`), and evaluation metrics (`metrics.py`) |
| `configs/` | Action-space, evaluation protocol, QLoRA training settings, and split manifest JSONs |
| `data_samples/` | Episode/segmentation schema and 10 sample `test_unseen` episodes (2 per task) |
| `audit/` | 50-episode dual-rater human audit rubric, Rater A/B ratings, agreement summary, and operator-written instructions |
| `results_summary/` | Verified JSON summaries for closed-loop experiments, threshold sensitivity, counterfactuals, and scene diagnostics |
| `evaluation/` & `tests/` | Verification scripts, paper-table reproduction script, and unit tests |

## Quick Start

Requires Python 3.9+ (standard library only):

```bash
python3 -m unittest discover -s tests -v     # Unit tests for actions, agent logic, and metrics
python3 evaluation/verify_sample_episodes.py # Validate sample episode schema and prompts
python3 evaluation/verify_audit_stats.py     # Reproduce 50-episode dual-rater audit statistics
python3 evaluation/reproduce_paper_tables.py # Cross-check main paper tables and diagnostics
```

## Benchmark Splits

| Split | Episodes | Keyframes | Scenes | Role |
| :--- | ---: | ---: | ---: | :--- |
| `train` | 1,137 | 28,322 | 38 | Model training |
| `val_seen` | 297 | 7,096 | 38 | Checkpoint selection |
| `val_unseen` | 465 | 12,041 | 11 | Unseen-scene analysis |
| `test_unseen` | 465 | 12,050 | 11 | Primary held-out evaluation |
| `unseen_crop` | 469 | 12,135 | 11 | Crop-variation evaluation |
| `unseen_layout` | 167 | 5,271 | 1 | Single-scene exploratory evaluation |
| **Total** | **3,000** | **76,915** | **72 unique** | |

## Evaluation Tracks

- **`Onboard-only`**: Language instruction, current onboard RGB (`640 × 360`), low-level flight state, previous action, and optional visual memory (`K = 2`).
- **`+Terminal`**: Adds structured scene inventory and simulator UAV pose strictly for endpoint grounding and `STOP` triggering within `20 m` of the selected candidate's derived goal position (with a 12-decision early-stop guard).

## Release Scope (Review Stage vs. Post-Acceptance)

| Resource | Status | Location |
| :--- | :--- | :--- |
| Protocol specs, QLoRA configs, split manifest, and episode/segmentation schemas | **Public now** | `configs/`, `data_samples/` |
| Core Python package (`actions`, `agent_core` incl. candidate scoring, `metrics` incl. centered bootstrap) + unit tests | **Public now** | `agriflynav/`, `tests/` |
| 10 representative multi-task `test_unseen` episode samples | **Public now** | `data_samples/` |
| 50-episode dual-rater audit rubric, Rater A/B sheets, agreement JSON, and operator-written instructions | **Public now** | `audit/` |
| Full closed-loop result summaries, threshold grids, counterfactuals, and table-verification scripts | **Public now** | `results_summary/`, `evaluation/` |
| Large UE5 simulation assets, full 3,000-episode multimodal dataset, and trained model checkpoints | **Upon acceptance** | Linked from this repository |

## License

Released under the [MIT License](LICENSE).
