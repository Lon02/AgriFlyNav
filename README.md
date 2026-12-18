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
| `unseen_layout` | 167 | 5,271 | 1 | Large-field stress test |
| **Total** | **3,000** | **76,915** | **72 unique** | |

## Evaluation Tracks

- **`Onboard-only`**: Language instruction, current onboard RGB (`640 × 360`), low-level flight state, previous action, and optional visual memory (`K = 2`).
- **`+Terminal`**: Adds scene inventory and simulator UAV pose strictly for endpoint grounding and `STOP` triggering within `20 m` (with a 12-decision early-stop guard).

## Full Asset Release

The full UE5–AirSim packaged scenes, 76,915-frame dataset archive, and fine-tuned checkpoints will be hosted on Hugging Face / Zenodo and linked here upon manuscript acceptance.

## License

Released under the [MIT License](LICENSE).
