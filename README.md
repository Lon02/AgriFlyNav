# AgriFlyNav

Official repository for **AgriFlyNav: A vision-and-language navigation benchmark for agricultural UAVs**.

## Contents

- `agriflynav/` — 7-action interface, prompt/parser, `K=2` visual memory, terminal-stopping rules, and evaluation metrics.
- `configs/` — action-space protocol, QLoRA training settings, and dataset split manifest.
- `data_samples/` — episode/segmentation schemas and 10 representative `test_unseen` sample episodes.
- `audit/` — 50-episode dual-rater instruction audit rubric, ratings, agreement summary, and operator instructions.
- `results_summary/` — closed-loop experiment, ablation, threshold-sensitivity, and diagnostic summaries.
- `evaluation/` & `tests/` — verification scripts and unit tests.
