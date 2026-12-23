# AgriFlyNav

Official repository for **AgriFlyNav: A vision-and-language navigation benchmark for agricultural UAVs**.

This review-stage release provides the core protocol and evaluation package, configuration schemas, 10 representative `test_unseen` sample episodes, 50-episode dual-rater instruction audit records and operator instructions, and verification scripts over the closed-loop result summaries. Large simulation assets, the full 3,000-episode dataset, and model checkpoints will be released here upon acceptance.

## Verification

Requires Python 3.9+ (standard library only):

```bash
python3 -m unittest discover -s tests -v
python3 evaluation/verify_sample_episodes.py
python3 evaluation/verify_audit_stats.py
python3 evaluation/reproduce_paper_tables.py
```

## Contents

- `agriflynav/` — 7-action interface, prompt/parser, `K=2` visual memory, terminal-stopping rules, and metrics.
- `configs/` — action-space protocol, QLoRA training settings, and dataset split manifest.
- `data_samples/` — episode/segmentation schemas and 10 sample `test_unseen` episodes.
- `audit/` — 50-episode dual-rater audit rubric, ratings, agreement summary, and operator instructions.
- `results_summary/` — closed-loop experiment, ablation, threshold-sensitivity, and diagnostic summaries.
- `evaluation/` & `tests/` — verification scripts and unit tests.

## License

MIT License (see [LICENSE](LICENSE)).
