#!/usr/bin/env python3
"""Reproduce dual-rater human instruction audit statistics from audit/ records."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agriflynav.metrics import cohen_kappa, gwet_ac1

AUDIT_DIR = ROOT / "audit"
CRITERIA = [
    ("executable", "raterA_executable_01", "raterB_executable_01"),
    ("target_identifiable", "raterA_target_identifiable_01", "raterB_target_identifiable_01"),
    ("endpoint_clear", "raterA_endpoint_clear_01", "raterB_endpoint_clear_01"),
    ("unambiguous", "raterA_unambiguous_01", "raterB_unambiguous_01"),
]


def load_csv(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig") as f:
        return {r["episode_id"]: r for r in csv.DictReader(f)}


def main() -> None:
    ra = load_csv(AUDIT_DIR / "m4_audit_raterA.csv")
    rb = load_csv(AUDIT_DIR / "m4_audit_raterB.csv")
    ref_summary = json.loads(
        (AUDIT_DIR / "m4_human_kappa_summary.json").read_text(encoding="utf-8")
    )

    ids = sorted(set(ra) & set(rb))
    scenes = sorted({ra[i]["scene_id"] for i in ids})
    assert len(ids) == 50, f"Expected 50 paired episodes, got {len(ids)}"
    assert len(scenes) == 11, f"Expected all 11 held-out scenes, got {len(scenes)}"

    print(f"Dual-rater audit episodes: {len(ids)} spanning {len(scenes)} unique test_unseen scenes")
    print(f"{'Criterion':<22} {'Agree (%)':>10} {'Gwet AC1':>10} {'Kappa':>8} {'Rater A (%)':>12} {'Rater B (%)':>12}")
    print("-" * 80)
    for name, ca, cb in CRITERIA:
        va = [int(ra[i][ca]) for i in ids]
        vb = [int(rb[i][cb]) for i in ids]
        agree, ac1 = gwet_ac1(va, vb)
        kappa = cohen_kappa(va, vb)
        print(
            f"{name:<22} {agree:10.1f} {ac1:10.3f} {kappa:8.3f} "
            f"{100.0 * sum(va) / len(va):12.1f} {100.0 * sum(vb) / len(vb):12.1f}"
        )
        # Verify exact match against saved summary JSON
        expected = ref_summary["criteria"][name]
        assert abs(agree - expected["agreement_pct"]) < 0.05, (name, agree, expected)
        assert abs(ac1 - expected["gwet_ac1"]) < 0.001, (name, ac1, expected)
        assert abs(kappa - expected["kappa"]) < 0.001, (name, kappa, expected)

    # Verify non-templated operator instruction count, ID alignment, and mean word length
    op = json.loads(
        (AUDIT_DIR / "m4_operator_instructions.json").read_text(encoding="utf-8")
    )
    assert isinstance(op, dict) and set(op.keys()) == set(ids), "Operator IDs mismatch audit CSVs"
    texts = [str(op[ep_id]) for ep_id in ids]
    lens = [len(t.split()) for t in texts]
    mean_len = sum(lens) / len(lens)
    assert abs(mean_len - 27.1) < 0.1, f"Unexpected mean operator length: {mean_len:.2f}"
    assert all(";" not in t and "stop with it centered in view" not in t.lower() for t in texts)
    print(f"\n[PASS] Operator instructions: N={len(texts)}, mean length={mean_len:.1f} words, 0 semicolons, 0 fixed closing clauses.")


if __name__ == "__main__":
    main()
