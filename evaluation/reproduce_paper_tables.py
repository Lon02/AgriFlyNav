#!/usr/bin/env python3
"""Reproduce and cross-check main paper tables and diagnostics from results_summary/."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agriflynav.metrics import exact_mcnemar_p, wilson_ci_95

RES = ROOT / "results_summary"


def main() -> None:
    master = json.loads((RES / "unified_nf4_master_stats.json").read_text(encoding="utf-8"))
    agronomic = json.loads((RES / "agronomic_diagnostics.json").read_text(encoding="utf-8"))

    runs = master["summaries"]
    paired = master["paired_tests"]
    term_audit = master["terminal_audit"]
    grounding = master["deployed_grounding"]
    tasks = master["task_tables"]

    # --- Table 6: Unified held-out test_unseen comparison (N = 465) ---
    print("=== Table 6: Held-out test_unseen (N = 465, unified RTX 3090 UE5-AirSim) ===")
    t6_order = [
        ("Qwen2.5-VL-3B (ZS)", "M3_qwen25vl3b_zeroshot_test465"),
        ("Qwen3-VL-8B (ZS)", "M3_qwen3vl8b_zeroshot_test465"),
        ("OpenFly-Agent-7B (ZS)", "M3_openfly7b_zeroshot_test465"),
        ("AgriFly-Agent (Onboard-only)", "M1_test_unseen_onboard"),
        ("AgriFly-Agent (+Terminal)", "M1_plus_terminal_test465"),
    ]
    print(f"{'Method':<30} {'NE(m)':>7} {'SR(%)':>7} {'OSR(%)':>7} {'nDTW':>6} {'Vis':>6} {'V&C':>5} {'SR^Vis':>7} {'Coll':>6} {'Lat':>6}")
    for label, key in t6_order:
        r = runs[key]
        print(
            f"{label:<30} {r['NE_m']:7.2f} {r['SR_pct']:7.2f} {r['OSR_pct']:7.2f} "
            f"{r['nDTW_pct']:6.2f} {r['Vis_pct']:6.2f} {r['VC20_pct']:5.2f} "
            f"{r['SR_and_Vis_pct']:7.2f} {r['Coll_pct']:6.2f} {r['Lat_ms']:6.0f}"
        )

    # Assert exact headline values reported in Abstract & Table 6
    t_term = runs["M1_plus_terminal_test465"]
    lo, hi = wilson_ci_95(t_term["SR_k"], t_term["n"])
    assert t_term["SR_k"] == 15 and abs(t_term["SR_pct"] - 3.23) < 0.01
    assert abs(t_term["Vis_pct"] - 9.46) < 0.01 and abs(t_term["VC20_pct"] - 0.22) < 0.01
    assert abs(t_term["SR_and_Vis_pct"] - 1.72) < 0.01
    assert abs(lo - 1.96) < 0.02 and abs(hi - 5.25) < 0.02
    assert abs(exact_mcnemar_p(15, 1) - 0.0005188) < 1e-5

    # --- Table 7: Seen validation Onboard-only vs +Terminal (N = 297) ---
    print("\n=== Table 7: Seen validation (val_seen, N = 297) ===")
    for label, key in [("Onboard-only", "M1_val_seen_onboard"), ("+Terminal", "M1_val_seen_plus_terminal")]:
        r = runs[key]
        print(
            f"  {label:<15}: NE={r['NE_m']:6.2f}m SR={r['SR_pct']:5.2f}% OSR={r['OSR_pct']:5.2f}% "
            f"nDTW={r['nDTW_pct']:5.2f}% Vis={r['Vis_pct']:5.2f}% V&C={r['VC20_pct']:4.2f}% Mask={r['Mask_overall_pct']:.3f}%"
        )

    # --- Table 8: Visual memory & instruction ablations (test_unseen) ---
    print("\n=== Table 8: Visual Memory & Instruction Ablations (Onboard-only, test_unseen) ===")
    t8_order = [
        ("Learned K=2 (default)", "M1_test_unseen_onboard"),
        ("No visual memory (K=0)", "M2_mem_k0_test465"),
        ("Uniform memory (K=2, stride 3)", "M2_mem_k2_uniform_test465"),
        ("Blank instruction", "M2_inst_blank_test465"),
        ("Shuffled instruction", "M2_inst_shuffled_test465"),
        ("Original instructions (N=50)", "M1_test_unseen_onboard_50slice"),
        ("Operator instructions (N=50)", "M4_operator_inst_test50"),
    ]
    print(f"{'Condition':<32} {'N':>4} {'NE(m)':>7} {'SR(%)':>7} {'OSR(%)':>7} {'nDTW':>6} {'Vis':>6} {'Coll':>6}")
    for label, key in t8_order:
        r = runs[key]
        print(
            f"{label:<32} {r['n']:4d} {r['NE_m']:7.2f} {r['SR_pct']:7.2f} {r['OSR_pct']:7.2f} "
            f"{r['nDTW_pct']:6.2f} {r['Vis_pct']:6.2f} {r['Coll_pct']:6.2f}"
        )

    # --- Table 9 & Multi-Threshold Sensitivity (+Terminal, 5 splits) ---
    print("\n=== Table 9 & Multi-Threshold Sensitivity (+Terminal, 5 splits) ===")
    print(f"{'Split':<15} {'N':>4} {'NE(m)':>7} {'SR@10m':>7} {'SR@20m':>7} {'SR@50m':>7} {'Vis>0':>7} {'Vis>=2%':>8} {'V&C':>6} {'SR^Vis':>7}")
    for split, rk in [
        ("val_seen", "M1_val_seen_plus_terminal"),
        ("val_unseen", "M1_val_unseen_plus_terminal"),
        ("test_unseen", "M1_plus_terminal_test465"),
        ("unseen_crop", "M1_unseen_crop_plus_terminal"),
        ("unseen_layout", "M1_unseen_layout_plus_terminal"),
    ]:
        r = runs[rk]
        rs = r["Radius_sensitivity"]
        va = r["Vis_area_sensitivity"]
        print(
            f"{split:<15} {r['n']:4d} {r['NE_m']:7.2f} "
            f"{rs['10m']['SR_pct']:7.2f} {rs['20m']['SR_pct']:7.2f} {rs['50m']['SR_pct']:7.2f} "
            f"{va['>0px']:7.2f} {va['>=2.0%']:8.2f} {r['VC20_pct']:6.2f} {r['SR_and_Vis_pct']:7.2f}"
        )

    # --- Table 10: Task-type concentration (test_unseen) ---
    tu_t = tasks["test_unseen"]
    fl_sr = tu_t["facility_navigation"]["SR_k"] + tu_t["landmark_navigation"]["SR_k"]
    assert fl_sr == 14 and t_term["SR_k"] == 15

    # --- Fixed-path stopping counterfactual & deployed endpoint grounding ---
    live = term_audit["live_test_unseen"]
    fixed = term_audit["fixed_path_cf"]
    eg_tu = grounding["test_unseen"]
    print("\n=== Endpoint Grounding & Fixed-Path Counterfactual (test_unseen, N = 465) ===")
    print(f"  Global deployed top-1 candidate identity accuracy : {eg_tu['hits']}/{eg_tu['n']} ({eg_tu['acc_pct']:.2f}%)")
    print(f"  Executed override candidate identity accuracy     : {live['exec_ov_hit_id']}/{live['exec_override_episodes']} ({100*live['exec_ov_hit_id']/live['exec_override_episodes']:.1f}%)")
    print(f"  Executed override navigation success (<= 20 m)    : {live['exec_ov_success']}/{live['exec_override_episodes']} ({100*live['exec_ov_success']/live['exec_override_episodes']:.1f}%)")
    print(f"  Fixed-path counterfactual (frozen Onboard poses)  : SR {fixed['cf_SR_k']}/{fixed['n']} ({fixed['cf_SR_pct']:.2f}%, p={fixed['cf_SR_mcnemar_p']:.4f}), OSR {fixed['cf_OSR_k']}/{fixed['n']} ({fixed['cf_OSR_pct']:.2f}% <= 7.31%)")

    assert eg_tu["hits"] == 193 and abs(eg_tu["acc_pct"] - 41.51) < 0.02
    assert live["exec_override_episodes"] == 39 and live["exec_ov_hit_id"] == 18 and live["exec_ov_success"] == 12
    assert fixed["cf_SR_k"] == 4 and fixed["cf_OSR_k"] == 32
    assert paired["M1_test_unseen_onboard__vs__M2_mem_k2_uniform_test465"]["NE_delta_m"] == -38.1
    assert paired["M1_test_unseen_onboard__vs__M2_inst_blank_test465"]["NE_delta_m"] == -57.87

    # --- 72-scene agronomic diagnostics ---
    d72 = agronomic["scene_distractor_density"]["overall_72_scenes"]
    print("\n=== 72-Scene Agronomic Entity Multiplicity (Section 5.6) ===")
    print(
        f"  Scenes={d72['scenes']}, mean same-crop plots={d72['mean_same_crop_plots']:.2f}, "
        f"mean anomalies={d72['mean_anomalies']:.2f}, mean same-type landmarks/facilities={d72['mean_same_type_landmarks']:.2f}"
    )
    assert d72["scenes"] == 72 and abs(d72["mean_same_crop_plots"] - 17.76) < 0.01

    print("\n[PASS] All unified RTX 3090 manuscript tables, counterfactuals, and agronomic diagnostics verified.")


if __name__ == "__main__":
    main()
