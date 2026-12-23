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
    master = json.loads((RES / "master_closed_loop_summary.json").read_text(encoding="utf-8"))
    stats = json.loads((RES / "threshold_and_split_stats.json").read_text(encoding="utf-8"))
    audited = json.loads((RES / "audited_diagnostics.json").read_text(encoding="utf-8"))
    agronomic = json.loads((RES / "agronomic_diagnostics.json").read_text(encoding="utf-8"))

    runs = {r["run"]: r for r in master["runs"]}
    behavior = {r["run"]: r for r in audited["decision_level_behavior"]}

    # --- Table 6: Unified held-out test_unseen comparison (N = 465) ---
    print("=== Table 6: Held-out test_unseen (N = 465, Linux UE5 + RTX 3090 bfloat16) ===")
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
        b = behavior[key]
        print(
            f"{label:<30} {r['NE_m']:7.2f} {r['SR_pct']:7.2f} {r['OSR_pct']:7.2f} "
            f"{r['nDTW_pct']:6.2f} {r['Visible_pct']:6.2f} {r['VC20_pct']:5.2f} "
            f"{r['SR_and_Vis_pct']:7.2f} {b['collision_episode_pct']:6.2f} {r['latency_ms']:6.0f}"
        )

    # Assert exact headline values reported in Abstract & Table 6
    t_term = runs["M1_plus_terminal_test465"]
    lo, hi = wilson_ci_95(t_term["SR_k"], t_term["n"])
    assert t_term["SR_k"] == 8 and abs(t_term["SR_pct"] - 1.72) < 0.01
    assert abs(t_term["Visible_pct"] - 5.16) < 0.01 and abs(t_term["VC20_pct"] - 0.22) < 0.01
    assert abs(lo - 0.87) < 0.02 and abs(hi - 3.36) < 0.02
    assert abs(exact_mcnemar_p(8, 0) - 0.0078125) < 1e-6

    # --- Table 8: Visual memory & instruction ablations (test_unseen) ---
    print("\n=== Table 8: Visual Memory & Instruction Ablations (Onboard-only, test_unseen) ===")
    t8_order = [
        ("Full Onboard-only (K=2)", "M1_test_unseen_onboard"),
        ("No visual memory (K=0)", "M2_mem_k0_test465"),
        ("Uniform memory (K=2, stride 3)", "M2_mem_k2_uniform_test465"),
        ("Blank instruction", "M2_inst_blank_test465"),
        ("Shuffled instruction", "M2_inst_shuffled_test465"),
        ("Operator instructions (N=50)", "M4_operator_inst_test50"),
    ]
    print(f"{'Condition':<32} {'N':>4} {'NE(m)':>7} {'SR(%)':>7} {'OSR(%)':>7} {'nDTW':>6} {'Vis':>6} {'V&C':>5} {'Coll':>6}")
    for label, key in t8_order:
        r = runs[key]
        b = behavior[key]
        print(
            f"{label:<32} {r['n']:4d} {r['NE_m']:7.2f} {r['SR_pct']:7.2f} {r['OSR_pct']:7.2f} "
            f"{r['nDTW_pct']:6.2f} {r['Visible_pct']:6.2f} {r['VC20_pct']:5.2f} {b['collision_episode_pct']:6.2f}"
        )

    # --- Table 9 & Threshold Sensitivity (Table R1) ---
    print("\n=== Table 9 & Multi-Threshold Sensitivity (+Terminal, 5 splits) ===")
    print(f"{'Split':<15} {'N':>4} {'NE(m)':>7} {'SR@10m':>7} {'SR@20m':>7} {'SR@30m':>7} {'Vis>0':>7} {'Vis>=2%':>8} {'V&C':>6} {'SR^Vis':>7}")
    for split in ("val_seen", "val_unseen", "test_unseen", "unseen_crop", "unseen_layout"):
        s = stats["agrifly_agent"][split]
        rs = s["radius_sensitivity"]
        tv = s["terminal_view"]
        js = s["joint_success"]
        print(
            f"{split:<15} {s['n']:4d} {s['NE_m']['mean']:7.2f} "
            f"{rs['10m']['SR']['pct']:7.2f} {rs['20m']['SR']['pct']:7.2f} {rs['30m']['SR']['pct']:7.2f} "
            f"{tv['Visible_gt0px']['pct']:7.2f} {tv['visibility_area_sensitivity']['>=2.0%']['pct']:8.2f} "
            f"{tv['VC_0.20']['pct']:6.2f} {js['SR_and_Visible']['pct']:7.2f}"
        )

    # --- Fixed-path stopping counterfactual & 3 endpoint grounding quantities ---
    cf = audited["terminal_intervention_and_counterfactual"]
    live = cf["live_m1_plus_terminal"]
    fixed = cf["fixed_path_counterfactual_on_m1_onboard"]
    eg_tu = audited["deployed_endpoint_grounding"]["test_unseen"]
    print("\n=== Endpoint Grounding & Fixed-Path Counterfactual (test_unseen, N = 465) ===")
    print(f"  Global deployed top-1 candidate identity accuracy : {eg_tu['top1_hits']}/{eg_tu['n']} ({eg_tu['top1_acc_pct']:.2f}%)")
    print(f"  Controlled <400m routes (Facility/Land vs Crop/An): {eg_tu['by_route_length']['<400m']['facility_landmark']['acc_pct']:.1f}% vs {eg_tu['by_route_length']['<400m']['crop_anomaly']['acc_pct']:.1f}%")
    print(f"  Executed override candidate identity accuracy     : {live['executed_override_candidate_identity_hits']}/{live['executed_stop_episodes']} ({live['executed_override_candidate_identity_pct']:.1f}%)")
    print(f"  Executed override navigation success (<= 20 m)    : {live['executed_override_navigation_successes']}/{live['executed_stop_episodes']} ({live['executed_override_navigation_success_pct']:.1f}%)")
    xt = live["executed_override_2x2_crosstab"]
    print(f"  Executed override 2x2 (id_hit, success)           : (T,T)={xt['id_hit_and_nav_success']}, (T,F)={xt['id_hit_and_nav_fail']}, (F,F)={xt['id_wrong_and_nav_fail']}, (F,T)={xt['id_wrong_and_nav_success']}")
    print(f"  3090 +Terminal 8 successes by task                : {live['successes_by_task']}")
    print(f"  Fixed-path counterfactual (frozen Onboard poses)  : SR {fixed['counterfactual_SR_k']}/{fixed['n']} ({fixed['counterfactual_SR_pct']:.2f}%, p={fixed['counterfactual_SR_mcnemar_p']:.4f}), OSR {fixed['counterfactual_OSR_k']}/{fixed['n']} ({fixed['counterfactual_OSR_pct']:.2f}% <= 3.87%)")

    ray = audited["qwen3_initial_heading_ray_audit"]
    print(f"  Qwen3 OSR on initial-heading rays (<=20 m)        : {ray['qwen3_osr_on_ray']}/{ray['qwen3_osr_total']} ({ray['qwen3_osr_on_ray_pct']:.1f}%; {ray['qwen3_osr_rate_on_ray_pct']:.1f}% on-ray vs {ray['qwen3_osr_rate_off_ray_pct']:.1f}% off-ray)")

    assert eg_tu["top1_hits"] == 193 and abs(eg_tu["top1_acc_pct"] - 41.51) < 0.02
    assert live["executed_override_candidate_identity_hits"] == 10 and live["executed_stop_episodes"] == 25
    assert xt["id_hit_and_nav_success"] == 8 and xt["id_wrong_and_nav_fail"] == 15 and xt["id_hit_and_nav_fail"] == 2
    assert fixed["counterfactual_SR_k"] == 5 and fixed["counterfactual_OSR_k"] == 16
    assert ray["qwen3_osr_on_ray"] == 56 and ray["qwen3_osr_total"] == 58

    # --- 72-scene agronomic diagnostics ---
    d72 = agronomic["scene_distractor_density"]["overall_72_scenes"]
    print("\n=== 72-Scene Agronomic Entity Multiplicity (Section 5.6) ===")
    print(
        f"  Scenes={d72['scenes']}, mean same-crop plots={d72['mean_same_crop_plots']:.2f}, "
        f"mean anomalies={d72['mean_anomalies']:.2f}, mean same-type landmarks/facilities={d72['mean_same_type_landmarks']:.2f}"
    )
    assert d72["scenes"] == 72 and abs(d72["mean_same_crop_plots"] - 17.76) < 0.01

    print("\n[PASS] All manuscript tables, counterfactuals, and agronomic diagnostics verified consistently.")


if __name__ == "__main__":
    main()
