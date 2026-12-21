"""Reference metric and statistical implementations for AgriFlyNav.

Mathematically aligned with Section 3.4 of the manuscript and the closed-loop
evaluation scripts:
  - Navigation Error (NE): 2D horizontal Euclidean distance to reference goal.
  - Success Rate (SR, Eq. 1): accepted STOP within horizontal radius r = 20 m.
  - Oracle Success Rate (OSR): minimum horizontal distance along route <= r.
  - SPL: path-length-weighted navigation success (3D XYZ executed length).
  - nDTW (Eq. 2) and SDTW (Eq. 3): 3D XYZ dynamic time warping normalized by |R| * r.
  - Terminal Target Visibility (Vis), Visible-and-Centered (V&C, Eq. 4-5), and
    Mask area (%): evaluated on the target's instance-segmentation mask, using
    normalized [0, 1] x [0, 1] bounding-box center coordinates divided by
    sqrt(0.5^2 + 0.5^2), matching the exact production evaluation pipeline.
  - Joint metrics: SR & Vis and SR & V&C.
  - Statistical reliability: 95% Wilson score CI, exact two-sided McNemar test,
    Cohen's kappa, Gwet's AC1, and seeded paired bootstrap difference CI.
"""
from __future__ import annotations

import math
import random
from typing import Iterable, Sequence, Tuple

Point3D = Tuple[float, float, float]


def horizontal_distance(p1: Sequence[float], p2: Sequence[float]) -> float:
    """2D horizontal Euclidean distance in meters."""
    return math.hypot(float(p1[0]) - float(p2[0]), float(p1[1]) - float(p2[1]))


def euclidean_3d(p1: Sequence[float], p2: Sequence[float]) -> float:
    """3D Euclidean distance in meters (XYZ only, orientation excluded)."""
    return math.sqrt(
        (float(p1[0]) - float(p2[0])) ** 2
        + (float(p1[1]) - float(p2[1])) ** 2
        + (float(p1[2]) - float(p2[2])) ** 2
    )


def path_length_3d(poses: Sequence[Point3D]) -> float:
    """Total 3D path length in meters along a pose sequence."""
    return sum(
        euclidean_3d(poses[i - 1], poses[i]) for i in range(1, len(poses))
    )


def dynamic_time_warping_3d(
    predicted: Sequence[Point3D],
    reference: Sequence[Point3D],
) -> float:
    """Accumulated 3D XYZ dynamic-time-warping distance."""
    if not predicted or not reference:
        raise ValueError("DTW requires non-empty predicted and reference trajectories.")
    previous = [math.inf] * (len(reference) + 1)
    previous[0] = 0.0
    for pred_pose in predicted:
        current = [math.inf] * (len(reference) + 1)
        for j, ref_pose in enumerate(reference, start=1):
            cost = euclidean_3d(pred_pose, ref_pose)
            current[j] = cost + min(previous[j], current[j - 1], previous[j - 1])
        previous = current
    return previous[-1]


def compute_ndtw(
    ref_traj: Sequence[Point3D],
    exec_traj: Sequence[Point3D],
    radius_m: float = 20.0,
) -> float:
    """Normalized 3D Dynamic Time Warping score in [0, 1] (Eq. 2)."""
    if not ref_traj or not exec_traj:
        return 0.0
    dtw_dist = dynamic_time_warping_3d(exec_traj, ref_traj)
    denom = max(radius_m * len(ref_traj), 1e-9)
    return math.exp(-dtw_dist / denom)


def compute_normalized_center_offset_from_bbox(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    image_width: int = 640,
    image_height: int = 360,
) -> float:
    """Compute normalized bounding-box center offset in [0, 1] (Eq. 4).

    Matches the exact evaluation pipeline:
      bbox_center_x = ((xmin + xmax) / 2) / max(W - 1, 1)
      bbox_center_y = ((ymin + ymax) / 2) / max(H - 1, 1)
      offset_norm   = sqrt((cx - 0.5)^2 + (cy - 0.5)^2) / sqrt(0.5^2 + 0.5^2)
    """
    cx_norm = ((float(xmin) + float(xmax)) / 2.0) / max(image_width - 1, 1)
    cy_norm = ((float(ymin) + float(ymax)) / 2.0) / max(image_height - 1, 1)
    return math.hypot(cx_norm - 0.5, cy_norm - 0.5) / math.hypot(0.5, 0.5)


def compute_terminal_view_metrics(
    target_mask_pixels: int,
    image_shape_hw: Tuple[int, int] = (360, 640),
    target_bbox_xyxy: Sequence[float] | None = None,
    center_threshold: float = 0.20,
    min_mask_area_pct: float = 0.0,
) -> dict[str, float | int | None]:
    """Compute Visible, V&C, Mask_pct, and normalized center offset for one frame."""
    h, w = image_shape_hw
    total_px = float(h * w)
    mask_pct = (100.0 * target_mask_pixels / total_px) if target_mask_pixels > 0 else 0.0
    visible = int(
        target_mask_pixels > 0
        and (mask_pct >= min_mask_area_pct if min_mask_area_pct > 0.0 else True)
    )

    center_offset_norm: float | None = None
    centered = 0
    if visible and target_bbox_xyxy is not None:
        xmin, ymin, xmax, ymax = target_bbox_xyxy
        center_offset_norm = compute_normalized_center_offset_from_bbox(
            xmin, ymin, xmax, ymax, image_width=w, image_height=h
        )
        centered = int(center_offset_norm <= center_threshold)

    return {
        "Visible": visible,
        "V&C": visible * centered,
        "Mask_pct": mask_pct,
        "center_offset_norm": center_offset_norm,
    }


def compute_episode_metrics(
    exec_traj: Sequence[Point3D],
    ref_traj: Sequence[Point3D],
    goal_xy: Sequence[float],
    stopped_by_model: bool,
    shortest_path_m: float,
    target_mask_pixels: int,
    image_shape_hw: Tuple[int, int] = (360, 640),
    target_bbox_xyxy: Sequence[float] | None = None,
    radius_m: float = 20.0,
    center_threshold: float = 0.20,
    min_mask_area_pct: float = 0.0,
) -> dict[str, float | int | None]:
    """Compute full goal-completion, route-following, and terminal-view metrics."""
    if not exec_traj:
        raise ValueError("exec_traj must contain at least one pose.")

    dists_xy = [horizontal_distance(p, goal_xy) for p in exec_traj]
    ne = dists_xy[-1]
    min_ne = min(dists_xy)
    sr = int(bool(stopped_by_model) and ne <= radius_m)
    osr = int(min_ne <= radius_m)

    actual_len = path_length_3d(exec_traj)
    spl = sr * (float(shortest_path_m) / max(float(shortest_path_m), actual_len, 1e-9))

    ndtw = compute_ndtw(ref_traj, exec_traj, radius_m=radius_m)
    sdtw = sr * ndtw

    tv = compute_terminal_view_metrics(
        target_mask_pixels=target_mask_pixels,
        image_shape_hw=image_shape_hw,
        target_bbox_xyxy=target_bbox_xyxy,
        center_threshold=center_threshold,
        min_mask_area_pct=min_mask_area_pct,
    )
    visible = int(tv["Visible"])
    vc = int(tv["V&C"])

    return {
        "NE_m": ne,
        "MinNE_m": min_ne,
        "SR": sr,
        "OSR": osr,
        "SPL": spl,
        "nDTW": ndtw,
        "SDTW": sdtw,
        "Visible": visible,
        "V&C": vc,
        "Mask_pct": tv["Mask_pct"],
        "center_offset_norm": tv["center_offset_norm"],
        "SR_and_Vis": sr * visible,
        "SR_and_VC": sr * vc,
    }


def wilson_ci_95(k: int, n: int) -> Tuple[float, float]:
    """95% Wilson score confidence interval (returned in percent [0, 100])."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half) * 100.0, min(1.0, center + half) * 100.0)


def exact_mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar test p-value from discordant pair counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def cohen_kappa(a: Iterable[int], b: Iterable[int]) -> float:
    """Cohen's kappa for two binary rater sequences."""
    pairs = list(zip(a, b))
    n = len(pairs)
    if n == 0:
        return 0.0
    po = sum(1 for x, y in pairs if x == y) / n
    pa1 = sum(x for x, _ in pairs) / n
    pb1 = sum(y for _, y in pairs) / n
    pe = pa1 * pb1 + (1.0 - pa1) * (1.0 - pb1)
    return 0.0 if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)


def gwet_ac1(a: Iterable[int], b: Iterable[int]) -> Tuple[float, float]:
    """Return (percent_agreement, Gwet's AC1) for two binary rater sequences."""
    pairs = list(zip(a, b))
    n = len(pairs)
    if n == 0:
        return (0.0, 0.0)
    po = sum(1 for x, y in pairs if x == y) / n
    p1 = sum(x + y for x, y in pairs) / (2.0 * n)
    pe = 2.0 * p1 * (1.0 - p1)
    ac1 = 1.0 if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)
    return (po * 100.0, ac1)


def paired_bootstrap_diff_ci(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    n_resamples: int = 10000,
    seed: int = 20261217,
) -> dict[str, float]:
    """Paired bootstrap mean difference (A - B), 95% CI, and centered two-sided p-value.

    Matches the manuscript statistical pipeline (`n_resamples=10000`, centered null
    `|mean(centered*)| >= |mean(diffs)|` with `(k + 1) / (n_resamples + 1)`
    Monte Carlo smoothing, giving minimum p = 1 / 10001 ~= 0.0001).
    """
    if len(values_a) != len(values_b) or not values_a:
        raise ValueError("values_a and values_b must be non-empty and equal length.")
    diffs = [float(a) - float(b) for a, b in zip(values_a, values_b)]
    n = len(diffs)
    observed = sum(diffs) / n
    centered = [d - observed for d in diffs]
    abs_obs = abs(observed)
    rng = random.Random(seed)
    raw_means: list[float] = []
    extreme = 0
    for _ in range(n_resamples):
        raw_sum = 0.0
        cent_sum = 0.0
        for _ in range(n):
            idx = rng.randrange(n)
            raw_sum += diffs[idx]
            cent_sum += centered[idx]
        raw_means.append(raw_sum / n)
        if abs(cent_sum / n) >= abs_obs:
            extreme += 1
    raw_means.sort()
    ci_lo = raw_means[int(0.025 * (n_resamples - 1))]
    ci_hi = raw_means[int(0.975 * (n_resamples - 1))]
    p_value = 1.0 if abs_obs < 1e-15 else (extreme + 1) / (n_resamples + 1)
    return {
        "mean_diff": observed,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "p_value": p_value,
    }
