"""Evaluate Gaussian predictive-interval coverage from saved NIG moments.

The collector stores the predictive mean (gamma / 10) and the two variance
components in the training target scale.  Therefore this script evaluates

    mean = score
    variance = (aleatoric + epistemic) / 10**2

as a Gaussian approximation.  Exact NIG Student-t intervals require alpha,
which is not present in the existing scene files.
"""
import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from tqdm import tqdm


SUBSETS = ("all", "GT=0", "GT>0")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dirs", nargs="+", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--require_scenes_per_dir", type=int, default=None)
    parser.add_argument("--coll_logit_thresholds", type=float, nargs="+", default=(0.0, 0.5))
    parser.add_argument("--top_k_per_object", type=int, default=200)
    parser.add_argument("--levels", type=float, nargs="+", default=(50, 70, 95, 99))
    parser.add_argument("--gt_zero_eps", type=float, default=0.0)
    parser.add_argument("--gt_zero_on_collision", action="store_true")
    return parser.parse_args()


def group_rank_descending(values, groups):
    """Zero-based descending rank within each integer group."""
    order = np.lexsort((-values, groups))
    sorted_groups = groups[order]
    starts = np.searchsorted(sorted_groups, sorted_groups, side="left")
    rank = np.empty(len(values), dtype=np.int32)
    rank[order] = np.arange(len(values), dtype=np.int64) - starts
    return rank


def subset_masks(gt, eps):
    zero = np.abs(gt) <= eps
    return (np.ones(len(gt), dtype=bool), zero, ~zero)


def condition_name(threshold, top_k):
    scope = "all1024" if top_k is None else f"top{top_k}"
    threshold_text = str(threshold).replace("-", "m").replace(".", "p")
    return f"coll{threshold_text}_{scope}"


def main():
    cfg = parse_args()
    levels = np.asarray(cfg.levels, dtype=np.float64) / 100.0
    if np.any((levels <= 0) | (levels >= 1)):
        raise ValueError("--levels must be percentages strictly between 0 and 100")
    if cfg.top_k_per_object <= 0:
        raise ValueError("--top_k_per_object must be positive")
    z_values = norm.ppf((1.0 + levels) / 2.0)

    files = []
    for data_dir in cfg.data_dirs:
        split_files = sorted(glob.glob(str(Path(data_dir) / "scene_*.npz")))
        if not split_files:
            raise FileNotFoundError(f"no scene_*.npz in {data_dir}")
        if cfg.require_scenes_per_dir is not None and len(split_files) != cfg.require_scenes_per_dir:
            raise RuntimeError(
                f"{data_dir}: expected {cfg.require_scenes_per_dir} scenes, found {len(split_files)}"
            )
        files.extend(split_files)

    conditions = []
    for threshold in cfg.coll_logit_thresholds:
        conditions.append((float(threshold), None))
        conditions.append((float(threshold), cfg.top_k_per_object))

    # condition -> subset -> sufficient statistics
    stats = {
        condition_name(threshold, top_k): {
            subset: {
                "n": 0,
                "covered": np.zeros(len(levels), dtype=np.int64),
                "width_sum": np.zeros(len(levels), dtype=np.float64),
                "sigma_sum": 0.0,
                "abs_error_sum": 0.0,
            }
            for subset in SUBSETS
        }
        for threshold, top_k in conditions
    }
    condition_meta = {
        condition_name(threshold, top_k): {"coll_logit_thresh": threshold, "top_k": top_k}
        for threshold, top_k in conditions
    }

    required = {
        "score", "coll_logit", "aleatoric", "epistemic",
        "gt_seal", "gt_wrench", "obj_id",
    }
    for filename in tqdm(files, desc="predictive interval coverage"):
        with np.load(filename, allow_pickle=False) as data:
            missing = required - set(data.files)
            if missing:
                raise KeyError(f"{filename}: missing {sorted(missing)}")
            pred = data["score"].astype(np.float64)
            coll_logit = data["coll_logit"].astype(np.float64)
            variance = (
                data["aleatoric"].astype(np.float64)
                + data["epistemic"].astype(np.float64)
            ) / 100.0
            gt = data["gt_seal"].astype(np.float64) * data["gt_wrench"].astype(np.float64)
            if cfg.gt_zero_on_collision:
                if "gt_coll" not in data.files:
                    raise KeyError(f"{filename}: --gt_zero_on_collision requires gt_coll")
                gt = np.where(data["gt_coll"].astype(bool) & np.isfinite(gt), 0.0, gt)
            obj_id = data["obj_id"]

        finite = (
            np.isfinite(pred) & np.isfinite(gt) & np.isfinite(variance) & (variance >= 0)
        )
        for threshold in cfg.coll_logit_thresholds:
            collision_pass = coll_logit <= threshold
            selections = {None: collision_pass}
            selection_score = np.where(collision_pass & np.isfinite(pred), pred, -np.inf)
            score_rank = group_rank_descending(selection_score, obj_id)
            selections[cfg.top_k_per_object] = (
                collision_pass & np.isfinite(pred) & (score_rank < cfg.top_k_per_object)
            )

            for top_k, selected in selections.items():
                valid = selected & finite
                if not valid.any():
                    continue
                condition = condition_name(float(threshold), top_k)
                pred_valid = pred[valid]
                gt_valid = gt[valid]
                sigma = np.sqrt(variance[valid])
                abs_error = np.abs(pred_valid - gt_valid)
                half_width = sigma[:, None] * z_values[None, :]
                covered = abs_error[:, None] <= half_width

                for subset, mask in zip(SUBSETS, subset_masks(gt_valid, cfg.gt_zero_eps)):
                    current = stats[condition][subset]
                    current["n"] += int(mask.sum())
                    current["covered"] += covered[mask].sum(axis=0)
                    current["width_sum"] += (2.0 * half_width[mask]).sum(axis=0)
                    current["sigma_sum"] += sigma[mask].sum(dtype=np.float64)
                    current["abs_error_sum"] += abs_error[mask].sum(dtype=np.float64)

    rows = []
    summary = {}
    for condition, subset_stats in stats.items():
        meta = condition_meta[condition]
        summary[condition] = dict(meta, subsets={})
        for subset, values in subset_stats.items():
            n = values["n"]
            empirical = values["covered"] / max(n, 1)
            gaps = empirical - levels
            widths = values["width_sum"] / max(n, 1)
            summary[condition]["subsets"][subset] = {
                "n": n,
                "mean_sigma": float(values["sigma_sum"] / max(n, 1)),
                "mae": float(values["abs_error_sum"] / max(n, 1)),
                "mean_absolute_calibration_gap": float(np.mean(np.abs(gaps))),
                "levels": {},
            }
            for i, level in enumerate(levels):
                item = {
                    "nominal_coverage": float(level),
                    "empirical_coverage": float(empirical[i]),
                    "coverage_gap": float(gaps[i]),
                    "mean_interval_width": float(widths[i]),
                }
                summary[condition]["subsets"][subset]["levels"][f"{level * 100:g}"] = item
                rows.append({
                    "condition": condition,
                    "coll_logit_thresh": meta["coll_logit_thresh"],
                    "candidate_scope": "all1024" if meta["top_k"] is None else f"top{meta['top_k']}",
                    "subset": subset,
                    "n": n,
                    "nominal_coverage": level,
                    **{key: value for key, value in item.items() if key != "nominal_coverage"},
                    "mean_sigma": values["sigma_sum"] / max(n, 1),
                    "mae": values["abs_error_sum"] / max(n, 1),
                })

    output_dir = Path(cfg.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "predictive_interval_coverage.csv", index=False, float_format="%.8g")
    with open(output_dir / "summary_predictive_interval_coverage.json", "w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)

    colors = {"all": "#2478d4", "GT=0": "#888888", "GT>0": "#e06b32"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), sharex=True, sharey=True)
    for axis, (condition, meta) in zip(axes.flat, condition_meta.items()):
        for subset in SUBSETS:
            part = frame[(frame["condition"] == condition) & (frame["subset"] == subset)]
            axis.plot(
                part["nominal_coverage"] * 100,
                part["empirical_coverage"] * 100,
                marker="o", linewidth=2.0, color=colors[subset], label=subset,
            )
        axis.plot([45, 100], [45, 100], color="#111111", linestyle="--", linewidth=1.4, label="Ideal")
        scope = "All candidates" if meta["top_k"] is None else f"Top-{meta['top_k']} candidates"
        axis.set_title(f"Collision logit ≤ {meta['coll_logit_thresh']:g} — {scope}")
        axis.set_xlim(47, 100)
        axis.set_ylim(0, 101)
        axis.set_xticks(levels * 100)
        axis.grid(alpha=0.25)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    for axis in axes[-1]:
        axis.set_xlabel("Nominal prediction-interval coverage (%)")
    for axis in axes[:, 0]:
        axis.set_ylabel("Empirical GT coverage (%)")
    axes[0, 0].legend(frameon=True, fontsize=9)
    fig.suptitle(
        "Predictive-Interval Calibration — Gaussian Approximation\n"
        "mean = predicted score, variance = (aleatoric + epistemic) / 100",
        fontsize=14,
    )
    fig.tight_layout()
    fig.savefig(output_dir / "fig_predictive_interval_coverage_4way.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    with open(output_dir / "summary_predictive_interval_coverage.txt", "w", encoding="utf-8") as stream:
        for condition in condition_meta:
            stream.write(f"[{condition}]\n")
            for subset in SUBSETS:
                item = summary[condition]["subsets"][subset]
                coverages = " ".join(
                    f"{level * 100:g}%->{item['levels'][f'{level * 100:g}']['empirical_coverage'] * 100:.2f}%"
                    for level in levels
                )
                stream.write(
                    f"  {subset:<4} n={item['n']:,} MAE={item['mae']:.5f} "
                    f"mean_sigma={item['mean_sigma']:.5f} "
                    f"MACE={item['mean_absolute_calibration_gap'] * 100:.2f}%p  {coverages}\n"
                )
    print(f"saved calibration analysis to {output_dir}")


if __name__ == "__main__":
    main()
