"""Object-wise risk--coverage evaluation for total uncertainty.

For collision-filtered candidates with finite GT, reject the highest total
uncertainty per predicted object and compare against random rejection and an
oracle that rejects the largest absolute errors.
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
from tqdm import tqdm


REMOVAL_STEPS = np.arange(10, dtype=np.int32)
FRACTIONS = REMOVAL_STEPS / 10.0
SUBSETS = ("all", "GT=0", "GT>0")
METHODS = ("uncertainty", "random", "oracle")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dirs", nargs="+", required=True)
    parser.add_argument("--labels", nargs="*", default=None)
    parser.add_argument("--pool_all", action="store_true",
                        help="모든 data_dirs를 합쳐 하나의 overall risk--coverage로 계산")
    parser.add_argument("--aggregate_label", default="all_splits",
                        help="--pool_all 결과에 사용할 이름")
    parser.add_argument("--require_scenes_per_dir", type=int, default=None,
                        help="각 data_dir의 scene 파일 수가 이 값과 다르면 중단 (최종 평가는 30 권장)")
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--output_tag", default=None,
                        help="같은 out_dir에 여러 조건을 저장할 때 파일명에 붙일 tag")
    parser.add_argument("--figure_formats", nargs="+", choices=("png", "pdf"), default=("png", "pdf"))
    parser.add_argument("--axis_font_scale", type=float, default=1.5, help="x/y 축 라벨·눈금 글씨만 추가 배율")
    parser.add_argument("--inner_font_scale", type=float, default=1.4, help="그림 안 글씨(범례) 추가 배율")
    parser.add_argument("--candidate_label", default=None,
                        help=r"제목의 후보 이름 (예: '$N_g = 1024$ Candidates'). 기본: All Candidates / Top-K Candidates")
    parser.add_argument("--reference", choices=("initial", "random"), default="initial",
                        help="비교 기준선: initial = 초기 MAE(제거 0%%) 가로선 (상한), random = random 제거 곡선")
    parser.add_argument("--font_scale", type=float, default=1.0, help="그림 글씨 크기 배율 (matplotlib 기본 대비)")
    parser.add_argument("--hide_oracle", action="store_true",
                        help="논문용 그림에서 oracle 선을 숨김 (수치 계산과 CSV에는 유지)")
    parser.add_argument("--coll_logit_thresh", type=float, default=0.5,
                        help="현재 inference 재현은 0.5; sigmoid probability 0.5는 logit 0.0")
    parser.add_argument("--top_k_per_object", type=int, default=None,
                        help="collision 통과 후보 중 예측 score 상위 K개/물체만 risk--coverage에 사용")
    parser.add_argument("--n_random", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gt_zero_eps", type=float, default=0.0)
    parser.add_argument("--gt_zero_on_collision", action="store_true",
                        help="score-head target 대신 최종 suction GT를 볼 때 GT collision을 0으로 설정")
    return parser.parse_args()


def group_rank_descending(values, groups):
    """Zero-based descending rank within each integer group."""
    order = np.lexsort((-values, groups))
    sorted_groups = groups[order]
    starts = np.searchsorted(sorted_groups, sorted_groups, side="left")
    rank = np.empty(len(values), dtype=np.int32)
    rank[order] = np.arange(len(values), dtype=np.int64) - starts
    return rank


def masks_for_subsets(gt, zero_eps):
    zero = np.abs(gt) <= zero_eps
    return (np.ones(len(gt), dtype=bool), zero, ~zero)


def add_curve(acc_sum, acc_count, method_idx, repeat_idx, rank, group_sizes, inverse, error, subset_masks):
    # Candidate rank r is first removed at decile ceil(10*(r+1)/n).
    # Bucket aggregation avoids making ten full-size boolean masks per curve.
    size = group_sizes[inverse].astype(np.int64)
    first_removed_step = (10 * (rank.astype(np.int64) + 1) + size - 1) // size
    for subset_idx, subset in enumerate(subset_masks):
        buckets = first_removed_step[subset]
        removed_error = np.bincount(buckets, weights=error[subset], minlength=11)
        removed_count = np.bincount(buckets, minlength=11)
        error_total = error[subset].sum(dtype=np.float64)
        count_total = int(subset.sum())
        cumulative_error = np.cumsum(removed_error)
        cumulative_count = np.cumsum(removed_count)
        acc_sum[method_idx, repeat_idx, :, subset_idx] += error_total - cumulative_error[REMOVAL_STEPS]
        acc_count[method_idx, repeat_idx, :, subset_idx] += count_total - cumulative_count[REMOVAL_STEPS]


def aurc(risk):
    coverage = 1.0 - FRACTIONS
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(risk[::-1], coverage[::-1]))


def save_paper_figure(output_path, x, risk_uncertainty, risk_random, risk_oracle,
                      random_low, random_high, metrics, coll_logit_thresh,
                      top_k_per_object=None, show_oracle=True, font_scale=1.0, axis_font_scale=1.5, inner_font_scale=1.4,
                      reference="initial", candidate_label=None, legend_kw=None):
    """Save the paper-facing all-candidates panel (PNG or vector PDF)."""
    axis_fs = 10 * font_scale * axis_font_scale
    with plt.rc_context({"font.size": 10 * font_scale, "axes.labelsize": axis_fs,          # x/y 축 라벨·눈금만 추가 배율
                         "xtick.labelsize": axis_fs, "ytick.labelsize": axis_fs,
                         "legend.fontsize": 10 * font_scale * inner_font_scale}):   # 범례만 추가 배율
        _save_paper_figure(output_path, x, risk_uncertainty, risk_random, risk_oracle, random_low, random_high,
                           metrics, coll_logit_thresh, top_k_per_object, show_oracle, reference, candidate_label, legend_kw)


def _save_paper_figure(output_path, x, risk_uncertainty, risk_random, risk_oracle, random_low, random_high,
                       metrics, coll_logit_thresh, top_k_per_object, show_oracle, reference="initial", candidate_label=None,
                       legend_kw=None):
    fig, axis = plt.subplots(figsize=(6.4, 4.8))
    initial_mae = float(risk_uncertainty[0])          # 제거 0% 일 때의 MAE (모든 후보)
    if reference == "random":
        axis.fill_between(x, random_low, random_high, color="#8a8a8a", alpha=0.18, linewidth=0)
    axis.plot(
        x, risk_uncertainty, color="#2478d4", linewidth=2.5,
        label=f"Total uncertainty (AURC = {metrics['AURC_uncertainty']:.4f})",
    )
    if reference == "random":
        axis.plot(
            x, risk_random, color="#777777", linewidth=2.0,
            label=f"Random (AURC = {metrics['AURC_random']:.4f})",
        )
    else:
        # 초기 MAE 를 상한선(가로선)으로: 아무것도 제거하지 않았을 때의 오차
        axis.axhline(initial_mae, color="#777777", linewidth=2.0, linestyle="--",
                     label=f"No uncertainty filtering ({initial_mae:.4f})")
    if show_oracle:
        axis.plot(
            x, risk_oracle, color="#111111", linewidth=2.0, linestyle="--",
            label=f"Oracle (AURC = {metrics['AURC_oracle']:.4f})",
        )
    # 제목은 'Risk–Coverage' 만 (후보 종류/collision filtering 조건은 caption 에 기재), x/y 축 라벨보다 조금 크게
    title = "Risk–Coverage" if candidate_label is None else f"Risk–Coverage — {candidate_label}"
    axis.set_title(title, fontsize=plt.rcParams["axes.labelsize"] * 1.2)
    axis.set_xlabel("Candidates removed per object (%)")
    axis.set_ylabel("MAE of remaining candidates")
    axis.set_xticks(x)
    if show_oracle:
        axis.set_ylim(bottom=0)
    else:
        visible = (np.concatenate((risk_uncertainty, risk_random, random_low, random_high)) if reference == "random"
                   else np.concatenate((risk_uncertainty, [initial_mae])))
        visible = visible[np.isfinite(visible)]
        span = float(visible.max() - visible.min())
        padding = max(span * 0.10, 0.002)
        axis.set_ylim(max(0.0, float(visible.min()) - padding), float(visible.max()) + padding)
    axis.grid(alpha=0.25)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(frameon=True, framealpha=0.95, **(legend_kw or {}))   # legend_kw: 범례 위치 지정 (기본 자동)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    cfg = parse_args()
    if cfg.top_k_per_object is not None and cfg.top_k_per_object <= 0:
        raise ValueError("--top_k_per_object must be positive")
    labels = cfg.labels or [Path(path.rstrip("/")).name for path in cfg.data_dirs]
    if len(labels) != len(cfg.data_dirs):
        raise ValueError("--labels 개수는 --data_dirs와 같아야 합니다")
    files_by_dir = []
    for data_dir in cfg.data_dirs:
        files = sorted(glob.glob(str(Path(data_dir) / "scene_*.npz")))
        if not files:
            raise FileNotFoundError(f"no scene_*.npz in {data_dir}")
        if cfg.require_scenes_per_dir is not None and len(files) != cfg.require_scenes_per_dir:
            raise RuntimeError(
                f"{data_dir}: expected {cfg.require_scenes_per_dir} scene files, found {len(files)}"
            )
        files_by_dir.append(files)
    jobs = ([(cfg.aggregate_label, [path for files in files_by_dir for path in files])]
            if cfg.pool_all else [(label, files) for label, files in zip(labels, files_by_dir)])
    # 기본 저장 위치: MPT_0402_2head_DWAloss/seungjun_test/result
    output_dir = Path(cfg.out_dir) if cfg.out_dir else (
        Path(__file__).resolve().parents[2] / "seungjun_test" / "result"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    tag_suffix = f"_{cfg.output_tag.strip('_')}" if cfg.output_tag else ""
    topk_suffix = f"_top{cfg.top_k_per_object}" if cfg.top_k_per_object is not None else ""
    output_suffix = tag_suffix + topk_suffix

    all_rows = []
    summary = {}
    for split_index, (label, files) in enumerate(jobs):
        # method x repeat x removal fraction x subset. Non-random methods use repeat 0.
        n_repeats = cfg.n_random
        sums = np.zeros((3, n_repeats, len(FRACTIONS), len(SUBSETS)), dtype=np.float64)
        counts = np.zeros_like(sums, dtype=np.int64)
        initial_counts = np.zeros(len(SUBSETS), dtype=np.int64)
        n_raw = n_collision_pass = n_topk_selected = n_gt_valid = n_objects = 0
        rng = np.random.default_rng(cfg.seed + split_index * 1_000_000)

        for filename in tqdm(files, desc=label):
            data = np.load(filename)
            required = {"score", "coll_logit", "aleatoric", "epistemic", "gt_seal", "gt_wrench", "obj_id"}
            missing = required - set(data.files)
            if missing:
                raise KeyError(f"{filename}: missing {sorted(missing)}")
            pred = data["score"].astype(np.float64)
            coll_logit = data["coll_logit"].astype(np.float64)
            total = (data["aleatoric"].astype(np.float64) + data["epistemic"].astype(np.float64)) / 100.0
            gt = data["gt_seal"].astype(np.float64) * data["gt_wrench"].astype(np.float64)
            if cfg.gt_zero_on_collision:
                if "gt_coll" not in data.files:
                    raise KeyError(f"{filename}: --gt_zero_on_collision requires gt_coll")
                gt = np.where(data["gt_coll"].astype(bool) & np.isfinite(gt), 0.0, gt)

            collision_pass = coll_logit <= cfg.coll_logit_thresh
            selected = collision_pass
            if cfg.top_k_per_object is not None:
                # Select with predictions only, before checking GT validity.
                # Invalid/collision candidates sort last and are never retained.
                selection_score = np.where(collision_pass & np.isfinite(pred), pred, -np.inf)
                selection_rank = group_rank_descending(selection_score, data["obj_id"])
                selected = collision_pass & np.isfinite(pred) & (selection_rank < cfg.top_k_per_object)
            finite = np.isfinite(pred) & np.isfinite(gt) & np.isfinite(total) & (total >= 0)
            valid = selected & finite
            n_raw += len(pred)
            n_collision_pass += int(collision_pass.sum())
            n_topk_selected += int(selected.sum())
            n_gt_valid += int(valid.sum())
            if not valid.any():
                continue

            pred = pred[valid]
            total = total[valid]
            gt = gt[valid]
            original_groups = data["obj_id"][valid]
            _, inverse = np.unique(original_groups, return_inverse=True)
            inverse = inverse.astype(np.int32)
            group_sizes = np.bincount(inverse).astype(np.int32)
            n_objects += len(group_sizes)
            error = np.abs(pred - gt)
            subset_masks = masks_for_subsets(gt, cfg.gt_zero_eps)
            initial_counts += np.array([mask.sum() for mask in subset_masks], dtype=np.int64)

            uncertainty_rank = group_rank_descending(total, inverse)
            oracle_rank = group_rank_descending(error, inverse)
            add_curve(sums, counts, 0, 0, uncertainty_rank, group_sizes, inverse, error, subset_masks)
            add_curve(sums, counts, 2, 0, oracle_rank, group_sizes, inverse, error, subset_masks)
            for repeat in range(cfg.n_random):
                random_rank = group_rank_descending(rng.random(len(error)), inverse)
                add_curve(sums, counts, 1, repeat, random_rank, group_sizes, inverse, error, subset_masks)

        risk_unc = sums[0, 0] / np.maximum(counts[0, 0], 1)
        risk_oracle = sums[2, 0] / np.maximum(counts[2, 0], 1)
        random_per_repeat = sums[1] / np.maximum(counts[1], 1)
        risk_random = random_per_repeat.mean(axis=0)
        random_low = np.quantile(random_per_repeat, 0.025, axis=0)
        random_high = np.quantile(random_per_repeat, 0.975, axis=0)
        count_random = counts[1].mean(axis=0)

        split_metrics = {
            "n_scenes": len(files),
            "n_raw": int(n_raw),
            "n_collision_pass": int(n_collision_pass),
            "n_topk_selected": int(n_topk_selected),
            "n_gt_valid_after_collision": int(n_gt_valid),
            "n_objects": int(n_objects),
            "coll_logit_thresh": cfg.coll_logit_thresh,
            "top_k_per_object": cfg.top_k_per_object,
            "subsets": {},
        }
        for subset_idx, subset_name in enumerate(SUBSETS):
            curves = {
                "uncertainty": risk_unc[:, subset_idx],
                "random": risk_random[:, subset_idx],
                "oracle": risk_oracle[:, subset_idx],
            }
            areas = {method: aurc(values) for method, values in curves.items()}
            split_metrics["subsets"][subset_name] = {
                "n_initial": int(initial_counts[subset_idx]),
                "fraction_initial": float(initial_counts[subset_idx] / max(initial_counts[0], 1)),
                "mae_at_full_coverage": float(risk_unc[0, subset_idx]),
                "AURC_uncertainty": areas["uncertainty"],
                "AURC_random": areas["random"],
                "AURC_oracle": areas["oracle"],
                "AUSE": areas["uncertainty"] - areas["oracle"],
                "AURG": areas["random"] - areas["uncertainty"],
            }
            for method in METHODS:
                method_risk = curves[method]
                method_count = {
                    "uncertainty": counts[0, 0, :, subset_idx],
                    "random": count_random[:, subset_idx],
                    "oracle": counts[2, 0, :, subset_idx],
                }[method]
                for fraction_idx, fraction in enumerate(FRACTIONS):
                    row = {
                        "split": label,
                        "subset": subset_name,
                        "method": method,
                        "fraction_removed": fraction,
                        "target_coverage": 1.0 - fraction,
                        "mae": method_risk[fraction_idx],
                        "n_remaining": method_count[fraction_idx],
                        "actual_subset_coverage": method_count[fraction_idx] / max(initial_counts[subset_idx], 1),
                    }
                    if method == "random":
                        row["random_mae_q025"] = random_low[fraction_idx, subset_idx]
                        row["random_mae_q975"] = random_high[fraction_idx, subset_idx]
                    all_rows.append(row)
        summary[label] = split_metrics

        x = FRACTIONS * 100
        all_metrics = split_metrics["subsets"]["all"]
        figure_stem = output_dir / f"fig_risk_coverage_{label}{output_suffix}"
        for figure_format in cfg.figure_formats:
            save_paper_figure(
                str(figure_stem) + f".{figure_format}",
                x,
                risk_unc[:, 0],
                risk_random[:, 0],
                risk_oracle[:, 0],
                random_low[:, 0],
                random_high[:, 0],
                all_metrics,
                cfg.coll_logit_thresh,
                cfg.top_k_per_object,
                not cfg.hide_oracle,
                cfg.font_scale,
                cfg.axis_font_scale,
                cfg.inner_font_scale,
                cfg.reference,
                cfg.candidate_label,
            )

    pd.DataFrame(all_rows).to_csv(output_dir / f"risk_coverage{output_suffix}.csv", index=False, float_format="%.8g")
    with open(output_dir / f"summary_risk_coverage{output_suffix}.json", "w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    with open(output_dir / f"summary_risk_coverage{output_suffix}.txt", "w", encoding="utf-8") as stream:
        for label, result in summary.items():
            stream.write(
                f"[{label}] scenes={result['n_scenes']} raw={result['n_raw']:,} "
                f"collision_pass={result['n_collision_pass']:,} topk_selected={result['n_topk_selected']:,} "
                f"valid_GT={result['n_gt_valid_after_collision']:,} "
                f"objects={result['n_objects']:,}\n"
            )
            for subset_name, metric in result["subsets"].items():
                stream.write(
                    f"  {subset_name:<4} n={metric['n_initial']:,} ({metric['fraction_initial'] * 100:.2f}%) "
                    f"MAE={metric['mae_at_full_coverage']:.5f} "
                    f"AURC unc/random/oracle={metric['AURC_uncertainty']:.5f}/"
                    f"{metric['AURC_random']:.5f}/{metric['AURC_oracle']:.5f} "
                    f"AUSE={metric['AUSE']:.5f} AURG={metric['AURG']:+.5f}\n"
                )
    print(f"saved analysis to {output_dir}")


if __name__ == "__main__":
    main()
