"""Build canonical CartPole Model-Based MDP from Duyen's cleaned dataset and analyze quality."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

from model_based_mdp import (
    ModelBasedMDP,
    NPZ_REQUIRED_FIELDS,
    compare_sample_sizes_arrays,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _detect_n_states(data_dir: Path, cli_n_states: int) -> int:
    summary_path = data_dir / "summary.json"
    detected = cli_n_states
    if summary_path.exists():
        meta = json.loads(summary_path.read_text(encoding="utf-8"))
        if "n_states" in meta:
            summary_n = int(meta["n_states"])
            if summary_n != detected:
                raise ValueError(
                    f"n_states={detected} không khớp summary.json ({summary_n})."
                )
    try:
        from discretizer import N_STATES as DISC_N_STATES  # type: ignore
    except ImportError:
        DISC_N_STATES = None
    if DISC_N_STATES is not None and int(DISC_N_STATES) != detected:
        raise ValueError(
            f"n_states={detected} không khớp discretizer.N_STATES ({DISC_N_STATES})."
        )
    return detected


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return None if not math.isfinite(val) else val
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    return obj


def _make_checkpoints(n_samples: int) -> list[int]:
    base = [1_000, 5_000, 10_000, 25_000, 50_000, 100_000, 150_000, 200_000, 300_000, 400_000]
    pts = [p for p in base if p < n_samples]
    if not pts and n_samples > 1:
        pts = [max(1, n_samples // 2)]
    pts.append(n_samples)
    return sorted(set(pts))


def _stratified_episode_split(
    episodes: np.ndarray,
    guided: np.ndarray | None,
    test_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio phải nằm trong (0, 1).")
    rng = np.random.default_rng(seed)
    test_eps: set[int] = set()
    if guided is not None:
        for flag in (False, True):
            mask = guided == flag
            if not mask.any():
                continue
            group_eps = np.unique(episodes[mask])
            if len(group_eps) < 2:
                continue
            perm = rng.permutation(group_eps)
            n_test = max(1, int(round(len(group_eps) * test_ratio)))
            n_test = min(n_test, len(group_eps) - 1)
            test_eps.update(int(e) for e in perm[:n_test])
    else:
        group_eps = np.unique(episodes)
        if len(group_eps) >= 2:
            perm = rng.permutation(group_eps)
            n_test = max(1, int(round(len(group_eps) * test_ratio)))
            n_test = min(n_test, len(group_eps) - 1)
            test_eps.update(int(e) for e in perm[:n_test])
    if not test_eps:
        raise ValueError("Không đủ số episode để chia train/test.")
    test_arr = np.fromiter(test_eps, dtype=episodes.dtype)
    test_mask = np.isin(episodes, test_arr)
    return ~test_mask, test_mask


def _self_loop_prob(
    mask: np.ndarray,
    s_idx: np.ndarray,
    a: np.ndarray,
    s_next_idx: np.ndarray,
    terminated: np.ndarray,
    src: int = 5455,
    act: int = 0,
    dst: int = 5455,
) -> dict[str, int | float | None]:
    chosen = mask & (s_idx == src) & (a == act)
    total = int(chosen.sum())
    if total == 0:
        return {"count": 0, "hits": 0, "prob": None}
    hits = int((chosen & ~terminated & (s_next_idx == dst)).sum())
    return {"count": total, "hits": hits, "prob": hits / total}


def _plot_sample_analysis(
    series: dict[str, list[dict[str, float | int]]],
    out_path: Path,
) -> None:
    font_name = (
        "Times New Roman"
        if any(f.name == "Times New Roman" for f in fm.fontManager.ttflist)
        else "DejaVu Sans"
    )
    styles = {
        "combined": ("Gộp (shuffle theo episode)", "#1565C0", "-"),
        "guided": ("Lô bổ sung (guided)", "#007568", "-."),
        "random": ("Lô ngẫu nhiên (random)", "#C65102", "--"),
    }
    with plt.rc_context({"font.family": font_name, "font.size": 10.5}):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6), dpi=200)

        for key in ("combined", "guided", "random"):
            rows = series.get(key)
            if not rows:
                continue
            label, color, ls = styles[key]
            xs = [r["sample_size"] / 1000.0 for r in rows]
            cov = [r["state_action_coverage"] * 100.0 for r in rows]
            ax1.plot(xs, cov, label=label, color=color, linestyle=ls, linewidth=2.0, marker="o", markersize=4)

            tv_pts = [(r["sample_size"] / 1000.0, r["mean_tv_change"]) for r in rows if not math.isnan(r["mean_tv_change"])]
            if tv_pts:
                ax2.plot(
                    [p[0] for p in tv_pts],
                    [p[1] for p in tv_pts],
                    label=label,
                    color=color,
                    linestyle=ls,
                    linewidth=2.0,
                    marker="o",
                    markersize=4,
                )

        ax1.set_title("Độ phủ cặp (s, a) theo số lượng mẫu", fontweight="bold")
        ax1.set_xlabel("Số lượng mẫu (nghìn)")
        ax1.set_ylabel("Cặp (s, a) đã thăm (%)")
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend(loc="best", fontsize=9)

        ax2.set_title("Mức thay đổi P_hat (TV distance trung bình)", fontweight="bold")
        ax2.set_xlabel("Số lượng mẫu (nghìn)")
        ax2.set_ylabel("Mean TV distance giữa hai mốc liền kề")
        ax2.grid(True, linestyle=":", alpha=0.6)
        ax2.legend(loc="best", fontsize=9)

        plt.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/cartpole"))
    parser.add_argument("--out-dir", type=Path, default=Path("models"))
    parser.add_argument("--n-states", type=int, default=10_000)
    parser.add_argument("--n-actions", type=int, default=2)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    clean_path = args.data_dir / "transitions_clean.npz"
    if not clean_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {clean_path}. Hãy đặt dữ liệu sạch của Khánh Duyên vào {args.data_dir}."
        )
    n_states = _detect_n_states(args.data_dir, args.n_states)

    with np.load(clean_path, allow_pickle=False) as f:
        missing = [k for k in NPZ_REQUIRED_FIELDS if k not in f.files]
        if missing:
            raise ValueError(f"{clean_path} thiếu các trường: {', '.join(missing)}.")
        s_idx = f["s_idx"]
        a = f["a"]
        r = f["r"]
        s_next_idx = f["s_next_idx"]
        terminated = f["terminated"]

    row_info_path = args.data_dir / "row_info.npz"
    episodes = None
    guided = None
    truncated = None
    if row_info_path.exists():
        with np.load(row_info_path, allow_pickle=False) as info:
            if "episode" in info.files:
                episodes = info["episode"]
            if "guided" in info.files:
                guided = info["guided"].astype(np.bool_)
            if "truncated" in info.files:
                truncated = info["truncated"].astype(np.bool_)
        if episodes is not None and len(episodes) != len(s_idx):
            raise ValueError("row_info.npz không khớp số dòng với transitions_clean.npz.")
        if guided is not None and len(guided) != len(s_idx):
            raise ValueError("Trường guided trong row_info.npz không khớp số dòng.")

    # 1. Fit canonical model & verify row sums + save/load roundtrip
    model = ModelBasedMDP.from_npz(
        clean_path, n_states=n_states, n_actions=args.n_actions, gamma=args.gamma
    )
    for (s_val, a_val) in model.transitions:
        row_sum = model.transition_row_sum(s_val, a_val)
        if not math.isclose(row_sum, 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise AssertionError(f"Tổng xác suất tại {(s_val, a_val)} khác 1.0: {row_sum}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.out_dir / "cartpole_mdp_model.npz"
    model.save(model_path)

    reloaded = ModelBasedMDP.load(model_path)
    assert reloaded.n_samples == model.n_samples
    assert np.array_equal(reloaded.count_sa, model.count_sa)
    assert np.array_equal(reloaded.terminal_counts, model.terminal_counts)
    assert np.allclose(reloaded.reward_model, model.reward_model, atol=0.0, rtol=0.0)
    assert reloaded.transitions == model.transitions

    # 2. Ambiguous terminal state verification (e.g. 5602) & policy-shift check at (5455, 0)
    ambiguous_ids = np.intersect1d(s_next_idx[terminated], s_next_idx[~terminated])
    spotlight_5602 = {
        "state_idx": 5602,
        "as_next_terminated": int(((s_next_idx == 5602) & terminated).sum()),
        "as_next_non_terminated": int(((s_next_idx == 5602) & ~terminated).sum()),
    }
    example_5702_0 = model.get_transitions(5702, 0) if model.is_visited(5702, 0) else []

    policy_shift = {
        "combined": _self_loop_prob(np.ones(len(s_idx), dtype=bool), s_idx, a, s_next_idx, terminated)
    }
    if guided is not None:
        policy_shift["random"] = _self_loop_prob(~guided, s_idx, a, s_next_idx, terminated)
        policy_shift["guided"] = _self_loop_prob(guided, s_idx, a, s_next_idx, terminated)

    # 3. Sample-size convergence analysis (episode-shuffled to avoid policy-switch artifacts)
    series: dict[str, list[dict[str, float | int]]] = {}
    series["combined"] = compare_sample_sizes_arrays(
        s_idx, a, r, s_next_idx, terminated,
        sample_sizes=_make_checkpoints(len(s_idx)),
        n_states=n_states,
        n_actions=args.n_actions,
        gamma=args.gamma,
        episodes=episodes,
        seed=args.seed,
    )
    if guided is not None:
        for name, mask in (("random", ~guided), ("guided", guided)):
            if int(mask.sum()) == 0:
                continue
            series[name] = compare_sample_sizes_arrays(
                s_idx[mask], a[mask], r[mask], s_next_idx[mask], terminated[mask],
                sample_sizes=_make_checkpoints(int(mask.sum())),
                n_states=n_states,
                n_actions=args.n_actions,
                gamma=args.gamma,
                episodes=episodes[mask] if episodes is not None else None,
                seed=args.seed,
            )

    csv_path = args.out_dir / "sample_size_analysis.csv"
    fieldnames = [
        "group", "sample_size", "visited_source_states", "visited_pairs",
        "state_action_coverage", "observed_edges", "common_pairs",
        "mean_abs_reward_change", "mean_tv_change", "max_tv_change",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for group_name, rows in series.items():
            for row in rows:
                writer.writerow({"group": group_name, **row})

    fig_path = args.out_dir / "model_analysis.png"
    _plot_sample_analysis(series, fig_path)

    # 4. Held-out episode evaluation (80/20 stratified split)
    holdout: dict[str, Any] = {}
    if episodes is not None and len(np.unique(episodes)) >= 2:
        train_mask, test_mask = _stratified_episode_split(
            episodes, guided, test_ratio=args.test_ratio, seed=args.seed
        )
        train_model = ModelBasedMDP(n_states, args.n_actions, args.gamma).fit_arrays(
            s_idx[train_mask], a[train_mask], r[train_mask], s_next_idx[train_mask], terminated[train_mask]
        )
        holdout["split"] = {
            "test_ratio": args.test_ratio,
            "seed": args.seed,
            "train_rows": int(train_mask.sum()),
            "test_rows": int(test_mask.sum()),
            "train_episodes": int(len(np.unique(episodes[train_mask]))),
            "test_episodes": int(len(np.unique(episodes[test_mask]))),
        }
        holdout["combined"] = train_model.evaluate_on_transitions(
            s_idx[test_mask], a[test_mask], r[test_mask], s_next_idx[test_mask], terminated[test_mask]
        )
        if guided is not None:
            for name, gmask in (("random", ~guided), ("guided", guided)):
                sub = test_mask & gmask
                if sub.any():
                    holdout[name] = train_model.evaluate_on_transitions(
                        s_idx[sub], a[sub], r[sub], s_next_idx[sub], terminated[sub]
                    )

    summary = model.summary()
    report = {
        "model_path": str(model_path),
        "roundtrip_exact": True,
        "truncated_both_with_terminated": (
            int((terminated & truncated).sum()) if truncated is not None else None
        ),
        "summary": summary,
        "ambiguous_next_states_count": int(len(ambiguous_ids)),
        "spotlight_5602": spotlight_5602,
        "example_transitions_5702_0": example_5702_0,
        "policy_shift_5455_0_to_5455": policy_shift,
        "sample_size_analysis": series,
        "holdout_evaluation": holdout,
    }
    report_path = args.out_dir / "model_report.json"
    report_path.write_text(
        json.dumps(_sanitize_json(report), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print("=" * 72)
    print("ĐÃ XÂY DỰNG VÀ KIỂM CHỨNG MÔ HÌNH MDP (CARTPOLE-V1)")
    print("=" * 72)
    print(f"- File model chuẩn hóa : {model_path} (roundtrip: OK)")
    print(f"- Số mẫu / gamma       : {summary['n_samples']:,} / {summary['gamma']}")
    print(f"- terminal_state       : {summary['terminal_state']} ({summary['n_terminal_transitions']:,} lượt kết thúc thật)")
    print(
        f"- Độ phủ state nguồn   : {summary['visited_source_states']:,} / {summary['n_states']:,} "
        f"({summary['visited_source_states'] / summary['n_states']:.2%})"
    )
    print(
        f"- Độ phủ cặp (s, a)    : {summary['visited_state_action_pairs']:,} / {summary['total_state_action_pairs']:,} "
        f"({summary['state_action_coverage']:.2%}) | Chưa thăm: {summary['unvisited_state_action_pairs']:,}"
    )
    print(
        f"- Phân bố lượt thăm    : 1-4: {summary['pairs_1_to_4']:,} | "
        f"5-29: {summary['pairs_5_to_29']:,} | >=30: {summary['pairs_30_plus']:,}"
    )
    print(
        f"- Cạnh transition      : {summary['observed_transition_edges']:,} "
        f"(TB {summary['avg_branching_factor']:.2f}, max {summary['max_branching_factor']} nhánh/cặp)"
    )
    if summary["pairs_ge5"] > 0:
        print(
            f"- Tính ngẫu nhiên do bins (cặp >=5 mẫu): "
            f"{summary['stochastic_pairs_ge5']:,}/{summary['pairs_ge5']:,} "
            f"({summary['stochastic_pair_rate_ge5']:.2%}), entropy TB = {summary['mean_entropy_bits_ge5']:.3f} bits"
        )
    print(
        f"- Mã đích nhập nhằng   : {len(ambiguous_ids):,} mã "
        f"(mã 5602: {spotlight_5602['as_next_terminated']:,} terminated, "
        f"{spotlight_5602['as_next_non_terminated']:,} chưa terminated)"
    )
    if example_5702_0:
        print(f"- Kiểm chứng (5702, 0) : {example_5702_0}")
    if "combined" in holdout:
        hc = holdout["combined"]
        print("\nĐánh giá holdout (80/20 theo episode):")
        print(f"  - Tỷ lệ phủ cặp (s,a): {hc['pair_coverage_rate']:.2%}")
        print(f"  - Top-1 acc (đã phủ / tổng): {hc['top1_acc_on_covered']:.2%} / {hc['top1_acc_overall']:.2%}")
        print(f"  - P_hat(s'_true|s,a) TB    : {hc['mean_prob_true_next']:.4f}")
        print(f"  - Tỷ lệ cạnh mới chưa thấy : {hc['unseen_edge_rate_on_covered']:.2%}")
        print(f"  - Terminal acc / Brier     : {hc['terminal_acc_on_covered']:.2%} / {hc['terminal_brier_on_covered']:.4f}")
        print(f"  - Reward MAE (trên đã phủ) : {hc['reward_mae_on_covered']:.6f}")
    print(f"\nĐã lưu báo cáo tại: {report_path}, {csv_path}, {fig_path}")


if __name__ == "__main__":
    main()