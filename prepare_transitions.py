"""Kiểm tra dữ liệu chuyển trạng thái và đo độ phủ của CartPole-v1."""
from pathlib import Path
import argparse
import csv
import json

import gymnasium as gym
import numpy as np

from discretizer import EDGES, N_BINS, N_STATES
from collect_transitions import ENV_ID, FIELDS, RAW_TYPES


def encode_batch(obs):
    """Kiểm tra chéo theo cột, giữ đúng thứ tự x, x_dot, theta, theta_dot."""
    bins = [np.digitize(obs[:, j], edges) for j, edges in enumerate(EDGES)]
    return np.ravel_multi_index(bins, N_BINS)


def clean(raw):
    """Giữ trọn lượt hợp lệ. Nếu một dòng hỏng, cách ly cả lượt để tránh nối sai."""
    n = len(raw["a"])
    if not n:
        raise ValueError("Dữ liệu rỗng.")
    for key, dtype in RAW_TYPES.items():
        shape = (n, 4) if key in ("obs", "next_obs") else (n,)
        if raw[key].shape != shape or raw[key].dtype != dtype:
            raise ValueError(f"Sai kích thước hoặc kiểu dữ liệu ở {key}.")
    episode, step = raw["episode"], raw["step"]
    if episode[0] != 0 or not np.isin(np.diff(episode), [0, 1]).all():
        raise ValueError("Mã lượt phải liên tục từ 0 và theo đúng thứ tự.")

    first = np.r_[True, episode[1:] != episode[:-1]]
    last = np.r_[first[1:], True]
    obs, nxt = raw["obs"], raw["next_obs"]
    term, trunc = raw["terminated"], raw["truncated"]
    env = gym.make(ENV_ID)
    try:
        limit = env.spec.max_episode_steps
        x_max = env.unwrapped.x_threshold
        theta_max = env.unwrapped.theta_threshold_radians
    finally:
        env.close()

    # Gym xét ngưỡng ở độ chính xác cao hơn mảng quan sát float32.
    # Trong phạm vi một bước làm tròn sát biên, giữ cờ do Gym trả về.
    def excess(x):
        return np.maximum(np.abs(x[:, 0]) - x_max, np.abs(x[:, 2]) - theta_max)

    margin = excess(nxt)
    errors = {
        "nonfinite": ~(np.isfinite(obs).all(1) & np.isfinite(nxt).all(1)),
        "action": ~np.isin(raw["a"], [0, 1]),
        "reward": raw["r"] != 1.0,
        "state": raw["s_idx"] != encode_batch(obs),
        "next_state": raw["s_next_idx"] != encode_batch(nxt),
        "step": np.where(first, step != 1, step != np.roll(step, 1) + 1) | (step > limit),
        "start_terminal": excess(obs) > 1e-6,
        "termination": np.where(term, margin < -1e-6, margin > 1e-6),
        "time_limit": trunc != (step == limit),
        "episode_end": last != (term | trunc),
        "continuity": ~last & np.r_[(nxt[:-1] != obs[1:]).any(1), False],
        "policy": ~first & (raw["guided"] != np.roll(raw["guided"], 1)),
    }
    invalid = np.logical_or.reduce(list(errors.values()))
    rejected = np.unique(episode[invalid])
    keep = ~np.isin(episode, rejected)
    if not keep.any():
        raise ValueError("Không còn lượt hợp lệ. Giữ nguyên dữ liệu thô để kiểm tra.")
    audit = {
        "raw_rows": n, "invalid_rows": int(invalid.sum()),
        "flag_counts": {k: int(v.sum()) for k, v in errors.items()},
        "rejected_episodes": rejected.tolist(), "rows_removed": int((~keep).sum()),
        "clean_rows": int(keep.sum()), "episodes": int(first[keep].sum()),
    }
    # Hai bước khác nhau có cùng tuple vẫn là hai lần quan sát cho count(s,a,s').
    return {k: raw[k][keep] for k in FIELDS}, keep, audit


def counts(s, a):
    return np.bincount(2 * s + a, minlength=2 * N_STATES).reshape(N_STATES, 2)


def describe(s, a, nxt, term, trunc):
    table = counts(s, a)
    visited = table.sum(1) > 0
    seen = table[table > 0]
    union = np.union1d(s, nxt)
    return dict(
        rows=len(s), episodes=int((term | trunc).sum()),
        terminated=int(term.sum()), truncated=int(trunc.sum()), both=int((term & trunc).sum()),
        left=int(table[:, 0].sum()), right=int(table[:, 1].sum()),
        source_states=int(visited.sum()), all_states=len(union),
        next_only_states=int((~visited[union]).sum()),
        both_actions=int((table.min(1) > 0).sum()),
        pairs=len(seen), unseen_pairs=2 * N_STATES - len(seen),
        pairs_1_to_4=int((seen < 5).sum()), pairs_5_to_29=int(((seen >= 5) & (seen < 30)).sum()),
        pairs_30_plus=int((seen >= 30).sum()), median_visits=float(np.median(seen)),
        state_pct=100 * int(visited.sum()) / N_STATES, pair_pct=100 * len(seen) / (2 * N_STATES),
    )


def coverage_path(s, a, stride=5_000):
    """Số mã và cặp phân biệt sau mỗi mốc số bước, kể cả mốc cuối."""
    def cum_unique(x):
        _, pos = np.unique(x, return_index=True)
        return np.sort(pos)
    markers = np.r_[np.arange(stride, len(s), stride), len(s)]
    states = np.searchsorted(cum_unique(s), markers)
    pairs = np.searchsorted(cum_unique(2 * s + a), markers)
    return np.column_stack((markers, states, pairs)).tolist()


def process(folder):
    folder = Path(folder)
    with np.load(folder / "transitions_raw.npz", allow_pickle=False) as f:
        raw = {k: f[k] for k in RAW_TYPES}
        meta = {k: f[k].item() for k in f.files if k not in RAW_TYPES}
    if meta["env_id"] != ENV_ID:
        raise ValueError("Dữ liệu không thuộc CartPole-v1.")
    if (raw["episode"][-1] + 1 != meta["random_episodes"] + meta["guided_episodes"]
            or not np.array_equal(raw["guided"], raw["episode"] >= meta["random_episodes"])):
        raise ValueError("Số lượt hoặc thứ tự hai lô khác cấu hình thu thập.")
    data, keep, audit = clean(raw)
    s, a, nxt = data["s_idx"], data["a"], data["s_next_idx"]
    term, trunc = data["terminated"], raw["truncated"][keep]
    guided = raw["guided"][keep]
    report = {"config": meta, "audit": audit, "n_states": N_STATES, "n_actions": 2}
    groups = {"combined": np.ones(len(s), bool), "random": ~guided, "guided": guided}
    with (folder / "coverage_curve.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "steps", "source_states", "pairs"])
        for label, mask in groups.items():
            if not mask.any():
                continue
            report[label] = describe(s[mask], a[mask], nxt[mask], term[mask], trunc[mask])
            for point in coverage_path(s[mask], a[mask]):
                writer.writerow([label, *point])
    if guided.any() and not guided.all():
        budget = int(min(guided.sum(), (~guided).sum()))
        report["equal_steps"] = {}
        for label in ("random", "guided"):
            i = np.flatnonzero(groups[label])[:budget]
            table = counts(s[i], a[i])
            report["equal_steps"][label] = dict(steps=budget,
                source_states=int((table.sum(1) > 0).sum()), pairs=int((table > 0).sum()))

    table = counts(s, a)
    ends = counts(s[term], a[term])
    as_next = np.bincount(nxt, minlength=N_STATES)
    with (folder / "state_counts.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["s_idx", "n_left", "n_right", "terminated_left", "terminated_right", "n_as_next"])
        for state in range(N_STATES):
            writer.writerow([state, *table[state], *ends[state], as_next[state]])

    np.savez_compressed(folder / "transitions_clean.npz", **data)
    np.savez_compressed(folder / "row_info.npz", raw_index=np.flatnonzero(keep),
                        episode=raw["episode"][keep], step=raw["step"][keep],
                        guided=guided, truncated=trunc)
    (folder / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/cartpole"))
    print(json.dumps(process(parser.parse_args().data), indent=2))
