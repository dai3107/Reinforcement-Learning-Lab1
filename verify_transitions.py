"""Phát lại các bước CartPole-v1 để đối chiếu dữ liệu và bảng đếm."""
from pathlib import Path
import argparse
import json

import gymnasium as gym
import numpy as np

from discretizer import N_STATES, encode_state
from collect_transitions import FIELDS, ENV_ID


def load(folder, name):
    with np.load(folder / name, allow_pickle=False) as f:
        return dict(f)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(folder):
    raw = load(folder, "transitions_raw.npz")
    info = load(folder, "row_info.npz")
    data = load(folder, "transitions_clean.npz")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    idx = info["raw_index"]
    check(tuple(data) == FIELDS and len(idx) == len(data["a"]), "Sai cấu trúc dữ liệu chuyển trạng thái.")
    check(np.array_equal(idx, np.flatnonzero(~np.isin(
        raw["episode"], summary["audit"]["rejected_episodes"]))), "Sai ánh xạ dòng.")
    for k in (*FIELDS, "episode", "step", "guided", "truncated"):
        arr = data[k] if k in data else info[k]
        check(np.array_equal(arr, raw[k][idx]), f"Sai dữ liệu {k}.")

    env = gym.make(ENV_ID)
    i = 0
    try:
        for ep in range(int(raw["random_episodes"] + raw["guided_episodes"])):
            obs, _ = env.reset(seed=int(raw["seed"]) + ep)
            s = encode_state(obs)
            step = 0
            while True:
                step += 1
                nxt, r, t, tr, _ = env.step(int(raw["a"][i]))
                ns = encode_state(nxt)
                check(raw["episode"][i] == ep and raw["step"][i] == step
                      and (raw["obs"][i] == obs).all() and (raw["next_obs"][i] == nxt).all()
                      and raw["s_idx"][i] == s and raw["s_next_idx"][i] == ns
                      and raw["r"][i] == r and raw["terminated"][i] == t
                      and raw["truncated"][i] == tr, f"Phát lại khác dữ liệu ở dòng {i}.")
                i += 1
                if t or tr:
                    break
                obs, s = nxt, ns
    finally:
        env.close()
    check(i == len(raw["a"]) == summary["audit"]["raw_rows"], "Sai tổng số bước.")

    # Đếm độc lập, bao gồm những ô chưa có dữ liệu.
    table = np.zeros((N_STATES, 5), dtype=np.int64)
    s, a, t = data["s_idx"], data["a"], data["terminated"]
    np.add.at(table, (s, a), 1)
    np.add.at(table, (s[t], a[t] + 2), 1)
    np.add.at(table[:, 4], data["s_next_idx"], 1)
    csv = np.loadtxt(folder / "state_counts.csv", delimiter=",", skiprows=1, dtype=np.int64)
    check(np.array_equal(csv[:, 0], np.arange(N_STATES)) and
          np.array_equal(table, csv[:, 1:]), "Sai bảng đếm.")
    c = summary["combined"]
    check(len(s) == c["rows"] == summary["audit"]["clean_rows"] and
          np.count_nonzero(table[:, :2]) == c["pairs"] and
          len(np.unique(s)) == c["source_states"] and
          len(np.union1d(s, data["s_next_idx"])) == c["all_states"] and
          (t | info["truncated"]).sum() == c["episodes"], "Sai báo cáo.")
    print(f"Khớp {i:,} bước phát lại, {len(s):,} mẫu sạch và {N_STATES:,} dòng thống kê.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/cartpole"))
    verify(parser.parse_args().data)
