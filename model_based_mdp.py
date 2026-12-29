"""Sparse empirical MDP model estimated from discrete transition samples."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping
import csv
import math

import numpy as np

NPZ_REQUIRED_FIELDS = ("s_idx", "a", "r", "s_next_idx", "terminated")


@dataclass(frozen=True)
class Transition:
    state: int
    action: int
    reward: float
    next_state: int
    terminated: bool = False
    truncated: bool = False


def _parse_bool(value: Any, field_name: str = "boolean") -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None:
        return False
    if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
        return bool(value)
    if (
        isinstance(value, (float, np.floating))
        and math.isfinite(float(value))
        and float(value) in (0.0, 1.0)
    ):
        return bool(int(value))
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y", "t"}:
        return True
    if normalized in {"false", "0", "no", "n", "f", "", "none", "null"}:
        return False
    raise ValueError(f"Không thể chuyển {field_name}={value!r} thành bool.")


def _parse_int(value: Any, field_name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field_name} phải là số nguyên, nhận được bool {value!r}.")
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} phải là số nguyên, nhận được {value!r}.") from exc
    if not math.isfinite(number) or not number.is_integer():
        raise ValueError(f"{field_name} phải là số nguyên, nhận được {value!r}.")
    return int(number)


def _parse_float(value: Any, field_name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field_name} phải là số hữu hạn, nhận được bool {value!r}.")
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} phải là số, nhận được {value!r}.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field_name} phải là số hữu hạn, nhận được {value!r}.")
    return number


def _normalize_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {str(key).strip().lower(): value for key, value in row.items() if key is not None}


def _first_present(row: Mapping[str, Any], names: tuple[str, ...], required: bool = True) -> Any:
    for name in names:
        value = row.get(name)
        if value is not None and str(value).strip() != "":
            return value
    if required:
        raise ValueError(f"Thiếu trường dữ liệu. Các tên cột được hỗ trợ: {', '.join(names)}.")
    return None


def _as_transition(item: Any) -> Transition:
    if isinstance(item, Transition):
        return item
    if isinstance(item, Mapping):
        row = _normalize_row(item)
        state = _first_present(row, ("state", "s", "state_idx", "s_idx"))
        action = _first_present(row, ("action", "a"))
        reward = _first_present(row, ("reward", "r"))
        next_state = _first_present(
            row,
            ("next_state", "s_next", "next_s", "next_state_idx", "s_next_idx", "s'"),
        )
        # Không ánh xạ alias "done" để tránh nhầm truncated (hết giờ) thành terminated (ngã cột).
        terminated = _first_present(row, ("terminated", "terminal"), required=False)
        truncated = _first_present(row, ("truncated",), required=False)
        return Transition(
            _parse_int(state, "state"),
            _parse_int(action, "action"),
            _parse_float(reward, "reward"),
            _parse_int(next_state, "next_state"),
            _parse_bool(terminated, "terminated"),
            _parse_bool(truncated, "truncated"),
        )
    values = list(item)
    if len(values) not in (4, 5, 6):
        raise ValueError("Transition cần có dạng (s,a,r,s'), (s,a,r,s',terminated) hoặc thêm truncated.")
    values += [False] * (6 - len(values))
    return Transition(
        _parse_int(values[0], "state"),
        _parse_int(values[1], "action"),
        _parse_float(values[2], "reward"),
        _parse_int(values[3], "next_state"),
        _parse_bool(values[4], "terminated"),
        _parse_bool(values[5], "truncated"),
    )


def _validate_transition_arrays(
    s_idx: Any,
    a: Any,
    r: Any,
    s_next_idx: Any,
    terminated: Any,
    n_states: int,
    n_actions: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s_arr = np.asarray(s_idx)
    a_arr = np.asarray(a)
    r_arr = np.asarray(r)
    ns_arr = np.asarray(s_next_idx)
    term_arr = np.asarray(terminated)

    for name, arr in (
        ("s_idx", s_arr),
        ("a", a_arr),
        ("r", r_arr),
        ("s_next_idx", ns_arr),
        ("terminated", term_arr),
    ):
        if arr.ndim != 1:
            raise ValueError(f"{name} phải là mảng 1 chiều, nhận được ndim={arr.ndim}.")

    n = len(s_arr)
    if n == 0:
        raise ValueError("Dataset rỗng, không thể ước lượng hoặc đánh giá model.")
    if not (len(a_arr) == len(r_arr) == len(ns_arr) == len(term_arr) == n):
        raise ValueError("Các mảng transition phải có cùng độ dài.")

    for name, arr in (("s_idx", s_arr), ("a", a_arr), ("s_next_idx", ns_arr)):
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"{name} phải có kiểu số nguyên, nhận được {arr.dtype}.")

    if not np.issubdtype(r_arr.dtype, np.number) or np.issubdtype(r_arr.dtype, np.complexfloating):
        raise ValueError(f"r phải có kiểu số thực/nguyên hữu hạn, nhận được {r_arr.dtype}.")
    if term_arr.dtype != np.bool_:
        raise ValueError(f"terminated phải có kiểu bool, nhận được {term_arr.dtype}.")

    s_i64 = s_arr.astype(np.int64, copy=False)
    a_i64 = a_arr.astype(np.int64, copy=False)
    ns_i64 = ns_arr.astype(np.int64, copy=False)
    r_f64 = r_arr.astype(np.float64, copy=False)

    if not np.isfinite(r_f64).all():
        raise ValueError("r chứa giá trị NaN hoặc vô cực.")
    if s_i64.min() < 0 or s_i64.max() >= n_states:
        raise ValueError(f"s_idx nằm ngoài miền [0, {n_states - 1}].")
    if a_i64.min() < 0 or a_i64.max() >= n_actions:
        raise ValueError(f"a nằm ngoài miền [0, {n_actions - 1}].")
    if ns_i64.min() < 0 or ns_i64.max() >= n_states:
        raise ValueError(f"s_next_idx nằm ngoài miền [0, {n_states - 1}].")

    return s_i64, a_i64, r_f64, ns_i64, term_arr


def _shuffle_order_by_episode(episodes: np.ndarray, seed: int) -> np.ndarray:
    ep_arr = np.asarray(episodes)
    if ep_arr.ndim != 1 or not np.issubdtype(ep_arr.dtype, np.integer):
        raise ValueError("episodes phải là mảng số nguyên 1 chiều.")
    rng = np.random.default_rng(seed)
    unique_eps, ep_inverse = np.unique(ep_arr, return_inverse=True)
    perm = rng.permutation(len(unique_eps))
    return np.argsort(perm[ep_inverse], kind="stable")


class ModelBasedMDP:
    """Sparse empirical MDP with a dedicated absorbing terminal_state = n_states.

    - Trạng thái thực từ discretizer: 0 .. n_states - 1.
    - Trạng thái kết thúc thật (terminated=True): ánh xạ vào terminal_state = n_states.
    - Các bước chỉ truncated=True (chạm giới hạn 500 bước) vẫn giữ nguyên s_next_idx.
    - Cặp (s, a) chưa từng thăm: get_transitions() trả về [], is_visited() trả về False.
    """

    def __init__(self, n_states: int, n_actions: int = 2, gamma: float = 0.99) -> None:
        if isinstance(n_states, (bool, np.bool_)) or not isinstance(n_states, (int, np.integer)) or n_states <= 0:
            raise ValueError("n_states phải là số nguyên dương.")
        if isinstance(n_actions, (bool, np.bool_)) or not isinstance(n_actions, (int, np.integer)) or n_actions <= 0:
            raise ValueError("n_actions phải là số nguyên dương.")
        if isinstance(gamma, (bool, np.bool_)) or not isinstance(gamma, (int, float, np.integer, np.floating)):
            raise ValueError("gamma phải là số thực trong [0, 1].")
        gamma_val = float(gamma)
        if not math.isfinite(gamma_val) or not 0.0 <= gamma_val <= 1.0:
            raise ValueError("gamma phải nằm trong [0, 1].")

        self.n_states = int(n_states)
        self.n_actions = int(n_actions)
        self.gamma = gamma_val
        self.terminal_state = self.n_states
        self.n_model_states = self.n_states + 1

        self.count_sa = np.zeros((self.n_states, self.n_actions), dtype=np.int64)
        self.reward_sum = np.zeros((self.n_states, self.n_actions), dtype=np.float64)
        self.reward_model = np.zeros((self.n_states, self.n_actions), dtype=np.float64)
        self.terminal_counts = np.zeros((self.n_states, self.n_actions), dtype=np.int64)
        self.transitions: dict[tuple[int, int], dict[int, int]] = {}
        self.n_samples = 0
        self.is_fitted = False

    def fit_arrays(
        self,
        s_idx: Any,
        a: Any,
        r: Any,
        s_next_idx: Any,
        terminated: Any,
    ) -> "ModelBasedMDP":
        """Ước lượng P_hat và R_hat bằng NumPy vectorized (nhanh với hàng trăm nghìn mẫu)."""
        s_arr, a_arr, r_arr, ns_arr, term_arr = _validate_transition_arrays(
            s_idx, a, r, s_next_idx, terminated, self.n_states, self.n_actions
        )
        n_pairs = self.n_states * self.n_actions
        pair_code = s_arr * self.n_actions + a_arr
        dest = np.where(term_arr, self.terminal_state, ns_arr)
        stride = self.n_model_states

        if n_pairs <= np.iinfo(np.int64).max // stride:
            triple_code = pair_code * stride + dest
            unique_triples, triple_counts = np.unique(triple_code, return_counts=True)
            pair_u = unique_triples // stride
            dest_u = unique_triples % stride
        else:
            unique_pd, triple_counts = np.unique(
                np.column_stack((pair_code, dest)), axis=0, return_counts=True
            )
            pair_u = unique_pd[:, 0]
            dest_u = unique_pd[:, 1]

        transition_counts: dict[tuple[int, int], dict[int, int]] = {}
        for p_val, d_val, c_val in zip(pair_u.tolist(), dest_u.tolist(), triple_counts.tolist()):
            key = (p_val // self.n_actions, p_val % self.n_actions)
            row = transition_counts.get(key)
            if row is None:
                transition_counts[key] = {d_val: c_val}
            else:
                row[d_val] = c_val

        self.count_sa = np.bincount(pair_code, minlength=n_pairs).astype(np.int64).reshape(
            self.n_states, self.n_actions
        )
        self.reward_sum = np.bincount(pair_code, weights=r_arr, minlength=n_pairs).astype(np.float64).reshape(
            self.n_states, self.n_actions
        )
        self.terminal_counts = np.bincount(pair_code[term_arr], minlength=n_pairs).astype(np.int64).reshape(
            self.n_states, self.n_actions
        )
        self.reward_model = np.zeros((self.n_states, self.n_actions), dtype=np.float64)
        visited = self.count_sa > 0
        self.reward_model[visited] = self.reward_sum[visited] / self.count_sa[visited]
        self.transitions = transition_counts
        self.n_samples = int(len(s_arr))
        self.is_fitted = True
        return self

    def fit(self, samples: Iterable[Any]) -> "ModelBasedMDP":
        """Ước lượng P_hat và R_hat từ iterable các Transition, dict hoặc tuple."""
        states, actions, rewards, next_states, terms = [], [], [], [], []
        for raw_sample in samples:
            sample = _as_transition(raw_sample)
            states.append(sample.state)
            actions.append(sample.action)
            rewards.append(sample.reward)
            next_states.append(sample.next_state)
            terms.append(sample.terminated)
        if not states:
            raise ValueError("Dataset rỗng, không thể huấn luyện model.")
        return self.fit_arrays(
            np.asarray(states, dtype=np.int64),
            np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float64),
            np.asarray(next_states, dtype=np.int64),
            np.asarray(terms, dtype=np.bool_),
        )

    @classmethod
    def from_npz(
        cls,
        npz_path: str | Path,
        n_states: int = 10_000,
        n_actions: int = 2,
        gamma: float = 0.99,
    ) -> "ModelBasedMDP":
        """Nạp trực tiếp transitions_clean.npz theo schema (s_idx, a, r, s_next_idx, terminated)."""
        with np.load(npz_path, allow_pickle=False) as data:
            missing = [k for k in NPZ_REQUIRED_FIELDS if k not in data.files]
            if missing:
                raise ValueError(f"File NPZ thiếu các trường bắt buộc: {', '.join(missing)}.")
            return cls(n_states, n_actions, gamma).fit_arrays(
                data["s_idx"], data["a"], data["r"], data["s_next_idx"], data["terminated"]
            )

    @classmethod
    def from_csv(
        cls,
        csv_path: str | Path,
        n_states: int = 10_000,
        n_actions: int = 2,
        gamma: float = 0.99,
    ) -> "ModelBasedMDP":
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if not reader.fieldnames:
                raise ValueError("CSV không có hàng tiêu đề.")
            samples = list(reader)
        return cls(n_states, n_actions, gamma).fit(samples)

    @classmethod
    def load(cls, path: str | Path) -> "ModelBasedMDP":
        required = (
            "n_states", "n_actions", "gamma", "n_samples",
            "count_sa", "reward_model", "terminal_counts",
            "keys", "destinations", "counts",
        )
        with np.load(path, allow_pickle=False) as data:
            missing = [k for k in required if k not in data.files]
            if missing:
                raise ValueError(f"File model thiếu các trường: {', '.join(missing)}.")

            model = cls(
                int(data["n_states"].item()),
                int(data["n_actions"].item()),
                float(data["gamma"].item()),
            )
            count_sa = data["count_sa"]
            reward_model = data["reward_model"]
            terminal_counts = data["terminal_counts"]
            keys = data["keys"]
            destinations = data["destinations"]
            counts = data["counts"]

            if not np.issubdtype(count_sa.dtype, np.integer) or not np.issubdtype(terminal_counts.dtype, np.integer):
                raise ValueError("count_sa và terminal_counts phải có kiểu số nguyên.")
            if not np.issubdtype(reward_model.dtype, np.floating):
                raise ValueError("reward_model phải có kiểu số thực.")
            if keys.ndim != 2 or keys.shape[1] != 2:
                raise ValueError("keys trong file model phải có shape (M, 2).")
            if destinations.ndim != 1 or counts.ndim != 1:
                raise ValueError("destinations và counts trong file model phải là mảng 1 chiều.")
            if not (len(keys) == len(destinations) == len(counts)):
                raise ValueError("keys, destinations và counts phải có cùng độ dài.")
            if not (
                np.issubdtype(keys.dtype, np.integer)
                and np.issubdtype(destinations.dtype, np.integer)
                and np.issubdtype(counts.dtype, np.integer)
            ):
                raise ValueError("keys, destinations và counts phải có kiểu số nguyên.")

            model.count_sa = count_sa.astype(np.int64, copy=True)
            model.reward_model = reward_model.astype(np.float64, copy=True)
            model.terminal_counts = terminal_counts.astype(np.int64, copy=True)
            model.reward_sum = model.reward_model * model.count_sa
            model.n_samples = int(data["n_samples"].item())

            restored: dict[tuple[int, int], dict[int, int]] = {}
            for (s_val, a_val), d_val, c_val in zip(
                keys.tolist(), destinations.tolist(), counts.tolist()
            ):
                if not (0 <= s_val < model.n_states and 0 <= a_val < model.n_actions):
                    raise ValueError(
                        f"Cặp (state={s_val}, action={a_val}) trong file model nằm ngoài miền hợp lệ."
                    )
                if not 0 <= d_val <= model.terminal_state:
                    raise ValueError(
                        f"destination={d_val} trong file model nằm ngoài miền [0, {model.terminal_state}]."
                    )
                if c_val <= 0:
                    raise ValueError(
                        f"Transition count phải dương, nhận được {c_val} ở {(s_val, a_val)} -> {d_val}."
                    )
                pair = (s_val, a_val)
                row = restored.setdefault(pair, {})
                if d_val in row:
                    raise ValueError(f"Bị trùng cạnh transition {pair} -> {d_val} trong file model.")
                row[d_val] = c_val

            model.transitions = restored
            model.is_fitted = True
            model._validate_loaded_state()
            return model

    def save(self, path: str | Path) -> None:
        self._check_fitted()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        keys, destinations, counts = [], [], []
        for pair in sorted(self.transitions):
            row = self.transitions[pair]
            for destination in sorted(row):
                keys.append(pair)
                destinations.append(destination)
                counts.append(row[destination])
        np.savez_compressed(
            out_path,
            n_states=np.asarray(self.n_states, dtype=np.int64),
            n_actions=np.asarray(self.n_actions, dtype=np.int64),
            gamma=np.asarray(self.gamma, dtype=np.float64),
            n_samples=np.asarray(self.n_samples, dtype=np.int64),
            count_sa=self.count_sa,
            reward_model=self.reward_model,
            terminal_counts=self.terminal_counts,
            keys=np.asarray(keys, dtype=np.int64).reshape(-1, 2),
            destinations=np.asarray(destinations, dtype=np.int64),
            counts=np.asarray(counts, dtype=np.int64),
        )

    def is_visited(self, state: int, action: int) -> bool:
        self._check_fitted()
        s_i, a_i = self._validate_pair(state, action)
        return bool(self.count_sa[s_i, a_i] > 0)

    def transition_probability(self, state: int, action: int, next_state: int) -> float:
        self._check_fitted()
        s_i, a_i = self._validate_pair(state, action)
        d_i = self._validate_destination(next_state)
        denominator = int(self.count_sa[s_i, a_i])
        if denominator == 0:
            return 0.0
        return self.transitions.get((s_i, a_i), {}).get(d_i, 0) / denominator

    def get_transitions(self, state: int, action: int) -> list[tuple[int, float]]:
        self._check_fitted()
        s_i, a_i = self._validate_pair(state, action)
        denominator = int(self.count_sa[s_i, a_i])
        if denominator == 0:
            return []
        row = self.transitions[(s_i, a_i)]
        return [(dest, row[dest] / denominator) for dest in sorted(row)]

    def get_transition_dict(self, state: int, action: int) -> dict[int, float]:
        self._check_fitted()
        s_i, a_i = self._validate_pair(state, action)
        denominator = int(self.count_sa[s_i, a_i])
        if denominator == 0:
            return {}
        return {dest: count / denominator for dest, count in self.transitions[(s_i, a_i)].items()}

    def iter_visited_pairs(self) -> Iterable[tuple[int, int, float, dict[int, float]]]:
        """Duyệt nhanh toàn bộ cặp đã thăm: (state, action, R_hat, {dest: P_hat})."""
        self._check_fitted()
        for (state, action), row in self.transitions.items():
            denom = float(self.count_sa[state, action])
            reward = float(self.reward_model[state, action])
            probs = {dest: count / denom for dest, count in row.items()}
            yield state, action, reward, probs

    def get_reward(self, state: int, action: int, strict: bool = False) -> float:
        """Trả về R_hat(s, a). Đặt strict=True nếu muốn báo lỗi khi (s, a) chưa thăm."""
        self._check_fitted()
        s_i, a_i = self._validate_pair(state, action)
        if strict and self.count_sa[s_i, a_i] == 0:
            raise KeyError(f"Cặp (s={s_i}, a={a_i}) chưa từng có mẫu.")
        return float(self.reward_model[s_i, a_i])

    def unvisited_pairs(self) -> list[tuple[int, int]]:
        self._check_fitted()
        return [(int(s), int(a)) for s, a in np.argwhere(self.count_sa == 0)]

    def transition_row_sum(self, state: int, action: int) -> float:
        return sum(prob for _, prob in self.get_transitions(state, action))

    def summary(self) -> dict[str, int | float]:
        self._check_fitted()
        visited_mask = self.count_sa > 0
        visited = int(np.count_nonzero(visited_mask))
        total = self.n_states * self.n_actions
        edges = sum(len(row) for row in self.transitions.values())
        max_branch = max((len(row) for row in self.transitions.values()), default=0)

        ge5_count = 0
        stochastic_ge5 = 0
        entropy_bits_sum = 0.0
        for (state, action), row in self.transitions.items():
            cnt = int(self.count_sa[state, action])
            if cnt >= 5:
                ge5_count += 1
                if len(row) > 1:
                    stochastic_ge5 += 1
                probs = (c / cnt for c in row.values())
                entropy_bits_sum += -sum(p * math.log2(p) for p in probs)

        return {
            "n_states": self.n_states,
            "n_actions": self.n_actions,
            "n_model_states": self.n_model_states,
            "terminal_state": self.terminal_state,
            "gamma": self.gamma,
            "n_samples": self.n_samples,
            "visited_source_states": int(np.count_nonzero(self.count_sa.sum(axis=1))),
            "states_with_all_actions": int(np.count_nonzero(self.count_sa.min(axis=1) > 0)),
            "visited_state_action_pairs": visited,
            "total_state_action_pairs": total,
            "state_action_coverage": visited / total,
            "unvisited_state_action_pairs": total - visited,
            "pairs_1_to_4": int(np.count_nonzero(visited_mask & (self.count_sa < 5))),
            "pairs_5_to_29": int(np.count_nonzero((self.count_sa >= 5) & (self.count_sa < 30))),
            "pairs_30_plus": int(np.count_nonzero(self.count_sa >= 30)),
            "n_terminal_transitions": int(self.terminal_counts.sum()),
            "observed_transition_edges": edges,
            "avg_branching_factor": edges / visited if visited > 0 else 0.0,
            "max_branching_factor": max_branch,
            "pairs_ge5": ge5_count,
            "stochastic_pairs_ge5": stochastic_ge5,
            "stochastic_pair_rate_ge5": stochastic_ge5 / ge5_count if ge5_count > 0 else float("nan"),
            "mean_entropy_bits_ge5": entropy_bits_sum / ge5_count if ge5_count > 0 else float("nan"),
        }

    def evaluate_on_transitions(
        self,
        s_idx: Any,
        a: Any,
        r: Any,
        s_next_idx: Any,
        terminated: Any,
        eps: float = 1e-12,
    ) -> dict[str, int | float]:
        """Đo chất lượng dự đoán của model trên tập transition kiểm thử (held-out)."""
        self._check_fitted()
        if eps <= 0:
            raise ValueError("eps phải dương.")
        s_arr, a_arr, r_arr, ns_arr, term_arr = _validate_transition_arrays(
            s_idx, a, r, s_next_idx, terminated, self.n_states, self.n_actions
        )
        n = int(len(s_arr))
        covered = 0
        unseen_edge = 0
        top1_hits = 0
        prob_sum = 0.0
        nll_sum = 0.0
        term_hits = 0
        term_brier_sum = 0.0
        reward_abs_err_sum = 0.0

        for s_val, a_val, r_val, ns_val, t_val in zip(
            s_arr.tolist(), a_arr.tolist(), r_arr.tolist(), ns_arr.tolist(), term_arr.tolist()
        ):
            cnt = int(self.count_sa[s_val, a_val])
            if cnt == 0:
                continue
            covered += 1
            dest = self.terminal_state if t_val else ns_val
            row = self.transitions[(s_val, a_val)]
            denom = float(cnt)
            p_true = row.get(dest, 0) / denom
            if dest not in row:
                unseen_edge += 1
            prob_sum += p_true
            nll_sum += -math.log(max(p_true, eps))

            # Tie-break tất định theo destination nhỏ nhất
            pred_dest = max(row.items(), key=lambda kv: (kv[1], -kv[0]))[0]
            if pred_dest == dest:
                top1_hits += 1

            p_term = float(self.terminal_counts[s_val, a_val]) / denom
            if (p_term >= 0.5) == t_val:
                term_hits += 1
            term_brier_sum += (p_term - (1.0 if t_val else 0.0)) ** 2
            reward_abs_err_sum += abs(float(self.reward_model[s_val, a_val]) - r_val)

        if covered == 0:
            nan = float("nan")
            return {
                "n_test_samples": n,
                "covered_samples": 0,
                "unvisited_samples": n,
                "pair_coverage_rate": 0.0,
                "unseen_edge_count": 0,
                "unseen_edge_rate_on_covered": nan,
                "top1_acc_on_covered": nan,
                "top1_acc_overall": 0.0,
                "mean_prob_true_next": nan,
                "mean_nll_on_covered": nan,
                "terminal_acc_on_covered": nan,
                "terminal_brier_on_covered": nan,
                "reward_mae_on_covered": nan,
            }

        return {
            "n_test_samples": n,
            "covered_samples": covered,
            "unvisited_samples": n - covered,
            "pair_coverage_rate": covered / n,
            "unseen_edge_count": unseen_edge,
            "unseen_edge_rate_on_covered": unseen_edge / covered,
            "top1_acc_on_covered": top1_hits / covered,
            "top1_acc_overall": top1_hits / n,
            "mean_prob_true_next": prob_sum / covered,
            "mean_nll_on_covered": nll_sum / covered,
            "terminal_acc_on_covered": term_hits / covered,
            "terminal_brier_on_covered": term_brier_sum / covered,
            "reward_mae_on_covered": reward_abs_err_sum / covered,
        }

    def _validate_pair(self, state: int, action: int) -> tuple[int, int]:
        if isinstance(state, (bool, np.bool_)) or not isinstance(state, (int, np.integer)):
            raise IndexError(f"state phải là số nguyên, nhận được {state!r}.")
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)):
            raise IndexError(f"action phải là số nguyên, nhận được {action!r}.")
        s_i, a_i = int(state), int(action)
        if not 0 <= s_i < self.n_states:
            raise IndexError(f"state={s_i} nằm ngoài miền [0, {self.n_states - 1}].")
        if not 0 <= a_i < self.n_actions:
            raise IndexError(f"action={a_i} nằm ngoài miền [0, {self.n_actions - 1}].")
        return s_i, a_i

    def _validate_destination(self, destination: int) -> int:
        if isinstance(destination, (bool, np.bool_)) or not isinstance(destination, (int, np.integer)):
            raise IndexError(f"next_state phải là số nguyên, nhận được {destination!r}.")
        d_i = int(destination)
        if not 0 <= d_i <= self.terminal_state:
            raise IndexError(f"next_state={d_i} nằm ngoài miền [0, {self.terminal_state}].")
        return d_i

    def _validate_loaded_state(self) -> None:
        expected_shape = (self.n_states, self.n_actions)
        if self.count_sa.shape != expected_shape or self.reward_model.shape != expected_shape:
            raise ValueError("Kích thước mảng trong file model không hợp lệ.")
        if self.terminal_counts.shape != expected_shape:
            raise ValueError("Kích thước terminal_counts không hợp lệ.")
        if np.any(self.count_sa < 0) or np.any(self.terminal_counts < 0):
            raise ValueError("count_sa và terminal_counts không được âm.")
        if np.any(self.terminal_counts > self.count_sa):
            raise ValueError("terminal_counts vượt quá count_sa.")
        if not np.isfinite(self.reward_model).all():
            raise ValueError("reward_model chứa NaN hoặc vô cực.")
        if np.any(self.reward_model[self.count_sa == 0] != 0.0):
            raise ValueError("Cặp chưa thăm phải có reward_model == 0.0.")

        expected_pairs = {(int(s), int(a)) for s, a in np.argwhere(self.count_sa > 0)}
        if set(self.transitions.keys()) != expected_pairs:
            raise ValueError("Tập cặp (s, a) trong transitions không khớp count_sa > 0.")

        for (state, action), row in self.transitions.items():
            if not (0 <= state < self.n_states and 0 <= action < self.n_actions):
                raise ValueError(f"Cặp {(state, action)} nằm ngoài miền hợp lệ.")
            total_count = 0
            for dest, count in row.items():
                if not 0 <= dest <= self.terminal_state:
                    raise ValueError(f"destination={dest} nằm ngoài miền [0, {self.terminal_state}].")
                if count <= 0:
                    raise ValueError(f"Count không dương ở {(state, action)} -> {dest}.")
                total_count += count
            if total_count != int(self.count_sa[state, action]):
                raise ValueError(f"Tổng transition counts không khớp count_sa tại {(state, action)}.")
            if row.get(self.terminal_state, 0) != int(self.terminal_counts[state, action]):
                raise ValueError(f"terminal_counts không khớp cạnh vào terminal_state tại {(state, action)}.")

        total_samples = int(self.count_sa.sum())
        if total_samples <= 0 or total_samples != self.n_samples:
            raise ValueError("n_samples không khớp tổng count_sa.")

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("Cần gọi fit(), fit_arrays(), from_npz() hoặc from_csv() trước khi dùng model.")


def compare_sample_sizes_arrays(
    s_idx: Any,
    a: Any,
    r: Any,
    s_next_idx: Any,
    terminated: Any,
    sample_sizes: Iterable[int],
    n_states: int,
    n_actions: int = 2,
    gamma: float = 0.99,
    episodes: Any = None,
    seed: int = 42,
) -> list[dict[str, float | int]]:
    """So sánh các mốc kích thước mẫu liền kề bằng Total Variation (TV) distance.

    Truyền `episodes` để xáo trộn theo đơn vị episode (tránh cắt ngay ranh giới đổi chính sách).
    """
    s_arr, a_arr, r_arr, ns_arr, term_arr = _validate_transition_arrays(
        s_idx, a, r, s_next_idx, terminated, n_states, n_actions
    )
    if episodes is not None:
        ep_arr = np.asarray(episodes)
        if len(ep_arr) != len(s_arr):
            raise ValueError("episodes phải có cùng độ dài với mảng transition.")
        order = _shuffle_order_by_episode(ep_arr, seed=seed)
        s_arr = s_arr[order]
        a_arr = a_arr[order]
        r_arr = r_arr[order]
        ns_arr = ns_arr[order]
        term_arr = term_arr[order]

    sizes = sorted(set(int(v) for v in sample_sizes))
    if not sizes:
        raise ValueError("sample_sizes không được rỗng.")
    n_total = len(s_arr)
    for size in sizes:
        if size <= 0 or size > n_total:
            raise ValueError(f"sample_size={size} phải nằm trong [1, {n_total}].")

    results: list[dict[str, float | int]] = []
    previous: ModelBasedMDP | None = None
    for size in sizes:
        current = ModelBasedMDP(n_states, n_actions, gamma).fit_arrays(
            s_arr[:size], a_arr[:size], r_arr[:size], ns_arr[:size], term_arr[:size]
        )
        cur_summary = current.summary()
        report: dict[str, float | int] = {
            "sample_size": size,
            "visited_source_states": cur_summary["visited_source_states"],
            "visited_pairs": cur_summary["visited_state_action_pairs"],
            "state_action_coverage": cur_summary["state_action_coverage"],
            "observed_edges": cur_summary["observed_transition_edges"],
        }
        if previous is None:
            report["common_pairs"] = 0
            report["mean_abs_reward_change"] = float("nan")
            report["mean_tv_change"] = float("nan")
            report["max_tv_change"] = float("nan")
        else:
            common = np.argwhere((previous.count_sa > 0) & (current.count_sa > 0))
            report["common_pairs"] = int(len(common))
            if len(common) == 0:
                report["mean_abs_reward_change"] = float("nan")
                report["mean_tv_change"] = float("nan")
                report["max_tv_change"] = float("nan")
            else:
                reward_diffs: list[float] = []
                tv_diffs: list[float] = []
                for s_val, a_val in common.tolist():
                    pair = (s_val, a_val)
                    reward_diffs.append(
                        abs(float(current.reward_model[pair] - previous.reward_model[pair]))
                    )
                    prev_row = previous.transitions[pair]
                    curr_row = current.transitions[pair]
                    denom_prev = float(previous.count_sa[pair])
                    denom_curr = float(current.count_sa[pair])
                    dests = prev_row.keys() | curr_row.keys()
                    tv = 0.5 * sum(
                        abs(curr_row.get(d, 0) / denom_curr - prev_row.get(d, 0) / denom_prev)
                        for d in dests
                    )
                    tv_diffs.append(tv)
                report["mean_abs_reward_change"] = float(np.mean(reward_diffs))
                report["mean_tv_change"] = float(np.mean(tv_diffs))
                report["max_tv_change"] = float(np.max(tv_diffs))
        results.append(report)
        previous = current
    return results


def compare_sample_sizes(
    samples: Iterable[Any],
    sample_sizes: Iterable[int],
    n_states: int,
    n_actions: int = 2,
    gamma: float = 0.99,
) -> list[dict[str, float | int]]:
    """Wrapper tiện ích cho iterable các Transition, dict hoặc tuple."""
    parsed = [_as_transition(item) for item in samples]
    if not parsed:
        raise ValueError("Dataset rỗng.")
    return compare_sample_sizes_arrays(
        np.asarray([t.state for t in parsed], dtype=np.int64),
        np.asarray([t.action for t in parsed], dtype=np.int64),
        np.asarray([t.reward for t in parsed], dtype=np.float64),
        np.asarray([t.next_state for t in parsed], dtype=np.int64),
        np.asarray([t.terminated for t in parsed], dtype=np.bool_),
        sample_sizes=sample_sizes,
        n_states=n_states,
        n_actions=n_actions,
        gamma=gamma,
    )