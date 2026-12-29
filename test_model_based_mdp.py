"""Unit tests and optional integration checks for ModelBasedMDP."""
from __future__ import annotations

import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from model_based_mdp import ModelBasedMDP, Transition, compare_sample_sizes_arrays


class TestModelBasedMDP(unittest.TestCase):
    def test_fit_arrays_matches_fit_and_separates_terminal(self) -> None:
        samples = [
            Transition(5702, 0, 1.0, 5602, terminated=True, truncated=False),
            {"s_idx": 5702, "a": 0, "r": 1.0, "s_next_idx": 5602, "terminated": False},
            (5455, 0, 1.0, 5455, False, True),   # chỉ truncated -> không vào terminal_state
            (5455, 1, 1.0, 5465, True, True),    # đồng thời cả hai -> vào terminal_state
        ]
        m_fit = ModelBasedMDP(10_000, 2, 0.99).fit(samples)
        m_arr = ModelBasedMDP(10_000, 2, 0.99).fit_arrays(
            np.array([5702, 5702, 5455, 5455], dtype=np.int32),
            np.array([0, 0, 0, 1], dtype=np.int8),
            np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            np.array([5602, 5602, 5455, 5465], dtype=np.int32),
            np.array([True, False, False, True], dtype=np.bool_),
        )

        self.assertEqual(m_fit.n_samples, m_arr.n_samples)
        np.testing.assert_array_equal(m_fit.count_sa, m_arr.count_sa)
        np.testing.assert_array_equal(m_fit.terminal_counts, m_arr.terminal_counts)
        np.testing.assert_array_equal(m_fit.reward_model, m_arr.reward_model)
        self.assertEqual(m_fit.transitions, m_arr.transitions)

        self.assertEqual(m_arr.get_transitions(5702, 0), [(5602, 0.5), (10_000, 0.5)])
        self.assertEqual(m_arr.get_transitions(5455, 0), [(5455, 1.0)])
        self.assertEqual(m_arr.get_transitions(5455, 1), [(10_000, 1.0)])
        self.assertAlmostEqual(m_arr.transition_row_sum(5702, 0), 1.0)

    def test_from_npz_and_unvisited_pair(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "transitions_clean.npz"
            np.savez_compressed(
                path,
                s_idx=np.array([10, 10], dtype=np.int32),
                a=np.array([0, 0], dtype=np.int8),
                r=np.array([1.0, 1.0], dtype=np.float32),
                s_next_idx=np.array([11, 11], dtype=np.int32),
                terminated=np.array([False, True], dtype=np.bool_),
            )
            model = ModelBasedMDP.from_npz(path, n_states=20, n_actions=2, gamma=0.99)
            self.assertTrue(model.is_visited(10, 0))
            self.assertEqual(model.get_transitions(10, 0), [(11, 0.5), (20, 0.5)])
            self.assertEqual(model.get_transition_dict(10, 0), {11: 0.5, 20: 0.5})
            self.assertEqual(list(model.iter_visited_pairs()), [(10, 0, 1.0, {11: 0.5, 20: 0.5})])

            self.assertFalse(model.is_visited(10, 1))
            self.assertEqual(model.get_transitions(10, 1), [])
            self.assertEqual(model.transition_probability(10, 1, 11), 0.0)
            self.assertEqual(model.get_reward(10, 1), 0.0)
            with self.assertRaises(KeyError):
                model.get_reward(10, 1, strict=True)

            # Thiếu trường bắt buộc phải báo lỗi
            bad_path = Path(tmp) / "bad.npz"
            np.savez_compressed(bad_path, s_idx=np.array([0], dtype=np.int32))
            with self.assertRaises(ValueError):
                ModelBasedMDP.from_npz(bad_path, n_states=20)

    def test_save_load_roundtrip_and_corruption_checks(self) -> None:
        model = ModelBasedMDP(10, 2, 0.99).fit_arrays(
            np.array([0, 0, 2], dtype=np.int32),
            np.array([0, 0, 1], dtype=np.int8),
            np.array([1.0, 1.0, 1.0], dtype=np.float32),
            np.array([1, 1, 3], dtype=np.int32),
            np.array([False, True, False], dtype=np.bool_),
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.npz"
            model.save(path)
            loaded = ModelBasedMDP.load(path)
            np.testing.assert_array_equal(loaded.count_sa, model.count_sa)
            np.testing.assert_array_equal(loaded.terminal_counts, model.terminal_counts)
            np.testing.assert_array_equal(loaded.reward_model, model.reward_model)
            self.assertEqual(loaded.transitions, model.transitions)

            with np.load(path, allow_pickle=False) as f:
                raw = dict(f)

            def assert_corrupt_raises(mutated: dict) -> None:
                bad = Path(tmp) / "corrupt.npz"
                np.savez_compressed(bad, **mutated)
                with self.assertRaises(ValueError):
                    ModelBasedMDP.load(bad)

            # destination âm
            m1 = {k: v.copy() for k, v in raw.items()}
            m1["destinations"][0] = -1
            assert_corrupt_raises(m1)

            # destination vượt terminal_state
            m2 = {k: v.copy() for k, v in raw.items()}
            m2["destinations"][0] = 11
            assert_corrupt_raises(m2)

            # trùng cạnh transition
            m3 = {k: v.copy() for k, v in raw.items()}
            m3["keys"] = np.vstack([m3["keys"], m3["keys"][0]])
            m3["destinations"] = np.append(m3["destinations"], m3["destinations"][0])
            m3["counts"] = np.append(m3["counts"], 1)
            assert_corrupt_raises(m3)

            # terminal_counts > count_sa
            m4 = {k: v.copy() for k, v in raw.items()}
            m4["terminal_counts"][0, 0] = 3
            assert_corrupt_raises(m4)

            # NaN trong reward_model
            m5 = {k: v.copy() for k, v in raw.items()}
            m5["reward_model"][0, 0] = np.nan
            assert_corrupt_raises(m5)

            # cạnh transition giả ở cặp chưa thăm
            m6 = {k: v.copy() for k, v in raw.items()}
            m6["keys"] = np.vstack([m6["keys"], [[5, 0]]])
            m6["destinations"] = np.append(m6["destinations"], 6)
            m6["counts"] = np.append(m6["counts"], 1)
            assert_corrupt_raises(m6)

    def test_strict_validation_and_done_not_aliased(self) -> None:
        with self.assertRaises(ValueError):
            ModelBasedMDP(True, 2, 0.99)
        with self.assertRaises(ValueError):
            ModelBasedMDP(5, 2, 0.99).fit([])
        with self.assertRaises(ValueError):
            ModelBasedMDP(5, 2, 0.99).fit([(True, 0, 1.0, 1, False)])
        with self.assertRaises(ValueError):
            ModelBasedMDP(5, 2, 0.99).fit_arrays(
                np.array([0], dtype=np.int32),
                np.array([0], dtype=np.int8),
                np.array([1.0], dtype=np.float32),
                np.array([1], dtype=np.int32),
                np.array([1], dtype=np.int32),  # không phải bool
            )

        # Cột "done" không được tự ánh xạ thành terminated
        m = ModelBasedMDP(5, 2, 0.99).fit([{"s": 0, "a": 0, "r": 1.0, "s_next": 1, "done": True}])
        self.assertEqual(m.get_transitions(0, 0), [(1, 1.0)])
        self.assertEqual(int(m.terminal_counts[0, 0]), 0)

        with self.assertRaises(IndexError):
            m.transition_probability(0, 0, -1)
        with self.assertRaises(IndexError):
            m.transition_probability(0, 0, 6)

    def test_compare_sample_sizes_tv_and_episode_shuffle(self) -> None:
        s = np.array([0, 0, 0, 0], dtype=np.int32)
        a = np.array([0, 0, 0, 0], dtype=np.int8)
        r = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        ns = np.array([1, 2, 1, 1], dtype=np.int32)
        term = np.array([False, False, False, False], dtype=np.bool_)
        res = compare_sample_sizes_arrays(s, a, r, ns, term, sample_sizes=[2, 4], n_states=5)
        self.assertTrue(math.isnan(res[0]["mean_tv_change"]))
        # P_prev={1:0.5, 2:0.5}, P_curr={1:0.75, 2:0.25} -> TV = 0.5*(0.25+0.25) = 0.25
        self.assertAlmostEqual(res[1]["mean_tv_change"], 0.25)
        self.assertAlmostEqual(res[1]["max_tv_change"], 0.25)
        self.assertEqual(res[1]["mean_abs_reward_change"], 0.0)

        # Kiểm tra xáo trộn giữ nguyên từng episode (mỗi episode 2 bước ở cùng 1 state)
        s_ep = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
        a_ep = np.zeros(6, dtype=np.int8)
        r_ep = np.ones(6, dtype=np.float32)
        ns_ep = s_ep.copy()
        t_ep = np.zeros(6, dtype=np.bool_)
        eps = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
        r1 = compare_sample_sizes_arrays(s_ep, a_ep, r_ep, ns_ep, t_ep, [2, 4, 6], 5, episodes=eps, seed=7)
        r2 = compare_sample_sizes_arrays(s_ep, a_ep, r_ep, ns_ep, t_ep, [2, 4, 6], 5, episodes=eps, seed=7)
        self.assertEqual(r1[0]["visited_source_states"], 1)
        self.assertEqual(r1[1]["visited_source_states"], 2)
        self.assertEqual(r1[2]["visited_source_states"], 3)
        self.assertEqual(r1[0]["visited_pairs"], r2[0]["visited_pairs"])

    def test_evaluate_on_transitions(self) -> None:
        model = ModelBasedMDP(20, 2, 0.99).fit_arrays(
            np.array([0, 0, 0, 0], dtype=np.int32),
            np.array([0, 0, 0, 0], dtype=np.int8),
            np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            np.array([1, 1, 1, 10], dtype=np.int32),
            np.array([False, False, False, False], dtype=np.bool_),
        )
        metrics = model.evaluate_on_transitions(
            np.array([0, 0, 1], dtype=np.int32),
            np.array([0, 0, 0], dtype=np.int8),
            np.array([1.0, 1.0, 1.0], dtype=np.float32),
            np.array([1, 2, 2], dtype=np.int32),
            np.array([False, False, False], dtype=np.bool_),
        )
        self.assertEqual(metrics["n_test_samples"], 3)
        self.assertEqual(metrics["covered_samples"], 2)
        self.assertEqual(metrics["unvisited_samples"], 1)
        self.assertAlmostEqual(metrics["pair_coverage_rate"], 2 / 3)
        self.assertEqual(metrics["unseen_edge_count"], 1)
        self.assertAlmostEqual(metrics["unseen_edge_rate_on_covered"], 0.5)
        self.assertAlmostEqual(metrics["top1_acc_on_covered"], 0.5)
        self.assertAlmostEqual(metrics["top1_acc_overall"], 1 / 3)
        self.assertAlmostEqual(metrics["mean_prob_true_next"], 0.375)
        self.assertAlmostEqual(metrics["terminal_brier_on_covered"], 0.0)
        self.assertAlmostEqual(metrics["reward_mae_on_covered"], 0.0)

    @unittest.skipUnless(
        Path("data/cartpole/transitions_clean.npz").exists(),
        "Bỏ qua test tích hợp vì chưa có data/cartpole/transitions_clean.npz",
    )
    def test_integration_with_duyen_dataset(self) -> None:
        model = ModelBasedMDP.from_npz("data/cartpole/transitions_clean.npz", n_states=10_000, n_actions=2, gamma=0.99)
        self.assertGreater(model.n_samples, 0)
        for pair in model.transitions:
            self.assertAlmostEqual(model.transition_row_sum(*pair), 1.0, places=12)
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "cartpole_mdp_model.npz"
            model.save(out)
            reloaded = ModelBasedMDP.load(out)
            self.assertEqual(reloaded.transitions, model.transitions)


if __name__ == "__main__":
    unittest.main()