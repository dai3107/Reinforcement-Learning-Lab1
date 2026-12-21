"""Kiểm thử mã hóa trạng thái và dữ liệu chuyển của CartPole-v1."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from discretizer import encode_state, decode_state, EDGES
from collect_transitions import FIELDS, collect, save_raw
from prepare_transitions import clean, counts, encode_batch, process


class TestCollection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = collect(20, 5, 42)

    def test_state_encoding_and_boundaries(self):
        self.assertEqual(self.raw["s_idx"][0], 5455)
        self.assertEqual(tuple(decode_state(5455)), (5, 4, 5, 5))
        edges = np.array(EDGES).T
        obs = np.vstack((edges, edges - 1e-10, edges + 1e-10,
                         [-100] * 4, [100] * 4, self.raw["obs"]))
        np.testing.assert_array_equal(encode_batch(obs), [encode_state(o) for o in obs])

    def test_reproducible(self):
        rerun = collect(20, 5, 42)
        for k in self.raw:
            np.testing.assert_array_equal(rerun[k], self.raw[k])

    def test_termination_and_truncation(self):
        d, keep, audit = clean(self.raw)
        self.assertTrue(keep.all())
        self.assertEqual(audit["episodes"], 25)
        time_only = self.raw["truncated"] & ~self.raw["terminated"]
        self.assertTrue(time_only.any())
        self.assertFalse(d["terminated"][time_only].any())
        self.assertTrue(d["terminated"].any())
        self.assertTrue((d["r"][d["terminated"]] == 1).all())

    def test_both_flags_are_legal(self):
        raw = {k: v.copy() for k, v in self.raw.items()}
        i = np.flatnonzero(raw["truncated"])[0]
        raw["next_obs"][i, 2] = 0.22
        raw["s_next_idx"][i] = encode_state(raw["next_obs"][i])
        raw["terminated"][i] = True
        self.assertTrue(clean(raw)[1].all())

    def test_bad_episode_quarantined(self):
        for field, value in [("a", 2), ("r", np.nan), ("step", 9), ("s_idx", -1),
                             ("s_next_idx", 10000), ("obs", np.inf), ("next_obs", 0.0),
                             ("terminated", True), ("truncated", True), ("guided", True)]:
            with self.subTest(field=field):
                raw = {k: v.copy() for k, v in self.raw.items()}
                raw[field][1] = value
                _, keep, audit = clean(raw)
                self.assertEqual(audit["rejected_episodes"], [0])
                np.testing.assert_array_equal(keep, raw["episode"] != 0)

    def test_repeated_transitions_count(self):
        d, _, _ = clean(self.raw)
        self.assertEqual(len(d["a"]), len(self.raw["a"]))
        self.assertGreater(counts(d["s_idx"], d["a"])[5455, 0], 1)
        self.assertEqual(counts(d["s_idx"], d["a"]).sum(), len(d["a"]))

    def test_bad_schema_or_empty(self):
        with self.assertRaises(ValueError):
            collect(0, 0)
        with self.assertRaises(ValueError):
            clean({**self.raw, "terminated": self.raw["terminated"].astype(int)})
        with self.assertRaises(ValueError):
            clean({**self.raw, "a": self.raw["a"][:-1]})

    def test_roundtrip(self):
        for normal, extra in [(10, 2), (5, 0), (0, 3)]:
            with TemporaryDirectory() as temp:
                folder = Path(temp)
                save_raw(folder, normal, extra, 42)
                report = process(folder)
                with np.load(folder / "transitions_clean.npz", allow_pickle=False) as data:
                    self.assertEqual(tuple(data.files), FIELDS)
                    table = counts(data["s_idx"], data["a"])
                    self.assertEqual(report["combined"]["rows"], table.sum())
                    self.assertEqual(report["combined"]["pairs"], np.count_nonzero(table))
                    self.assertEqual(report["combined"]["episodes"], normal + extra)
                    csv = np.loadtxt(folder / "state_counts.csv", delimiter=",", skiprows=1)
                    np.testing.assert_array_equal(table, csv[:, 1:3])


if __name__ == "__main__":
    unittest.main()
