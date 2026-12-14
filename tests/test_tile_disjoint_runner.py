"""Unit tests for source-tile preflight; no image loading or model training.

Copy to tests/test_tile_disjoint_runner.py, then run:
    python -m unittest discover -s tests -p test_tile_disjoint_runner.py
"""
from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "research/tile_disjoint/train_tile_disjoint_resnet18.py"
SPEC = importlib.util.spec_from_file_location("tile_disjoint_runner", RUNNER)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class TestTileDisjointPreflight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.classes = list(runner.CLASS_KEYS)
        train_counts = [3471, 3486, 3479, 3526, 3424]
        val_counts = [738, 787, 763, 748, 767]
        test_counts = [791, 727, 758, 726, 809]
        train_groups = [174, 180, 170, 174, 174]
        val_groups = [37, 39, 36, 38, 37]
        test_groups = [38, 38, 37, 37, 37]
        idx_by_split = {k: [] for k in ("train_idx", "val_idx", "test_idx")}
        rows, group_id = [], 0
        for class_i, class_name in enumerate(cls.classes):
            index = class_i * 5000
            for split, part, count, n_groups in (
                ("train_idx", "train", train_counts[class_i], train_groups[class_i]),
                ("val_idx", "validation", val_counts[class_i], val_groups[class_i]),
                ("test_idx", "test", test_counts[class_i], test_groups[class_i]),
            ):
                for i in range(count):
                    idx_by_split[split].append(index)
                    rows.append((index, f"{class_name}/{class_name}_{index}",
                                 class_name, group_id + i % n_groups, part))
                    index += 1
                group_id += n_groups
        assert group_id == 1246
        cls.frame = pd.DataFrame(rows, columns=(
            "original_index", "join_key", "label", "group_id", "partition"))
        cls.csv = cls.root / "assignments.csv"
        cls.frame.to_csv(cls.csv, index=False)
        cls.npz = cls.root / "split.npz"
        np.savez_compressed(cls.npz, **idx_by_split)
        cls.labels = np.repeat(np.arange(5), 5000)
        cls.keys = cls.frame.sort_values("original_index")["join_key"].tolist()
        cls.fake_paths = [Path("/no-image-needed") / (k + ".jpeg") for k in cls.keys]

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.frame.to_csv(self.csv, index=False)
        self.paths_patch = patch.object(runner, "find_paths", return_value=(
            self.fake_paths, self.labels, self.keys))
        self.paths_patch.start()

    def tearDown(self):
        self.paths_patch.stop()

    def test_valid_25000_indices_and_disjoint_tiles(self):
        _, _, ix, details = runner.check_inputs(Path("/not-used"), self.npz, self.csv)
        self.assertEqual([len(ix[k]) for k in ix], [17386, 3803, 3811])
        self.assertEqual(details["tile_groups"], 1246)
        self.assertEqual(details["tile_groups_crossing_partitions"], 0)

    def test_filename_mapping_tampering_rejected(self):
        tampered = self.frame.copy()
        tampered.loc[0, "join_key"] = "incorrect_filename"
        tampered.to_csv(self.csv, index=False)
        with self.assertRaisesRegex(ValueError, "Filename/index mapping"):
            runner.check_inputs(Path("/not-used"), self.npz, self.csv)

    def test_same_class_cross_partition_group_rejected(self):
        tampered = self.frame.copy()
        # First training and validation rows for the same tissue class.
        tampered.loc[0, "group_id"] = tampered.loc[3471, "group_id"]
        tampered.to_csv(self.csv, index=False)
        with self.assertRaisesRegex(ValueError, "Source-tile overlap"):
            runner.check_inputs(Path("/not-used"), self.npz, self.csv)

    def test_original_staged_finetuning_boundaries(self):
        self.assertEqual([runner.get_stage(i, 50) for i in (0, 5, 6, 7, 8)], [
            ("head", 0), ("head", 5), ("final_block", 0),
            ("final_block", 1), ("final_block", 2)])


if __name__ == "__main__":
    unittest.main()
