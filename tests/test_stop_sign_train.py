import tempfile
import unittest
from pathlib import Path

from PIL import Image

from training.dataset import STOP_SIGN_CLASSES, load_stop_sign_dataset


def _write_image(path, color):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 6), color).save(path)


class StopSignDatasetTests(unittest.TestCase):
    def test_load_split_balances_classes_and_uses_seeded_split(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            for i in range(10):
                _write_image(data_dir / "stop" / f"s{i}.jpg", (255, 0, 0))
            for i in range(10):
                _write_image(data_dir / "no-stop" / f"n{i}.jpg", (0, 0, 255))

            train_ds, val_ds = load_stop_sign_dataset(data_dir, val_fraction=0.2, seed=7)

            self.assertEqual(len(train_ds), 16)
            self.assertEqual(len(val_ds), 4)

            # Every image appears exactly once across the two splits.
            all_paths = [Path(p) for p in list(train_ds.image_paths) + list(val_ds.image_paths)]
            self.assertEqual(len(all_paths), 20)
            self.assertEqual(len(set(all_paths)), 20)

            # Class labels are consistent with folder names.
            for path, label in zip(train_ds.image_paths, train_ds.labels):
                expected = STOP_SIGN_CLASSES.index("stop" if "stop" in path.parent.name else "no-stop")
                if path.parent.name == "stop":
                    self.assertEqual(label, 1)
                else:
                    self.assertEqual(label, 0)

    def test_same_seed_yields_identical_split(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            for i in range(8):
                _write_image(data_dir / "stop" / f"s{i}.jpg", (255, 0, 0))
                _write_image(data_dir / "no-stop" / f"n{i}.jpg", (0, 0, 255))

            train_a, val_a = load_stop_sign_dataset(data_dir, seed=3)
            train_b, val_b = load_stop_sign_dataset(data_dir, seed=3)

            self.assertEqual(
                [str(p) for p in train_a.image_paths],
                [str(p) for p in train_b.image_paths],
            )
            self.assertEqual(val_a.labels, val_b.labels)

    def test_missing_class_folder_raises_helpful_error(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            (data_dir / "stop").mkdir()
            with self.assertRaisesRegex(RuntimeError, "record_stop_sign_data"):
                load_stop_sign_dataset(data_dir)

    def test_empty_class_folder_raises_helpful_error(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            (data_dir / "stop").mkdir()
            (data_dir / "no-stop").mkdir()
            with self.assertRaisesRegex(RuntimeError, "record_stop_sign_data"):
                load_stop_sign_dataset(data_dir)


if __name__ == "__main__":
    unittest.main()
