import tempfile
import unittest
from pathlib import Path

from training.train import backup_existing_model


class TrainingBackupTests(unittest.TestCase):
    def test_existing_model_is_copied_to_a_unique_backup_before_overwrite(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "lane-following-model.pt"
            previous_model = b"previous checkpoint"
            model_path.write_bytes(previous_model)

            backup_path = backup_existing_model(model_path)

            self.assertIsNotNone(backup_path)
            self.assertNotEqual(backup_path, model_path)
            self.assertEqual(backup_path.read_bytes(), previous_model)
            model_path.write_bytes(b"new checkpoint")
            self.assertEqual(backup_path.read_bytes(), previous_model)

    def test_missing_model_does_not_create_backup(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "lane-following-model.pt"

            self.assertIsNone(backup_existing_model(model_path))
            self.assertEqual(list(Path(temp_dir).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
