import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from snapshot_store import SnapshotStore


class SnapshotStoreTests(unittest.TestCase):
    def test_saves_readable_direction_snapshot_locally(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = SnapshotStore(Path(temporary_directory))
            frame = np.zeros((24, 32, 3), dtype=np.uint8)

            path = store.save(frame, "Looking Left")

            self.assertTrue(path.is_file())
            self.assertIn("looking_left", path.name)
            saved_frame = cv2.imread(str(path))
            self.assertIsNotNone(saved_frame)
            self.assertEqual(
                saved_frame.shape,
                (frame.shape[0], frame.shape[1] + store._PANEL_WIDTH, 3),
            )

    def test_saves_alert_name_and_direction_in_side_panel(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = SnapshotStore(Path(temporary_directory))
            frame = np.zeros((240, 320, 3), dtype=np.uint8)

            path = store.save(frame, "Looking Right", "Phone detected")

            saved_frame = cv2.imread(str(path))
            panel = saved_frame[:, frame.shape[1] :]
            white_text_pixels = np.count_nonzero(np.all(panel >= 240, axis=2))
            self.assertGreater(white_text_pixels, 0)


if __name__ == "__main__":
    unittest.main()
