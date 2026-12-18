import unittest
from unittest.mock import patch

import numpy as np

from face_detector import DetectedFace, FaceDetector


class FaceDetectorTests(unittest.TestCase):
    def test_draw_uses_only_face_oval_connections(self) -> None:
        detector = FaceDetector.__new__(FaceDetector)
        detector._face_oval = {(1, 3), (3, 5)}
        face = DetectedFace(
            bounding_box=(0, 0, 20, 20),
            landmarks=tuple((index, index + 1) for index in range(6)),
        )
        frame = np.zeros((24, 24, 3), dtype=np.uint8)

        with patch("face_detector.cv2.line") as draw_line:
            detector.draw(frame, face)

        drawn_edges = {
            (call.args[1], call.args[2])
            for call in draw_line.call_args_list
        }
        self.assertEqual(
            drawn_edges,
            {
                (face.landmarks[1], face.landmarks[3]),
                (face.landmarks[3], face.landmarks[5]),
            },
        )
        self.assertEqual(draw_line.call_count, 2)


if __name__ == "__main__":
    unittest.main()
