import unittest

import cv2
import numpy as np

from head_pose import HeadPoseEstimator, classify_direction


class HeadDirectionTests(unittest.TestCase):
    def test_classifies_directions_at_configured_thresholds(self) -> None:
        self.assertEqual(classify_direction(18.0, 0.0), "Looking Left")
        self.assertEqual(classify_direction(-18.0, 0.0), "Looking Right")
        self.assertEqual(classify_direction(0.0, 15.0), "Looking Up")
        self.assertEqual(classify_direction(0.0, -15.0), "Looking Down")

    def test_ignores_small_natural_movements(self) -> None:
        self.assertEqual(
            classify_direction(17.9, -14.9, yaw_threshold=18, pitch_threshold=15),
            "Looking Straight",
        )

    def test_default_thresholds_reject_small_pose_noise(self) -> None:
        self.assertEqual(classify_direction(9.9, 0.0), "Looking Straight")
        self.assertEqual(classify_direction(10.0, 0.0), "Looking Left")
        self.assertEqual(classify_direction(0.0, 7.9), "Looking Straight")
        self.assertEqual(classify_direction(0.0, 8.0), "Looking Up")

    def test_stronger_vertical_angle_wins_over_minor_horizontal_noise(self) -> None:
        self.assertEqual(classify_direction(12.0, -16.0), "Looking Down")
        self.assertEqual(classify_direction(28.0, -9.0), "Looking Left")

    def test_five_degree_thresholds_can_be_selected_for_more_sensitivity(self) -> None:
        self.assertEqual(
            classify_direction(4.9, 0.0, yaw_threshold=5, pitch_threshold=5),
            "Looking Straight",
        )
        self.assertEqual(
            classify_direction(5.0, 0.0, yaw_threshold=5, pitch_threshold=5),
            "Looking Left",
        )
        self.assertEqual(
            classify_direction(0.0, -5.0, yaw_threshold=5, pitch_threshold=5),
            "Looking Down",
        )

    def test_rejects_non_positive_thresholds(self) -> None:
        with self.assertRaises(ValueError):
            classify_direction(0.0, 0.0, yaw_threshold=0.0)

    def test_pose_estimator_recovers_projected_head_directions(self) -> None:
        camera_matrix = np.array(
            [
                [640.0, 0.0, 320.0],
                [0.0, 640.0, 240.0],
                [0.0, 0.0, 1.0],
            ]
        )
        cases = (
            (7.0, 0.0, "Looking Left"),
            (-7.0, 0.0, "Looking Right"),
            (0.0, 7.0, "Looking Up"),
            (0.0, -7.0, "Looking Down"),
            (25.0, 0.0, "Looking Left"),
            (-25.0, 0.0, "Looking Right"),
            (0.0, 22.0, "Looking Up"),
            (0.0, -22.0, "Looking Down"),
        )

        for yaw, pitch, expected in cases:
            with self.subTest(expected=expected):
                rotation = np.radians([pitch, yaw, 0.0]).reshape(3, 1)
                translation = np.array([[0.0], [0.0], [1000.0]])
                image_points, _ = cv2.projectPoints(
                    HeadPoseEstimator._MODEL_POINTS,
                    rotation,
                    translation,
                    camera_matrix,
                    np.zeros((4, 1)),
                )
                landmarks = [(0, 0)] * 468
                for landmark_id, point in zip(
                    HeadPoseEstimator._LANDMARK_IDS,
                    image_points.reshape(-1, 2),
                ):
                    landmarks[landmark_id] = (
                        round(float(point[0])),
                        round(float(point[1])),
                    )

                pose = HeadPoseEstimator(smoothing=1.0).estimate(
                    tuple(landmarks), (480, 640, 3)
                )
                self.assertEqual(
                    classify_direction(
                        pose.yaw,
                        pose.pitch,
                        yaw_threshold=5.0 if abs(yaw) == 7.0 else 10.0,
                        pitch_threshold=5.0 if abs(pitch) == 7.0 else 8.0,
                    ),
                    expected,
                )


if __name__ == "__main__":
    unittest.main()
