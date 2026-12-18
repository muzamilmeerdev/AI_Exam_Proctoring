"""Head-pose estimation using facial landmarks and OpenCV solvePnP."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class HeadPose:
    """Yaw, pitch, and roll angles in degrees."""

    yaw: float
    pitch: float
    roll: float


class HeadPoseEstimator:
    """Estimate smoothed head orientation from a MediaPipe face mesh."""

    # Corresponding model points: nose, chin, outer eye corners, and mouth corners.
    _LANDMARK_IDS = (1, 152, 33, 263, 61, 291)
    _MODEL_POINTS = np.array(
        [
            (0.0, 0.0, 0.0),
            (0.0, 330.0, -65.0),
            (-225.0, -170.0, -135.0),
            (225.0, -170.0, -135.0),
            (-150.0, 150.0, -125.0),
            (150.0, 150.0, -125.0),
        ],
        dtype=np.float64,
    )

    def __init__(self, smoothing: float = 0.65) -> None:
        if not 0.0 < smoothing <= 1.0:
            raise ValueError("smoothing must be greater than 0 and at most 1")
        self._smoothing = smoothing
        self._smoothed_angles: tuple[float, float, float] | None = None

    def estimate(
        self, landmarks: tuple[tuple[int, int], ...], frame_shape: tuple[int, ...]
    ) -> HeadPose:
        """Estimate smoothed yaw, pitch, and roll for one face."""
        if len(landmarks) <= max(self._LANDMARK_IDS):
            raise ValueError("Face mesh is missing required pose landmarks")

        image_points = np.array(
            [landmarks[index] for index in self._LANDMARK_IDS], dtype=np.float64
        )
        height, width = frame_shape[:2]
        focal_length = float(width)
        camera_matrix = np.array(
            [
                [focal_length, 0.0, width / 2.0],
                [0.0, focal_length, height / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        distortion = np.zeros((4, 1), dtype=np.float64)
        success, rotation_vector, _ = cv2.solvePnP(
            self._MODEL_POINTS,
            image_points,
            camera_matrix,
            distortion,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            raise RuntimeError("OpenCV could not estimate head pose")

        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        euler_angles = cv2.RQDecomp3x3(rotation_matrix)[0]
        measured = (
            float(euler_angles[1]),
            float(euler_angles[0]),
            float(euler_angles[2]),
        )
        if self._smoothed_angles is None:
            self._smoothed_angles = measured
        else:
            self._smoothed_angles = tuple(
                previous + self._smoothing * (current - previous)
                for previous, current in zip(self._smoothed_angles, measured)
            )

        yaw, pitch, roll = self._smoothed_angles
        return HeadPose(yaw=yaw, pitch=pitch, roll=roll)


def classify_direction(
    yaw: float,
    pitch: float,
    yaw_threshold: float = 10.0,
    pitch_threshold: float = 8.0,
) -> str:
    """Classify head direction; thresholds suppress small natural movements."""
    if yaw_threshold <= 0 or pitch_threshold <= 0:
        raise ValueError("Pose thresholds must be positive")
    yaw_strength = abs(yaw) / yaw_threshold
    pitch_strength = abs(pitch) / pitch_threshold
    if max(yaw_strength, pitch_strength) < 1.0:
        return "Looking Straight"
    if pitch_strength > yaw_strength:
        return "Looking Up" if pitch > 0 else "Looking Down"
    return "Looking Left" if yaw > 0 else "Looking Right"
