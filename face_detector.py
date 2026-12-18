"""MediaPipe face structure detection and camera-frame bounds."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class DetectedFace:
    """A face bounding box and its face-mesh landmarks."""

    bounding_box: tuple[int, int, int, int]
    landmarks: tuple[tuple[int, int], ...]


class FaceDetector:
    """Track face structure with MediaPipe Face Mesh."""

    def __init__(self) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                "MediaPipe is required. Install project dependencies with "
                "'python -m pip install -r requirements.txt'."
            ) from exc

        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=3,
            refine_landmarks=True,
            min_detection_confidence=0.65,
            min_tracking_confidence=0.65,
        )
        self._face_oval = mp.solutions.face_mesh.FACEMESH_FACE_OVAL

    def process(self, frame: np.ndarray) -> list[DetectedFace]:
        """Detect faces in a BGR frame and return their pixel landmarks."""
        height, width = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._mesh.process(rgb_frame)
        faces: list[DetectedFace] = []

        for face_landmarks in results.multi_face_landmarks or []:
            points = tuple(
                (
                    min(max(int(point.x * width), 0), width - 1),
                    min(max(int(point.y * height), 0), height - 1),
                )
                for point in face_landmarks.landmark
            )
            x_values = [point[0] for point in points]
            y_values = [point[1] for point in points]
            faces.append(
                DetectedFace(
                    bounding_box=(
                        min(x_values),
                        min(y_values),
                        max(x_values),
                        max(y_values),
                    ),
                    landmarks=points,
                )
            )

        return faces

    def draw(self, frame: np.ndarray, face: DetectedFace) -> None:
        """Draw only the face outline, without eye or lip contours."""
        for start, end in self._face_oval:
            cv2.line(
                frame,
                face.landmarks[start],
                face.landmarks[end],
                (215, 198, 37),
                2,
                cv2.LINE_AA,
            )

    def close(self) -> None:
        """Release MediaPipe tracking resources."""
        self._mesh.close()
