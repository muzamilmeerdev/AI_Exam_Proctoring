"""Detect common gadgets that are being held in a hand."""

from dataclasses import dataclass
from pathlib import Path
import urllib.error
import urllib.request

import cv2
import numpy as np


@dataclass(frozen=True)
class GadgetDetection:
    """A gadget label, confidence, and image-space bounding box."""

    label: str
    confidence: float
    bounding_box: tuple[int, int, int, int]


class GadgetDetector:
    _SCORE_THRESHOLD = 0.4
    _MODEL_PATH = (
        Path(__file__).resolve().parent / "models" / "efficientdet_lite0.tflite"
    )
    _MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/object_detector/"
        "efficientdet_lite0/float32/1/efficientdet_lite0.tflite"
    )
    _GADGET_LABELS = {
        "cell phone": "Phone",
        "keyboard": "Keyboard",
        "laptop": "Laptop",
        "mouse": "Mouse",
        "remote": "Remote",
    }

    def __init__(self) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                "MediaPipe is required. Install project dependencies with "
                "'python -m pip install -r requirements.txt'."
            ) from exc

        self._mp = mp
        self._ensure_model()
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        options = vision.ObjectDetectorOptions(
            base_options=mp_python.BaseOptions(
                model_asset_buffer=self._MODEL_PATH.read_bytes()
            ),
            max_results=10,
            score_threshold=self._SCORE_THRESHOLD,
            category_allowlist=list(self._GADGET_LABELS),
        )
        self._object_detector = vision.ObjectDetector.create_from_options(options)
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )

    @classmethod
    def _ensure_model(cls) -> None:
        if cls._MODEL_PATH.is_file() and cls._MODEL_PATH.stat().st_size > 0:
            return

        cls._MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = cls._MODEL_PATH.with_suffix(".tflite.part")
        try:
            with urllib.request.urlopen(cls._MODEL_URL, timeout=30) as response:
                temporary_path.write_bytes(response.read())
            if temporary_path.stat().st_size == 0:
                raise OSError("The downloaded object detection model is empty")
            temporary_path.replace(cls._MODEL_PATH)
        except (OSError, urllib.error.URLError) as exc:
            if temporary_path.exists():
                try:
                    temporary_path.unlink()
                except OSError as cleanup_error:
                    raise RuntimeError(
                        f"Could not remove incomplete model file: {temporary_path}"
                    ) from cleanup_error
            raise RuntimeError(
                "Could not download the gadget detection model. Check your "
                "internet connection and restart the camera."
            ) from exc

    def detect(self, frame: np.ndarray) -> list[GadgetDetection]:
        """Return supported gadgets whose centers are close to a detected hand."""
        height, width = frame.shape[:2]
        rgb_frame = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=rgb_frame,
        )
        detections = self._object_detector.detect(mp_image).detections
        hand_results = self._hands.process(rgb_frame)
        hand_boxes = self._hand_boxes(
            hand_results.multi_hand_landmarks or [], width, height
        )

        gadgets = []
        for detection in detections:
            if not detection.categories:
                continue
            category = max(detection.categories, key=lambda item: item.score)
            label = self._GADGET_LABELS.get(category.category_name or "")
            if label is None:
                continue

            bounds = detection.bounding_box
            box = (
                bounds.origin_x,
                bounds.origin_y,
                bounds.origin_x + bounds.width,
                bounds.origin_y + bounds.height,
            )
            if any(self._near_hand(box, hand_box) for hand_box in hand_boxes):
                gadgets.append(
                    GadgetDetection(
                        label=label,
                        confidence=float(category.score),
                        bounding_box=box,
                    )
                )
        return gadgets

    @staticmethod
    def _hand_boxes(
        hand_landmarks, width: int, height: int
    ) -> list[tuple[int, int, int, int]]:
        boxes = []
        for hand in hand_landmarks:
            xs = [point.x * width for point in hand.landmark]
            ys = [point.y * height for point in hand.landmark]
            boxes.append(
                (
                    max(0, int(min(xs))),
                    max(0, int(min(ys))),
                    min(width, int(max(xs))),
                    min(height, int(max(ys))),
                )
            )
        return boxes

    @staticmethod
    def _near_hand(
        gadget_box: tuple[int, int, int, int],
        hand_box: tuple[int, int, int, int],
    ) -> bool:
        x1, y1, x2, y2 = gadget_box
        hand_x1, hand_y1, hand_x2, hand_y2 = hand_box
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        hand_size = max(hand_x2 - hand_x1, hand_y2 - hand_y1)
        gadget_size = max(x2 - x1, y2 - y1)
        margin = max(32, int(hand_size * 1.25), int(gadget_size * 0.25))
        return (
            hand_x1 - margin <= center_x <= hand_x2 + margin
            and hand_y1 - margin <= center_y <= hand_y2 + margin
        )

    def draw(self, frame: np.ndarray, gadget: GadgetDetection) -> None:
        """Mark a detected gadget in the live camera frame."""
        x1, y1, x2, y2 = gadget.bounding_box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 60, 255), 2)
        cv2.putText(
            frame,
            f"{gadget.label.upper()} DETECTED",
            (x1, max(y1 - 8, 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (60, 60, 255),
            2,
            cv2.LINE_AA,
        )

    def close(self) -> None:
        """Release object and hand tracking resources."""
        self._object_detector.close()
        self._hands.close()
