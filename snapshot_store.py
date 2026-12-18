"""Save still images for potential review events."""

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


class SnapshotStore:
    """Write event snapshots to the project's local captures directory."""

    _PANEL_WIDTH = 260

    def __init__(self, directory: Path | None = None) -> None:
        self._directory = (
            Path(directory)
            if directory is not None
            else Path(__file__).resolve().parent / "captures"
        )

    def save(
        self, frame: np.ndarray, direction: str, alert_name: str = "Movement alert"
    ) -> Path:
        """Save a still frame with its alert and viewing direction."""
        self._directory.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
        direction_slug = direction.lower().replace(" ", "_")
        alert_slug = alert_name.lower().replace(" ", "_")
        path = self._directory / f"{timestamp}_{alert_slug}_{direction_slug}.jpg"
        height, width = frame.shape[:2]
        annotated = np.full(
            (height, width + self._PANEL_WIDTH, 3), (18, 24, 11), dtype=np.uint8
        )
        annotated[:, :width] = frame
        cv2.line(
            annotated,
            (width, 0),
            (width, height),
            (132, 112, 255),
            2,
        )
        font_scale = min(0.65, max(0.4, height / 720))
        line_height = max(28, int(48 * font_scale))
        cv2.putText(
            annotated,
            "ALERT",
            (width + 18, line_height),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (132, 112, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            alert_name.upper(),
            (width + 18, line_height * 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            "DIRECTION",
            (width + 18, line_height * 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (132, 112, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            direction.upper(),
            (width + 18, line_height * 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        if not cv2.imwrite(
            str(path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 100]
        ):
            raise OSError(f"OpenCV could not write snapshot: {path}")
        return path
