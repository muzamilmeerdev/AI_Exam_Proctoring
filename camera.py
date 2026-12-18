"""Background webcam capture, face tracking, and head-pose processing."""

from dataclasses import dataclass
import logging
from statistics import median
import threading
import time

import cv2
import numpy as np

from alert_system import AlertEvent, AlertSystem
from face_detector import DetectedFace, FaceDetector
from gadget_detector import GadgetDetection, GadgetDetector
from head_pose import HeadPoseEstimator, classify_direction
from snapshot_store import SnapshotStore
from sound_alerts import SoundAlertPlayer


@dataclass(frozen=True)
class CameraSnapshot:
    """Latest camera result shared safely with the dashboard thread."""

    frame: np.ndarray | None
    face_boxes: tuple[tuple[int, int, int, int], ...]
    status_message: str
    face_status: str
    direction: str
    status_color: str
    movement_count: int
    history: tuple[AlertEvent, ...]
    duration_seconds: float
    pose_angles: tuple[float, float] | None
    connected: bool
    latest_photo_path: str | None
    capture_error: str | None


class CameraWorker:
    """Own the webcam and run all computer-vision work off the UI thread."""

    _GREEN = "#25C281"
    _RED = "#FF5964"
    _ORANGE = "#FFAA3B"
    _BLUE = "#6E9BFF"
    _GADGET_SCAN_INTERVAL = 3
    _GADGET_ALERT_COOLDOWN_SECONDS = 5.0
    _DIRECTION_HOLD_SECONDS = 0.4
    _NEUTRAL_CALIBRATION_SAMPLES = 30
    _FACE_SHIFT_THRESHOLD = 0.08

    def __init__(
        self,
        camera_index: int = 0,
        yaw_threshold: float = 10.0,
        pitch_threshold: float = 8.0,
        cooldown_seconds: float = 0.5,
    ) -> None:
        if not 5.0 <= yaw_threshold <= 45.0:
            raise ValueError("Yaw threshold must be between 5 and 45 degrees")
        if not 5.0 <= pitch_threshold <= 45.0:
            raise ValueError("Pitch threshold must be between 5 and 45 degrees")
        self._camera_index = camera_index
        self._yaw_threshold = yaw_threshold
        self._pitch_threshold = pitch_threshold
        self._alerts = AlertSystem(cooldown_seconds=cooldown_seconds)
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._started_at = 0.0
        self._thread: threading.Thread | None = None
        self._snapshot_store = SnapshotStore()
        self._sound_alerts = SoundAlertPlayer()
        self._latest_photo_path: str | None = None
        self._capture_error: str | None = None
        self._snapshot = CameraSnapshot(
            frame=None,
            face_boxes=(),
            status_message="Camera ready",
            face_status="Waiting",
            direction="--",
            status_color=self._BLUE,
            movement_count=0,
            history=(),
            duration_seconds=0.0,
            pose_angles=None,
            connected=False,
            latest_photo_path=None,
            capture_error=None,
        )

    @property
    def is_running(self) -> bool:
        """Whether the capture thread is active."""
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """Start camera initialization and processing on a daemon thread."""
        if self.is_running:
            return
        self._stop_event.clear()
        self._started_at = time.monotonic()
        self._publish(
            frame=None,
            status_message="Connecting to camera...",
            face_status="Waiting",
            direction="--",
            status_color=self._BLUE,
            connected=False,
        )
        self._thread = threading.Thread(
            target=self._run, name="exam-camera-worker", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        """Request an orderly stop; the worker releases the camera in its finally block."""
        if self.is_running:
            self._stop_event.set()
            self._publish(
                frame=None,
                status_message="Stopping camera...",
                face_status="Stopped",
                direction="--",
                status_color=self._BLUE,
                connected=False,
            )

    def set_sound_enabled(self, enabled: bool) -> None:
        """Enable or mute camera tones and spoken announcements."""
        self._sound_alerts.set_enabled(enabled)

    def update_thresholds(self, yaw_threshold: float, pitch_threshold: float) -> None:
        """Update head-direction thresholds while the worker is running."""
        if not 5.0 <= yaw_threshold <= 45.0:
            raise ValueError("Yaw threshold must be between 5 and 45 degrees")
        if not 5.0 <= pitch_threshold <= 45.0:
            raise ValueError("Pitch threshold must be between 5 and 45 degrees")
        self._yaw_threshold = yaw_threshold
        self._pitch_threshold = pitch_threshold

    def snapshot(self) -> CameraSnapshot:
        """Return the latest immutable result for the UI to render."""
        with self._lock:
            return self._snapshot

    def _publish(
        self,
        *,
        frame: np.ndarray | None,
        face_boxes: tuple[tuple[int, int, int, int], ...] = (),
        pose_angles: tuple[float, float] | None = None,
        status_message: str,
        face_status: str,
        direction: str,
        status_color: str,
        connected: bool,
    ) -> None:
        with self._lock:
            elapsed = (
                max(0.0, time.monotonic() - self._started_at)
                if self._started_at
                else 0.0
            )
            history = self._alerts.history
            self._snapshot = CameraSnapshot(
                frame=frame,
                face_boxes=face_boxes,
                status_message=status_message,
                face_status=face_status,
                direction=direction,
                status_color=status_color,
                movement_count=len(history),
                history=history,
                duration_seconds=elapsed,
                pose_angles=pose_angles,
                connected=connected,
                latest_photo_path=self._latest_photo_path,
                capture_error=self._capture_error,
            )

    def _run(self) -> None:
        capture: cv2.VideoCapture | None = None
        detector: FaceDetector | None = None
        gadget_detector: GadgetDetector | None = None
        try:
            if hasattr(cv2, "CAP_DSHOW"):
                capture = cv2.VideoCapture(self._camera_index, cv2.CAP_DSHOW)
            else:
                capture = cv2.VideoCapture(self._camera_index)
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

            if not capture.isOpened():
                self._publish(
                    frame=None,
                    status_message="Camera unavailable - check connection and permissions",
                    face_status="Unavailable",
                    direction="--",
                    status_color=self._RED,
                    connected=False,
                )
                return

            detector = FaceDetector()
            gadget_detector = GadgetDetector()
            pose_estimator = HeadPoseEstimator()
            face_was_missing = False
            movement_event_count = 0
            frame_index = 0
            candidate_direction: str | None = None
            candidate_direction_since: float | None = None
            stable_direction: str | None = None
            neutral_pose_samples: list[tuple[float, float]] = []
            neutral_face_samples: list[tuple[float, float, float, float]] = []
            neutral_pose: tuple[float, float] | None = None
            neutral_face: tuple[float, float, float, float] | None = None
            gadget_was_detected = False
            last_gadget_alert_at: float | None = None
            latest_gadgets: list[GadgetDetection] = []
            alert_status_message: str | None = None
            alert_status_until = 0.0
            while not self._stop_event.is_set():
                success, frame = capture.read()
                if not success or frame is None:
                    self._publish(
                        frame=None,
                        status_message="Camera disconnected - reconnect and try again",
                        face_status="Disconnected",
                        direction="--",
                        status_color=self._RED,
                        connected=False,
                    )
                    return

                frame_index += 1
                gadget_alert = False
                if frame_index % self._GADGET_SCAN_INTERVAL == 0:
                    latest_gadgets = gadget_detector.detect(frame)
                    gadget_present = bool(latest_gadgets)
                    now = time.monotonic()
                    if gadget_present and not gadget_was_detected:
                        if (
                            last_gadget_alert_at is None
                            or now - last_gadget_alert_at
                            >= self._GADGET_ALERT_COOLDOWN_SECONDS
                        ):
                            gadget_alert = True
                            last_gadget_alert_at = now
                        gadget_was_detected = True
                    elif not gadget_present:
                        gadget_was_detected = False
                for gadget in latest_gadgets:
                    gadget_detector.draw(frame, gadget)

                pose_angles: tuple[float, float] | None = None
                faces = detector.process(frame)
                if not faces:
                    face_status = "Not detected"
                    direction = "--"
                    candidate_direction = None
                    candidate_direction_since = None
                    stable_direction = None
                    neutral_pose = None
                    neutral_pose_samples.clear()
                    neutral_face = None
                    neutral_face_samples.clear()
                    status_message = "FACE NOT DETECTED"
                    status_color = self._RED
                    self._alerts.observe(None)
                    if not face_was_missing:
                        self._sound_alerts.play(
                            "face_missing", "Face not detected."
                        )
                    face_was_missing = True
                elif len(faces) > 1:
                    face_was_missing = False
                    face_status = f"{len(faces)} faces detected"
                    direction = "--"
                    candidate_direction = None
                    candidate_direction_since = None
                    stable_direction = None
                    neutral_pose = None
                    neutral_pose_samples.clear()
                    neutral_face = None
                    neutral_face_samples.clear()
                    status_message = "MULTIPLE FACES DETECTED"
                    status_color = self._RED
                    self._alerts.observe(None)
                    for face in faces:
                        detector.draw(frame, face)
                        self._draw_face_box(frame, face, self._RED)
                else:
                    face_was_missing = False
                    face = faces[0]
                    detector.draw(frame, face)
                    pose = pose_estimator.estimate(face.landmarks, frame.shape)
                    if neutral_pose is None:
                        neutral_pose_samples.append((pose.yaw, pose.pitch))
                        x1, y1, x2, y2 = face.bounding_box
                        face_width = float(max(1, x2 - x1))
                        face_height = float(max(1, y2 - y1))
                        neutral_face_samples.append(
                            (
                                (x1 + x2) / 2.0,
                                (y1 + y2) / 2.0,
                                face_width,
                                face_height,
                            )
                        )
                        if len(neutral_pose_samples) > self._NEUTRAL_CALIBRATION_SAMPLES:
                            neutral_pose_samples.pop(0)
                            neutral_face_samples.pop(0)
                        if len(neutral_pose_samples) >= self._NEUTRAL_CALIBRATION_SAMPLES:
                            neutral_pose = (
                                median(yaw for yaw, _ in neutral_pose_samples),
                                median(pitch for _, pitch in neutral_pose_samples),
                            )
                            neutral_face = (
                                median(sample[0] for sample in neutral_face_samples),
                                median(sample[1] for sample in neutral_face_samples),
                                median(sample[2] for sample in neutral_face_samples),
                                median(sample[3] for sample in neutral_face_samples),
                            )

                    calibrating = neutral_pose is None
                    if calibrating:
                        relative_yaw = 0.0
                        relative_pitch = 0.0
                        pose_direction = "Looking Straight"
                    else:
                        relative_yaw = pose.yaw - neutral_pose[0]
                        relative_pitch = pose.pitch - neutral_pose[1]
                        pose_angles = (relative_yaw, relative_pitch)
                        pose_direction = classify_direction(
                            relative_yaw,
                            relative_pitch,
                            self._yaw_threshold,
                            self._pitch_threshold,
                        )
                    movement_signals = (
                        [pose_direction]
                        if pose_direction != "Looking Straight"
                        else []
                    )
                    if pose_direction == "Looking Straight" and neutral_face is not None:
                        x1, y1, x2, y2 = face.bounding_box
                        face_center_x = (x1 + x2) / 2.0
                        face_center_y = (y1 + y2) / 2.0
                        shift_x = face_center_x - neutral_face[0]
                        shift_y = face_center_y - neutral_face[1]
                        threshold_x = max(
                            5.0, neutral_face[2] * self._FACE_SHIFT_THRESHOLD
                        )
                        threshold_y = max(
                            5.0, neutral_face[3] * self._FACE_SHIFT_THRESHOLD
                        )
                        if shift_x >= threshold_x:
                            movement_signals.append("Face Shift Left")
                        elif shift_x <= -threshold_x:
                            movement_signals.append("Face Shift Right")
                        if shift_y >= threshold_y:
                            movement_signals.append("Face Shift Down")
                        elif shift_y <= -threshold_y:
                            movement_signals.append("Face Shift Up")
                    measured_direction = (
                        " + ".join(movement_signals)
                        if movement_signals
                        else "Looking Straight"
                    )
                    if calibrating:
                        candidate_direction = None
                        candidate_direction_since = None
                        stable_direction = None
                        new_stable_direction = False
                        event = self._alerts.observe(None)
                    else:
                        now = time.monotonic()
                        if measured_direction != candidate_direction:
                            candidate_direction = measured_direction
                            candidate_direction_since = now
                        new_stable_direction = (
                            candidate_direction_since is not None
                            and now - candidate_direction_since
                            >= self._DIRECTION_HOLD_SECONDS
                            and measured_direction != stable_direction
                        )
                        if new_stable_direction:
                            stable_direction = measured_direction
                        event = (
                            self._alerts.observe(stable_direction)
                            if stable_direction is not None
                            else None
                        )
                    sound_kind = (
                        "critical" if movement_event_count > 1 else "warning"
                    )
                    face_status = "Calibrating" if calibrating else "Detected"
                    direction = stable_direction or "--"
                    if calibrating:
                        status_message = (
                            "CALIBRATING FACE "
                            f"{len(neutral_pose_samples)}/"
                            f"{self._NEUTRAL_CALIBRATION_SAMPLES}"
                        )
                        status_color = self._BLUE
                    elif stable_direction is None:
                        status_message, status_color = "CHECKING DIRECTION", self._BLUE
                    else:
                        status_message, status_color = self._direction_status(
                            stable_direction
                        )
                    if event is not None and measured_direction != "Looking Straight":
                        movement_event_count += 1
                        sound_kind = (
                            "warning" if movement_event_count == 1 else "critical"
                        )
                        if measured_direction.startswith("Face Shift"):
                            x1, y1, x2, y2 = face.bounding_box
                            neutral_face = (
                                (x1 + x2) / 2.0,
                                (y1 + y2) / 2.0,
                                float(max(1, x2 - x1)),
                                float(max(1, y2 - y1)),
                            )
                        try:
                            self._latest_photo_path = str(
                                self._snapshot_store.save(
                                    frame, direction, "Head movement"
                                )
                            )
                            self._capture_error = None
                        except (OSError, cv2.error) as exc:
                            self._capture_error = str(exc)
                            logging.exception("Could not save movement snapshot")
                    self._draw_face_box(frame, face, status_color)
                    cv2.putText(
                        frame,
                        f"Yaw {relative_yaw:+.0f} deg  Pitch {relative_pitch:+.0f} deg",
                        (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.62,
                        (235, 235, 245),
                        2,
                        cv2.LINE_AA,
                    )
                    if event is not None:
                        logging.info(
                            "Potential review event: %s; snapshot: %s",
                            event.direction,
                            self._latest_photo_path or "save failed",
                        )
                    if event is not None and measured_direction != "Looking Straight":
                        self._sound_alerts.play_transition(
                            sound_kind,
                            self._speech_for_direction(direction),
                        )

                if gadget_alert:
                    gadget = latest_gadgets[0]
                    direction_phrase = f" {self._speech_for_direction(direction)}"
                    self._sound_alerts.play(
                        "device",
                        f"{gadget.label} detected near your hand.{direction_phrase}",
                    )
                    alert_status_message = f"{gadget.label.upper()} DETECTED"
                    alert_status_until = time.monotonic() + 3.0
                    try:
                        self._latest_photo_path = str(
                            self._snapshot_store.save(
                                frame,
                                direction,
                                f"{gadget.label} detected",
                            )
                        )
                        self._capture_error = None
                    except (OSError, cv2.error) as exc:
                        self._capture_error = str(exc)
                        logging.exception("Could not save gadget snapshot")

                if alert_status_message is not None:
                    if time.monotonic() < alert_status_until:
                        status_message = (
                            f"{alert_status_message} | {direction.upper()}"
                            if direction != "--"
                            else alert_status_message
                        )
                        status_color = self._RED
                    else:
                        alert_status_message = None

                self._publish(
                    frame=frame,
                    face_boxes=tuple(face.bounding_box for face in faces),
                    pose_angles=pose_angles,
                    status_message=status_message,
                    face_status=face_status,
                    direction=direction,
                    status_color=status_color,
                    connected=True,
                )
        except Exception as exc:
            logging.exception("Camera processing failed")
            self._publish(
                frame=None,
                status_message=f"Processing error: {exc}",
                face_status="Error",
                direction="--",
                status_color=self._RED,
                connected=False,
            )
        finally:
            if detector is not None:
                detector.close()
            if gadget_detector is not None:
                gadget_detector.close()
            if capture is not None:
                capture.release()
            if self._stop_event.is_set():
                self._publish(
                    frame=None,
                    status_message="Camera stopped",
                    face_status="Stopped",
                    direction="--",
                    status_color=self._BLUE,
                    connected=False,
                )

    @classmethod
    def _direction_status(cls, direction: str) -> tuple[str, str]:
        if direction == "Looking Straight":
            return "LOOKING STRAIGHT", cls._GREEN
        if direction in ("Looking Left", "Looking Right") or "Face Shift" in direction:
            return direction.upper(), cls._RED
        return direction.upper(), cls._ORANGE

    @staticmethod
    def _speech_for_direction(direction: str) -> str:
        if direction == "--":
            return "Looking direction not detected."
        signals = []
        for signal in direction.split(" + "):
            if signal.startswith("Looking "):
                signals.append(
                    f"You are looking {signal.removeprefix('Looking ').lower()}"
                )
            elif signal.startswith("Face Shift "):
                signals.append(
                    f"Face shifted {signal.removeprefix('Face Shift ').lower()}"
                )
        return " and ".join(signals) + "."

    @staticmethod
    def _draw_face_box(
        frame: np.ndarray, face: DetectedFace, color_hex: str
    ) -> None:
        color = tuple(
            int(color_hex[index : index + 2], 16) for index in (5, 3, 1)
        )
        x1, y1, x2, y2 = face.bounding_box
        corner = max(12, int(min(x2 - x1, y2 - y1) * 0.18))
        brackets = (
            ((x1, y1), (x1 + corner, y1)),
            ((x1, y1), (x1, y1 + corner)),
            ((x2 - corner, y1), (x2, y1)),
            ((x2, y1), (x2, y1 + corner)),
            ((x1, y2 - corner), (x1, y2)),
            ((x1, y2), (x1 + corner, y2)),
            ((x2 - corner, y2), (x2, y2)),
            ((x2, y2 - corner), (x2, y2)),
        )
        for start, end in brackets:
            cv2.line(frame, start, end, color, 3, cv2.LINE_AA)
