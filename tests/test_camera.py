import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from camera import CameraWorker
from face_detector import DetectedFace
from gadget_detector import GadgetDetection
from head_pose import HeadPose
from snapshot_store import SnapshotStore


class FakeCapture:
    def __init__(self) -> None:
        self.released = False

    def isOpened(self) -> bool:
        return True

    def set(self, property_id: int, value: float) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray]:
        time.sleep(0.01)
        return True, np.zeros((480, 640, 3), dtype=np.uint8)

    def release(self) -> None:
        self.released = True


class FakeFaceDetector:
    def __init__(self) -> None:
        self.face = DetectedFace(
            bounding_box=(200, 100, 440, 380),
            landmarks=tuple((320, 240) for _ in range(468)),
        )

    def process(self, frame: np.ndarray) -> list[DetectedFace]:
        return [self.face]

    def draw(self, frame: np.ndarray, face: DetectedFace) -> None:
        return None

    def close(self) -> None:
        return None


class FakeGadgetDetector:
    def __init__(self, detections=None) -> None:
        self.detections = detections or []

    def detect(self, frame: np.ndarray) -> list[GadgetDetection]:
        return self.detections

    def draw(self, frame: np.ndarray, gadget: GadgetDetection) -> None:
        return None

    def close(self) -> None:
        return None


class CameraEventTests(unittest.TestCase):
    def test_direction_event_saves_a_still_photo_and_stops_cleanly(self) -> None:
        capture = FakeCapture()
        detector = FakeFaceDetector()
        pose_estimator = Mock()
        pose_estimator.estimate.side_effect = [
            *[HeadPose(0.0, 0.0, 0.0) for _ in range(30)],
            *[HeadPose(12.0, 0.0, 0.0) for _ in range(100)],
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            worker = CameraWorker()
            worker._snapshot_store = SnapshotStore(Path(temporary_directory))
            worker._sound_alerts = Mock()
            patches = (
                patch("camera.cv2.VideoCapture", return_value=capture),
                patch("camera.FaceDetector", return_value=detector),
                patch("camera.GadgetDetector", return_value=FakeGadgetDetector()),
                patch("camera.HeadPoseEstimator", return_value=pose_estimator),
                patch.object(CameraWorker, "_DIRECTION_HOLD_SECONDS", 0.0),
            )
            for patcher in patches:
                patcher.start()
            try:
                worker.start()
                deadline = time.monotonic() + 3.0
                while (
                    worker.snapshot().movement_count == 0
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.02)

                snapshot = worker.snapshot()
                self.assertEqual(snapshot.direction, "Looking Left")
                self.assertEqual(
                    snapshot.face_boxes, (detector.face.bounding_box,)
                )
                self.assertEqual(snapshot.movement_count, 1)
                self.assertIsNotNone(snapshot.latest_photo_path)
                self.assertTrue(Path(snapshot.latest_photo_path).is_file())
                self.assertIsNone(snapshot.capture_error)
            finally:
                worker.stop()
                stop_deadline = time.monotonic() + 2.0
                while worker.is_running and time.monotonic() < stop_deadline:
                    time.sleep(0.02)
                for patcher in reversed(patches):
                    patcher.stop()

            self.assertFalse(worker.is_running)
            self.assertTrue(capture.released)
            worker._sound_alerts.play_transition.assert_called_once_with(
                "warning", "You are looking left."
            )

    def test_face_shift_is_captured_without_head_rotation(self) -> None:
        capture = FakeCapture()
        detector = FakeFaceDetector()
        baseline_face = detector.face
        shifted_face = DetectedFace(
            bounding_box=(224, 100, 464, 380),
            landmarks=baseline_face.landmarks,
        )
        face_results = iter(
            [[baseline_face] for _ in range(30)]
            + [[shifted_face] for _ in range(100)]
        )
        detector.process = lambda frame: next(face_results, [shifted_face])
        pose_estimator = Mock()
        pose_estimator.estimate.return_value = HeadPose(0.0, 0.0, 0.0)
        with tempfile.TemporaryDirectory() as temporary_directory:
            worker = CameraWorker(cooldown_seconds=0.0)
            worker._snapshot_store = SnapshotStore(Path(temporary_directory))
            worker._sound_alerts = Mock()
            patches = (
                patch("camera.cv2.VideoCapture", return_value=capture),
                patch("camera.FaceDetector", return_value=detector),
                patch("camera.GadgetDetector", return_value=FakeGadgetDetector()),
                patch("camera.HeadPoseEstimator", return_value=pose_estimator),
                patch.object(CameraWorker, "_DIRECTION_HOLD_SECONDS", 0.0),
            )
            for patcher in patches:
                patcher.start()
            try:
                worker.start()
                deadline = time.monotonic() + 3.0
                while (
                    worker.snapshot().movement_count == 0
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.01)
                straight_deadline = time.monotonic() + 1.0
                while (
                    worker.snapshot().direction != "Looking Straight"
                    and time.monotonic() < straight_deadline
                ):
                    time.sleep(0.01)
                snapshot = worker.snapshot()
            finally:
                worker.stop()
                stop_deadline = time.monotonic() + 2.0
                while worker.is_running and time.monotonic() < stop_deadline:
                    time.sleep(0.02)
                for patcher in reversed(patches):
                    patcher.stop()

            self.assertEqual(snapshot.direction, "Looking Straight")
            self.assertEqual(snapshot.movement_count, 1)
            self.assertTrue(
                snapshot.latest_photo_path is not None
                and Path(snapshot.latest_photo_path).is_file()
            )
            worker._sound_alerts.play_transition.assert_called_once_with(
                "warning", "Face shifted left."
            )

    def test_small_face_and_pose_jitter_does_not_create_movement_events(self) -> None:
        capture = FakeCapture()
        detector = FakeFaceDetector()
        base_face = detector.face
        jittered_faces = [
            DetectedFace(
                bounding_box=(
                    200 + x_offset,
                    100 + y_offset,
                    440 + x_offset,
                    380 + y_offset,
                ),
                landmarks=base_face.landmarks,
            )
            for x_offset, y_offset in ((-7, 7), (7, -7), (0, 0), (5, 4))
        ]
        face_results = iter(
            [[base_face] for _ in range(30)]
            + [[face] for face in jittered_faces * 100]
        )
        detector.process = lambda frame: next(face_results, [base_face])
        pose_estimator = Mock()
        pose_estimator.estimate.side_effect = [
            *[HeadPose(0.0, 0.0, 0.0) for _ in range(30)],
            *[
                HeadPose(yaw, pitch, 0.0)
                for yaw, pitch in (
                    [(7.0, -6.0)] * 100
                    + [(-7.0, 6.0)] * 100
                    + [(0.0, 0.0)] * 100
                )
            ],
        ]
        worker = CameraWorker()
        worker._sound_alerts = Mock()
        patches = (
            patch("camera.cv2.VideoCapture", return_value=capture),
            patch("camera.FaceDetector", return_value=detector),
            patch("camera.GadgetDetector", return_value=FakeGadgetDetector()),
            patch("camera.HeadPoseEstimator", return_value=pose_estimator),
        )
        for patcher in patches:
            patcher.start()
        try:
            worker.start()
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                time.sleep(0.01)
        finally:
            worker.stop()
            stop_deadline = time.monotonic() + 2.0
            while worker.is_running and time.monotonic() < stop_deadline:
                time.sleep(0.02)
            for patcher in reversed(patches):
                patcher.stop()

        self.assertEqual(worker.snapshot().movement_count, 0)

    def test_repeated_direction_events_escalate_to_critical_sound(self) -> None:
        capture = FakeCapture()
        detector = FakeFaceDetector()
        pose_estimator = Mock()
        pose_estimator.estimate.side_effect = [
            *[HeadPose(0.0, 0.0, 0.0) for _ in range(30)],
            HeadPose(25.0, 0.0, 0.0),
            HeadPose(0.0, 0.0, 0.0),
            HeadPose(-25.0, 0.0, 0.0),
            *[HeadPose(-25.0, 0.0, 0.0) for _ in range(20)],
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            worker = CameraWorker(cooldown_seconds=0.0)
            worker._snapshot_store = SnapshotStore(Path(temporary_directory))
            worker._sound_alerts = Mock()
            patches = (
                patch("camera.cv2.VideoCapture", return_value=capture),
                patch("camera.FaceDetector", return_value=detector),
                patch("camera.GadgetDetector", return_value=FakeGadgetDetector()),
                patch("camera.HeadPoseEstimator", return_value=pose_estimator),
                patch.object(CameraWorker, "_DIRECTION_HOLD_SECONDS", 0.0),
            )
            for patcher in patches:
                patcher.start()
            try:
                worker.start()
                deadline = time.monotonic() + 3.0
                while (
                    worker.snapshot().movement_count < 2
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.02)
            finally:
                worker.stop()
                stop_deadline = time.monotonic() + 2.0
                while worker.is_running and time.monotonic() < stop_deadline:
                    time.sleep(0.02)
                for patcher in reversed(patches):
                    patcher.stop()

            self.assertEqual(worker.snapshot().movement_count, 2)
            self.assertEqual(
                worker._sound_alerts.play_transition.call_args_list,
                [
                    unittest.mock.call("warning", "You are looking left."),
                    unittest.mock.call("critical", "You are looking right."),
                ],
            )

    def test_movement_during_cooldown_is_reported_when_cooldown_expires(self) -> None:
        capture = FakeCapture()
        detector = FakeFaceDetector()
        pose_estimator = Mock()
        pose_estimator.estimate.side_effect = [
            *[HeadPose(0.0, 0.0, 0.0) for _ in range(30)],
            HeadPose(12.0, 0.0, 0.0),
            *[HeadPose(-12.0, 0.0, 0.0) for _ in range(100)],
        ]
        worker = CameraWorker(cooldown_seconds=0.15)
        worker._sound_alerts = Mock()
        patches = (
            patch("camera.cv2.VideoCapture", return_value=capture),
            patch("camera.FaceDetector", return_value=detector),
            patch("camera.GadgetDetector", return_value=FakeGadgetDetector()),
            patch("camera.HeadPoseEstimator", return_value=pose_estimator),
            patch.object(CameraWorker, "_DIRECTION_HOLD_SECONDS", 0.0),
        )
        for patcher in patches:
            patcher.start()
        try:
            worker.start()
            deadline = time.monotonic() + 3.0
            while (
                worker.snapshot().movement_count < 2
                and time.monotonic() < deadline
            ):
                time.sleep(0.01)
        finally:
            worker.stop()
            stop_deadline = time.monotonic() + 2.0
            while worker.is_running and time.monotonic() < stop_deadline:
                time.sleep(0.02)
            for patcher in reversed(patches):
                patcher.stop()

        self.assertEqual(worker.snapshot().movement_count, 2)
        self.assertEqual(
            worker._sound_alerts.play_transition.call_args_list,
            [
                unittest.mock.call("warning", "You are looking left."),
                unittest.mock.call("critical", "You are looking right."),
            ],
        )

    def test_straight_direction_has_no_movement_alert(self) -> None:
        capture = FakeCapture()
        detector = FakeFaceDetector()
        pose_estimator = Mock()
        pose_estimator.estimate.return_value = HeadPose(0.0, 0.0, 0.0)
        worker = CameraWorker()
        worker._sound_alerts = Mock()
        patches = (
            patch("camera.cv2.VideoCapture", return_value=capture),
            patch("camera.FaceDetector", return_value=detector),
            patch("camera.GadgetDetector", return_value=FakeGadgetDetector()),
            patch("camera.HeadPoseEstimator", return_value=pose_estimator),
        )
        for patcher in patches:
            patcher.start()
        try:
            worker.start()
            deadline = time.monotonic() + 3.0
            while (
                worker._sound_alerts.play_transition.call_count == 0
                and time.monotonic() < deadline
            ):
                time.sleep(0.02)
        finally:
            worker.stop()
            stop_deadline = time.monotonic() + 2.0
            while worker.is_running and time.monotonic() < stop_deadline:
                time.sleep(0.02)
            for patcher in reversed(patches):
                patcher.stop()

        worker._sound_alerts.play_transition.assert_not_called()
        self.assertEqual(worker.snapshot().movement_count, 0)

    def test_movement_must_be_stable_before_it_is_announced(self) -> None:
        capture = FakeCapture()
        detector = FakeFaceDetector()
        pose_estimator = Mock()
        pose_estimator.estimate.side_effect = [
            *[HeadPose(0.0, 0.0, 0.0) for _ in range(30)],
            *[HeadPose(25.0, 0.0, 0.0) for _ in range(100)],
        ]
        worker = CameraWorker()
        worker._sound_alerts = Mock()
        patches = (
            patch("camera.cv2.VideoCapture", return_value=capture),
            patch("camera.FaceDetector", return_value=detector),
            patch("camera.GadgetDetector", return_value=FakeGadgetDetector()),
            patch("camera.HeadPoseEstimator", return_value=pose_estimator),
            patch.object(CameraWorker, "_DIRECTION_HOLD_SECONDS", 0.2),
        )
        for patcher in patches:
            patcher.start()
        try:
            worker.start()
            deadline = time.monotonic() + 1.0
            while worker.snapshot().frame is None and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(worker.snapshot().movement_count, 0)
            self.assertTrue(
                worker.snapshot().status_message.startswith("CALIBRATING FACE")
                or worker.snapshot().status_message == "CHECKING DIRECTION"
            )
            self.assertEqual(worker.snapshot().direction, "--")
            deadline = time.monotonic() + 2.0
            while (
                worker.snapshot().movement_count == 0
                and time.monotonic() < deadline
            ):
                time.sleep(0.01)
            snapshot = worker.snapshot()
        finally:
            worker.stop()
            stop_deadline = time.monotonic() + 2.0
            while worker.is_running and time.monotonic() < stop_deadline:
                time.sleep(0.02)
            for patcher in reversed(patches):
                patcher.stop()

        self.assertEqual(worker.snapshot().movement_count, 1)
        self.assertEqual(snapshot.status_message, "LOOKING LEFT")
        self.assertEqual(snapshot.direction, "Looking Left")
        worker._sound_alerts.play_transition.assert_called_once_with(
            "warning", "You are looking left."
        )

    def test_face_missing_sound_only_repeats_after_face_returns(self) -> None:
        capture = FakeCapture()
        detector = FakeFaceDetector()
        face_results = iter([[], [], [detector.face], [], []])
        detector.process = lambda frame: next(face_results, [])
        pose_estimator = Mock()
        pose_estimator.estimate.return_value = HeadPose(0.0, 0.0, 0.0)
        worker = CameraWorker()
        worker._sound_alerts = Mock()
        patches = (
            patch("camera.cv2.VideoCapture", return_value=capture),
            patch("camera.FaceDetector", return_value=detector),
            patch("camera.GadgetDetector", return_value=FakeGadgetDetector()),
            patch("camera.HeadPoseEstimator", return_value=pose_estimator),
        )
        for patcher in patches:
            patcher.start()
        try:
            worker.start()
            deadline = time.monotonic() + 3.0
            while (
                worker._sound_alerts.play.call_count < 2
                and time.monotonic() < deadline
            ):
                time.sleep(0.02)
        finally:
            worker.stop()
            stop_deadline = time.monotonic() + 2.0
            while worker.is_running and time.monotonic() < stop_deadline:
                time.sleep(0.02)
            for patcher in reversed(patches):
                patcher.stop()

        self.assertEqual(
            worker._sound_alerts.play.call_args_list,
            [
                unittest.mock.call("face_missing", "Face not detected."),
                unittest.mock.call("face_missing", "Face not detected."),
            ],
        )

    def test_phone_alert_speaks_direction_and_saves_labeled_photo(self) -> None:
        capture = FakeCapture()
        face_detector = FakeFaceDetector()
        gadget_detector = FakeGadgetDetector(
            [GadgetDetection("Phone", 0.9, (280, 180, 360, 300))]
        )
        pose_estimator = Mock()
        pose_estimator.estimate.side_effect = [
            *[HeadPose(0.0, 0.0, 0.0) for _ in range(30)],
            *[HeadPose(25.0, 0.0, 0.0) for _ in range(100)],
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            worker = CameraWorker()
            worker._snapshot_store = SnapshotStore(Path(temporary_directory))
            worker._sound_alerts = Mock()
            patches = (
                patch("camera.cv2.VideoCapture", return_value=capture),
                patch("camera.FaceDetector", return_value=face_detector),
                patch("camera.GadgetDetector", return_value=gadget_detector),
                patch("camera.HeadPoseEstimator", return_value=pose_estimator),
                patch.object(CameraWorker, "_DIRECTION_HOLD_SECONDS", 0.0),
            )
            for patcher in patches:
                patcher.start()
            try:
                worker.start()
                deadline = time.monotonic() + 3.0
                while (
                    worker.snapshot().status_message
                    != "PHONE DETECTED | LOOKING LEFT"
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.02)
                snapshot = worker.snapshot()
            finally:
                worker.stop()
                stop_deadline = time.monotonic() + 2.0
                while worker.is_running and time.monotonic() < stop_deadline:
                    time.sleep(0.02)
                for patcher in reversed(patches):
                    patcher.stop()

            self.assertEqual(
                snapshot.status_message, "PHONE DETECTED | LOOKING LEFT"
            )
            self.assertTrue(
                snapshot.latest_photo_path is not None
                and Path(snapshot.latest_photo_path).is_file()
            )
            self.assertIn(
                unittest.mock.call(
                    "device",
                    "Phone detected near your hand. Looking direction not detected.",
                ),
                worker._sound_alerts.play.call_args_list,
            )



if __name__ == "__main__":
    unittest.main()
