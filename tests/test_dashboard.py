import unittest
from unittest.mock import Mock

from dashboard import ExamProctoringDashboard


class DashboardTests(unittest.TestCase):
    def test_clears_last_camera_frame_when_showing_placeholder(self) -> None:
        dashboard = ExamProctoringDashboard.__new__(ExamProctoringDashboard)
        dashboard._video_image = object()
        dashboard._video_placeholder = ""
        dashboard._video_canvas = Mock()
        dashboard._video_canvas.winfo_width.return_value = 640
        dashboard._video_canvas.winfo_height.return_value = 360

        dashboard._render_frame(None, empty_message="CAMERA STOPPED")

        self.assertIsNone(dashboard._video_image)
        dashboard._video_canvas.delete.assert_called_once_with("all")
        dashboard._video_canvas.create_text.assert_called_once()

    def test_does_not_reconfigure_unchanged_placeholder(self) -> None:
        dashboard = ExamProctoringDashboard.__new__(ExamProctoringDashboard)
        dashboard._video_image = None
        dashboard._video_placeholder = "CAMERA OFF"
        dashboard._video_canvas = Mock()

        dashboard._render_frame(None, empty_message="CAMERA OFF")

        dashboard._video_canvas.delete.assert_not_called()
        dashboard._video_canvas.create_text.assert_not_called()

    def test_hud_shows_clear_live_counts_and_direction_without_review_meter(self) -> None:
        dashboard = ExamProctoringDashboard.__new__(ExamProctoringDashboard)
        dashboard._video_canvas = Mock()

        dashboard._draw_hud(
            640,
            480,
            "LOOKING LEFT",
            "Detected",
            "Looking Left",
            "#FF5964",
            3,
            1,
            (12.0, -8.0),
        )

        rendered_text = [
            call.kwargs["text"]
            for call in dashboard._video_canvas.create_text.call_args_list
        ]
        self.assertIn("LOCAL LIVE FEED", rendered_text)
        self.assertIn("YAW +12  PITCH -8   FACES 01   EVENTS 03", rendered_text)
        self.assertIn("LEFT", rendered_text)
        self.assertNotIn("REVIEW", " ".join(rendered_text))


if __name__ == "__main__":
    unittest.main()
