"""Entry point for the AI Exam Proctoring System."""

from dashboard import ExamProctoringDashboard


def main() -> None:
    """Create and run the desktop dashboard."""
    app = ExamProctoringDashboard()
    app.run()


if __name__ == "__main__":
    main()
