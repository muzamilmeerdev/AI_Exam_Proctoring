import unittest

from alert_system import AlertSystem


class AlertSystemTests(unittest.TestCase):
    def test_records_only_direction_transitions_and_respects_cooldown(self) -> None:
        alerts = AlertSystem(cooldown_seconds=2.0)

        self.assertIsNone(alerts.observe("Looking Straight", now=10.0))
        first = alerts.observe("Looking Left", now=10.1)
        self.assertIsNotNone(first)
        self.assertEqual(first.direction, "Looking Left")
        self.assertIsNone(alerts.observe("Looking Left", now=10.2))
        self.assertIsNone(alerts.observe("Looking Right", now=11.0))
        self.assertIsNone(alerts.observe("Looking Straight", now=11.1))
        second = alerts.observe("Looking Right", now=12.2)

        self.assertIsNotNone(second)
        self.assertEqual(second.direction, "Looking Right")
        self.assertEqual(len(alerts.history), 2)

    def test_persistent_movement_is_recorded_after_cooldown(self) -> None:
        alerts = AlertSystem(cooldown_seconds=2.0)
        alerts.observe("Looking Left", now=10.0)

        self.assertIsNone(alerts.observe("Looking Right", now=11.0))
        delayed = alerts.observe("Looking Right", now=12.1)

        self.assertIsNotNone(delayed)
        self.assertEqual(delayed.direction, "Looking Right")
        self.assertEqual(len(alerts.history), 2)

    def test_history_is_read_only_to_callers(self) -> None:
        alerts = AlertSystem()
        alerts.observe("Looking Up", now=1.0)

        history = alerts.history
        self.assertEqual(len(history), 1)
        self.assertIsInstance(history, tuple)


if __name__ == "__main__":
    unittest.main()
