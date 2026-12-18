from io import BytesIO
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import wave

from sound_alerts import SoundAlertPlayer


class SoundAlertTests(unittest.TestCase):
    def test_muting_suppresses_tones_and_speech(self):
        beeps = Mock()
        engine = Mock()
        speech_module = SimpleNamespace(init=Mock(return_value=engine))
        with (
            patch("sound_alerts.winsound", SimpleNamespace(Beep=beeps)),
            patch.dict("sys.modules", {"pyttsx3": speech_module}),
        ):
            player = SoundAlertPlayer()
            player.set_enabled(False)

            self.assertFalse(player.play("warning", "Muted announcement"))
            self.assertFalse(player.speak("Muted announcement"))
            player.set_enabled(True)
            self.assertTrue(player.play("warning"))
            player._sounds.join()

        self.assertEqual(beeps.call_count, 3)

    def test_playback_runs_on_a_worker_thread(self):
        started = threading.Event()
        release = threading.Event()

        def blocking_beep(frequency, duration):
            started.set()
            release.wait(2.0)

        with patch(
            "sound_alerts.winsound",
            SimpleNamespace(Beep=blocking_beep),
        ):
            player = SoundAlertPlayer()
            call_finished = threading.Event()
            caller = threading.Thread(
                target=lambda: (player.play("warning"), call_finished.set())
            )
            caller.start()
            try:
                self.assertTrue(call_finished.wait(0.5))
                self.assertTrue(started.wait(0.5))
            finally:
                release.set()
                player._sounds.join()
                caller.join(timeout=1.0)

    def test_cooldown_suppresses_repeated_sound_of_same_kind(self):
        beeps = Mock()
        with patch("sound_alerts.winsound", SimpleNamespace(Beep=beeps)):
            player = SoundAlertPlayer(cooldown_seconds=0.03)

            self.assertTrue(player.play("warning"))
            self.assertFalse(player.play("warning"))
            time.sleep(0.04)
            self.assertTrue(player.play("warning"))
            player._sounds.join()

        self.assertEqual(beeps.call_count, 6)

    def test_direction_transitions_bypass_same_tone_cooldown(self):
        play_sound = Mock()
        engine = Mock()
        speech_module = SimpleNamespace(init=Mock(return_value=engine))
        with (
            patch(
                "sound_alerts.winsound",
                SimpleNamespace(PlaySound=play_sound, SND_MEMORY=4),
            ),
            patch.dict("sys.modules", {"pyttsx3": speech_module}),
        ):
            player = SoundAlertPlayer(cooldown_seconds=60.0)

            self.assertTrue(
                player.play_transition("warning", "You are looking left.")
            )
            self.assertTrue(
                player.play_transition("warning", "You are looking straight.")
            )
            player._sounds.join()
            player._speech_queue.join()

        self.assertEqual(play_sound.call_count, 2)
        self.assertEqual(
            [call.args[0] for call in engine.say.call_args_list],
            ["You are looking left.", "You are looking straight."],
        )

    def test_alert_kinds_play_distinct_tone_patterns(self):
        beeps = Mock()
        with patch("sound_alerts.winsound", SimpleNamespace(Beep=beeps)):
            player = SoundAlertPlayer()

            for kind in ("warning", "critical", "face_missing"):
                self.assertTrue(player.play(kind))
            player._sounds.join()

        self.assertEqual(beeps.call_count, 10)

    def test_plays_custom_wav_alert_using_windows_memory_playback(self):
        play_sound = Mock()
        with patch(
            "sound_alerts.winsound",
            SimpleNamespace(PlaySound=play_sound, SND_MEMORY=4),
        ):
            player = SoundAlertPlayer()
            self.assertTrue(player.play("critical"))
            player._sounds.join()

        audio_data, flags = play_sound.call_args.args
        self.assertEqual(flags, 4)
        with wave.open(BytesIO(audio_data), "rb") as wav_file:
            self.assertEqual(wav_file.getnchannels(), 1)
            self.assertEqual(wav_file.getsampwidth(), 2)
            self.assertGreater(wav_file.getnframes(), 0)

    def test_speech_is_queued_and_spoken_by_the_audio_worker(self):
        engine = Mock()
        speech_module = SimpleNamespace(init=Mock(return_value=engine))
        with (
            patch("sound_alerts.winsound", SimpleNamespace(Beep=Mock())),
            patch.dict("sys.modules", {"pyttsx3": speech_module}),
        ):
            player = SoundAlertPlayer()
            self.assertTrue(
                player.play("device", "Phone detected. You are looking left.")
            )
            player._speech_queue.join()

        engine.say.assert_called_once_with("Phone detected. You are looking left.")
        engine.runAndWait.assert_called_once_with()

    def test_beep_failure_does_not_prevent_speech(self):
        engine = Mock()
        speech_module = SimpleNamespace(init=Mock(return_value=engine))
        with (
            patch(
                "sound_alerts.winsound",
                SimpleNamespace(
                    Beep=Mock(side_effect=RuntimeError("no audio device"))
                ),
            ),
            patch.dict("sys.modules", {"pyttsx3": speech_module}),
        ):
            player = SoundAlertPlayer()
            self.assertTrue(player.play("warning", "You are looking left."))
            player._sounds.join()
            player._speech_queue.join()

        engine.say.assert_called_once_with("You are looking left.")

    def test_beep_failure_uses_windows_system_fallback(self):
        message_beep = Mock()
        with patch(
            "sound_alerts.winsound",
            SimpleNamespace(
                Beep=Mock(side_effect=RuntimeError("no audio device")),
                MessageBeep=message_beep,
                MB_ICONHAND=16,
                MB_ICONEXCLAMATION=48,
            ),
        ):
            player = SoundAlertPlayer()
            self.assertTrue(player.play("critical"))
            player._sounds.join()

        message_beep.assert_called_once_with(16)

    def test_direction_speech_does_not_play_a_beep(self):
        engine = Mock()
        beeps = Mock()
        speech_module = SimpleNamespace(init=Mock(return_value=engine))
        with (
            patch("sound_alerts.winsound", SimpleNamespace(Beep=beeps)),
            patch.dict("sys.modules", {"pyttsx3": speech_module}),
        ):
            player = SoundAlertPlayer()
            self.assertTrue(player.speak("You are looking straight."))
            player._speech_queue.join()

        beeps.assert_not_called()
        engine.say.assert_called_once_with("You are looking straight.")

    def test_speech_accepts_each_direction_change(self):
        engine = Mock()
        speech_module = SimpleNamespace(init=Mock(return_value=engine))
        with (
            patch("sound_alerts.winsound", SimpleNamespace(Beep=Mock())),
            patch.dict("sys.modules", {"pyttsx3": speech_module}),
        ):
            player = SoundAlertPlayer()
            self.assertTrue(player.speak("You are looking left."))
            self.assertTrue(player.speak("You are looking right."))
            player._speech_queue.join()

        self.assertEqual(
            [call.args[0] for call in engine.say.call_args_list],
            ["You are looking left.", "You are looking right."],
        )

    def test_tone_plays_while_speech_worker_is_busy(self):
        speech_started = threading.Event()
        release_speech = threading.Event()
        tone_played = threading.Event()
        engine = Mock()
        engine.runAndWait.side_effect = lambda: (
            speech_started.set(),
            release_speech.wait(2.0),
        )
        speech_module = SimpleNamespace(init=Mock(return_value=engine))
        with (
            patch(
                "sound_alerts.winsound",
                SimpleNamespace(Beep=lambda frequency, duration: tone_played.set()),
            ),
            patch.dict("sys.modules", {"pyttsx3": speech_module}),
        ):
            player = SoundAlertPlayer()
            player.speak("Earlier announcement.")
            try:
                self.assertTrue(speech_started.wait(0.5))
                self.assertTrue(player.play("warning"))
                self.assertTrue(tone_played.wait(0.5))
            finally:
                release_speech.set()
                player._sounds.join()
                player._speech_queue.join()


if __name__ == "__main__":
    unittest.main()
