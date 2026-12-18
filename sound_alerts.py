"""Play cooldown-limited Windows sound alerts off the camera thread."""

from array import array
import io
import logging
import math
import queue
import sys
import threading
import time
import wave

try:
    import winsound
except ImportError:
    winsound = None


class SoundAlertPlayer:
    _PATTERNS = {
        "warning": ((740, 220), (980, 260), (740, 220)),
        "critical": ((1320, 170), (740, 210), (1320, 170), (740, 420)),
        "device": ((1040, 170), (1040, 170)),
        "face_missing": ((920, 200), (690, 200), (920, 220)),
    }
    _SAMPLE_RATE = 22050

    def __init__(self, cooldown_seconds: float = 2.0) -> None:
        if cooldown_seconds < 0:
            raise ValueError("cooldown_seconds cannot be negative")
        self._cooldown_seconds = cooldown_seconds
        self._last_played: dict[str, float] = {}
        self._wav_patterns = {
            kind: self._make_wav(pattern)
            for kind, pattern in self._PATTERNS.items()
        }
        self._lock = threading.Lock()
        self._sounds: queue.Queue[str] = queue.Queue()
        self._speech_queue: queue.Queue[str] = queue.Queue()
        self._sound_thread: threading.Thread | None = None
        self._speech_thread: threading.Thread | None = None
        self._speech_engine = None
        self._speech_unavailable = False
        self._enabled = True
        if winsound is None:
            logging.warning("Beep alerts are unavailable because winsound is missing")

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable all tones and spoken announcements."""
        with self._lock:
            self._enabled = bool(enabled)

    def play(self, kind: str, speech: str | None = None) -> bool:
        return self._queue_alert(kind, speech, bypass_cooldown=False)

    def play_transition(self, kind: str, speech: str) -> bool:
        """Play a direction-change cue even if the same tone played recently."""
        return self._queue_alert(kind, speech, bypass_cooldown=True)

    def _queue_alert(
        self, kind: str, speech: str | None, *, bypass_cooldown: bool
    ) -> bool:
        if kind not in self._PATTERNS:
            raise ValueError(f"Unknown sound alert: {kind}")
        if speech is not None and not speech.strip():
            raise ValueError("Speech text cannot be empty")
        with self._lock:
            if not self._enabled:
                return False
            if winsound is None and speech is None:
                return False
            now = time.monotonic()
            queued = False
            last_played = self._last_played.get(kind)
            should_play = (
                bypass_cooldown
                or last_played is None
                or now - last_played >= self._cooldown_seconds
            )
            if winsound is not None and should_play:
                self._last_played[kind] = now
                self._start_sound_worker()
                self._sounds.put(kind)
                queued = True
            if speech:
                self._start_speech_worker()
                self._speech_queue.put(speech)
                queued = True
        return queued

    def speak(self, text: str) -> bool:
        """Queue a spoken announcement without playing an alert tone."""
        if not text.strip():
            raise ValueError("Speech text cannot be empty")

        with self._lock:
            if not self._enabled:
                return False
            self._start_speech_worker()
            self._speech_queue.put(text)
        return True

    def _start_sound_worker(self) -> None:
        if self._sound_thread is None or not self._sound_thread.is_alive():
            self._sound_thread = threading.Thread(
                target=self._play_sounds,
                name="exam-sound-alerts",
                daemon=True,
            )
            self._sound_thread.start()

    def _start_speech_worker(self) -> None:
        if self._speech_thread is None or not self._speech_thread.is_alive():
            self._speech_thread = threading.Thread(
                target=self._speak_queued,
                name="exam-speech-alerts",
                daemon=True,
            )
            self._speech_thread.start()

    def _play_sounds(self) -> None:
        while True:
            kind = self._sounds.get()
            try:
                if winsound is not None:
                    try:
                        play_sound = getattr(winsound, "PlaySound", None)
                        memory_flag = getattr(winsound, "SND_MEMORY", None)
                        if play_sound is not None and memory_flag is not None:
                            play_sound(self._wav_patterns[kind], memory_flag)
                        else:
                            for frequency, duration in self._PATTERNS[kind]:
                                winsound.Beep(frequency, duration)
                    except (OSError, RuntimeError) as exc:
                        logging.warning("Could not play %s sound alert: %s", kind, exc)
                        self._play_system_fallback(kind)
            finally:
                self._sounds.task_done()

    @classmethod
    def _make_wav(cls, pattern: tuple[tuple[int, int], ...]) -> bytes:
        samples = array("h")
        for note_index, (frequency, duration_ms) in enumerate(pattern):
            frame_count = int(cls._SAMPLE_RATE * duration_ms / 1000)
            fade_in_frames = max(1, int(cls._SAMPLE_RATE * 0.012))
            fade_out_frames = max(1, int(cls._SAMPLE_RATE * 0.045))
            for frame_index in range(frame_count):
                envelope = min(
                    1.0,
                    frame_index / fade_in_frames,
                    (frame_count - frame_index) / fade_out_frames,
                )
                phase = 2.0 * math.pi * frequency * frame_index / cls._SAMPLE_RATE
                tone = (
                    math.sin(phase)
                    + 0.38 * math.sin(phase * 3)
                    + 0.12 * math.sin(phase * 5)
                )
                samples.append(int(32767 * 0.58 * envelope * tone / 1.5))
            if note_index < len(pattern) - 1:
                samples.extend(array("h", [0] * int(cls._SAMPLE_RATE * 0.035)))

        if samples.itemsize != 2:
            raise RuntimeError("16-bit audio samples are not supported")
        if sys.byteorder != "little":
            samples.byteswap()
        output = io.BytesIO()
        with wave.open(output, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(cls._SAMPLE_RATE)
            wav_file.writeframes(samples.tobytes())
        return output.getvalue()

    def _play_system_fallback(self, kind: str) -> None:
        if winsound is None or not hasattr(winsound, "MessageBeep"):
            return
        try:
            icon = (
                getattr(winsound, "MB_ICONHAND", 0)
                if kind == "critical"
                else getattr(winsound, "MB_ICONEXCLAMATION", 0)
            )
            winsound.MessageBeep(icon)
        except (OSError, RuntimeError) as exc:
            logging.warning("Could not play fallback sound for %s: %s", kind, exc)

    def _speak_queued(self) -> None:
        comtypes_module = None
        try:
            import comtypes

            comtypes_module = comtypes
            comtypes_module.CoInitialize()
        except (ImportError, OSError, RuntimeError) as exc:
            logging.debug("Could not initialize speech COM thread: %s", exc)
        while True:
            speech = self._speech_queue.get()
            try:
                self._speak(speech)
            finally:
                self._speech_queue.task_done()

    def _speak(self, text: str) -> None:
        if self._speech_unavailable:
            return
        try:
            import comtypes
            import pyttsx3
        except ImportError as exc:
            self._speech_unavailable = True
            logging.warning("Speech alerts are unavailable: %s", exc)
            return

        if self._speech_engine is None:
            try:
                self._speech_engine = pyttsx3.init()
                self._speech_engine.setProperty("volume", 1.0)
            except (OSError, RuntimeError, comtypes.COMError) as exc:
                self._speech_unavailable = True
                logging.warning("Could not initialize speech alerts: %s", exc)
                return
        try:
            self._speech_engine.say(text)
            self._speech_engine.runAndWait()
        except (OSError, RuntimeError, comtypes.COMError) as exc:
            self._speech_unavailable = True
            logging.warning("Could not speak alert: %s", exc)
