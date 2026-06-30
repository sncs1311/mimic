"""
Voice-to-text dictation. MVP flow: user toggles "Start Dictation", speaks,
toggles "Stop Dictation" (or hotkey) -- audio is transcribed locally via
faster-whisper and the resulting text is typed into whatever field
currently has OS focus via PyAutoGUI.

Recording runs on a QThread so it never blocks the UI. Transcription is
kicked off after recording stops (also off the UI thread) since
faster-whisper inference, even on small models, takes longer than a single
frame budget.
"""

from __future__ import annotations

import queue
import tempfile
import wave
import os

import numpy as np
import sounddevice as sd
from PyQt6.QtCore import QThread, pyqtSignal

from .config import SETTINGS

SAMPLE_RATE = 16000  # whisper expects 16kHz mono


class VoiceRecorderThread(QThread):
    """Records mic audio into memory until stop() is called, then emits
    transcription_ready with the resulting text (empty string on failure)."""

    transcription_ready = pyqtSignal(str)
    status_changed = pyqtSignal(str)  # "recording" | "transcribing" | "idle" | "error: ..."

    def __init__(self, mic_index: int = None, parent=None):
        super().__init__(parent)
        self.mic_index = mic_index if mic_index is not None else (
            None if SETTINGS.mic_index < 0 else SETTINGS.mic_index
        )
        self._frames: list[np.ndarray] = []
        self._stream: sd.InputStream | None = None
        self._stop_requested = False
        self._model = None

    def _audio_callback(self, indata, frames, time_info, status):
        self._frames.append(indata.copy())

    def run(self):
        self.status_changed.emit("recording")
        self._frames = []
        self._stop_requested = False

        try:
            self._stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                device=self.mic_index,
                callback=self._audio_callback,
            )
            self._stream.start()
        except Exception as e:
            self.status_changed.emit(f"error: failed to open mic ({e})")
            self.transcription_ready.emit("")
            return

        while not self._stop_requested:
            self.msleep(50)

        self._stream.stop()
        self._stream.close()

        if not self._frames:
            self.status_changed.emit("idle")
            self.transcription_ready.emit("")
            return

        audio = np.concatenate(self._frames, axis=0).flatten()

        self.status_changed.emit("transcribing")
        text = self._transcribe(audio)
        self.status_changed.emit("idle")
        self.transcription_ready.emit(text)

    def request_stop(self):
        self._stop_requested = True

    def _transcribe(self, audio: np.ndarray) -> str:
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            self.status_changed.emit("error: faster-whisper not installed")
            return ""

        if self._model is None:
            self._model = WhisperModel(
                SETTINGS.whisper_model_size,
                device=SETTINGS.whisper_device,
                compute_type="int8" if SETTINGS.whisper_device == "cpu" else "float16",
            )

        segments, _info = self._model.transcribe(audio, language="en", beam_size=1)
        return " ".join(seg.text.strip() for seg in segments).strip()


def type_text(text: str):
    """Types text into the currently-focused OS field. Gated by the same
    safety toggle as cursor/click control, since it's also OS-level input."""
    if not text:
        return
    if not SETTINGS.os_control_enabled:
        return
    import pyautogui
    pyautogui.typewrite(text, interval=0.01)
