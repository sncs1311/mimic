"""
Hand tracking thread. Wraps MediaPipe Hands, reads frames from the
configured webcam, and publishes the latest tracking result (landmarks +
left/right handedness) plus the raw frame (with overlay drawn) for the UI.

Runs entirely on its own QThread so frame capture + MediaPipe inference
never blocks the UI thread. The gesture classifier / cursor controller
consume HandFrame snapshots via a callback, not via shared mutable state,
to avoid races.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import mediapipe as mp
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from .config import SETTINGS

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


@dataclass
class HandSnapshot:
    """One hand's landmarks for a single frame, normalized image coords."""
    label: str  # "Right" or "Left" as reported by MediaPipe (camera-mirror corrected)
    landmarks: list  # list of (x, y, z) normalized
    score: float


@dataclass
class TrackingFrame:
    timestamp: float
    hands: dict  # label -> HandSnapshot
    frame_bgr: Optional[np.ndarray]  # annotated frame for preview, or None if not requested


class HandTrackerThread(QThread):
    frame_ready = pyqtSignal(object)  # emits TrackingFrame

    def __init__(self, camera_index: int = None, want_preview: bool = True, parent=None):
        super().__init__(parent)
        self.camera_index = camera_index if camera_index is not None else SETTINGS.camera_index
        self.want_preview = want_preview
        self._running = False
        self._cap = None

    def stop(self):
        self._running = False
        self.wait(2000)

    def set_camera(self, index: int):
        self.camera_index = index
        if self._cap is not None:
            self._cap.release()
            backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
            self._cap = cv2.VideoCapture(self.camera_index, backend)
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, SETTINGS.capture_width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SETTINGS.capture_height)
            self._cap.set(cv2.CAP_PROP_FPS, SETTINGS.capture_fps)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def run(self):
        self._running = True
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        self._cap = cv2.VideoCapture(self.camera_index, backend)
        # Cap resolution/fps: high-res external cameras (e.g. DJI Osmo Pocket)
        # otherwise force MediaPipe + the UI to process far more pixels per
        # frame than gesture tracking needs, which is the main cause of lag.
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, SETTINGS.capture_width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SETTINGS.capture_height)
        self._cap.set(cv2.CAP_PROP_FPS, SETTINGS.capture_fps)
        # Lower buffer/resolution settings can reduce latency on many webcams;
        # leave resolution at default but request a high FPS if supported.
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        with mp_hands.Hands(
            model_complexity=0,  # lowest-latency model; still accurate enough for gestures
            max_num_hands=2,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        ) as hands:
            while self._running:
                if self._cap is None or not self._cap.isOpened():
                    time.sleep(0.05)
                    continue

                ok, frame = self._cap.read()
                if not ok:
                    time.sleep(0.01)
                    continue

                # Mirror horizontally so movement feels natural (like a mirror).
                # MediaPipe's left/right handedness model assumes mirror-
                # convention input. Most webcams deliver a raw (non-mirrored)
                # feed, so we flip it here. Some external cameras/drivers
                # (e.g. DJI Osmo Pocket's capture driver) already output a
                # mirrored feed, in which case flipping again would double-
                # mirror the preview -- turn mirror_camera off in Settings
                # for those, and the raw feed is used as-is (still correct
                # mirror-convention input for MediaPipe, just sourced
                # differently).
                if SETTINGS.mirror_camera:
                    frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                result = hands.process(rgb)
                rgb.flags.writeable = True

                hands_dict = {}
                if result.multi_hand_landmarks and result.multi_handedness:
                    for lm_set, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
                        raw_label = handedness.classification[0].label  # "Left"/"Right" pre-mirror
                        score = handedness.classification[0].score
                        # Because we flipped the frame, MediaPipe's left/right
                        # classification (computed on the flipped image) is
                        # already correct from the user's own point of view
                        # (i.e. their right hand shows on the right side and is
                        # labeled "Right"). No further correction needed.
                        label = raw_label
                        coords = [(p.x, p.y, p.z) for p in lm_set.landmark]
                        hands_dict[label] = HandSnapshot(label=label, landmarks=coords, score=score)

                        if self.want_preview:
                            mp_drawing.draw_landmarks(
                                frame,
                                lm_set,
                                mp_hands.HAND_CONNECTIONS,
                                mp_styles.get_default_hand_landmarks_style(),
                                mp_styles.get_default_hand_connections_style(),
                            )

                tframe = TrackingFrame(
                    timestamp=time.time(),
                    hands=hands_dict,
                    frame_bgr=frame if self.want_preview else None,
                )
                self.frame_ready.emit(tframe)

        if self._cap is not None:
            self._cap.release()
            self._cap = None
