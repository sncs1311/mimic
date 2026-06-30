"""
Central configuration / tunables for the gesture+voice cursor app.
All values here are meant to be live-editable from the Settings panel;
this module just holds defaults and is mutated in place at runtime
(SETTINGS is a singleton dict-like object imported everywhere).
"""

from dataclasses import dataclass, field, asdict
import json
import os

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "user_settings.json")


@dataclass
class Settings:
    # ---- General ----
    dominant_hand: str = "Right"  # "Right" or "Left"

    # ---- Camera / Mic ----
    camera_index: int = 0
    mic_index: int = -1  # -1 = system default
    mirror_camera: bool = True  # some external cams (e.g. DJI Osmo Pocket) already
                                  # output a mirrored feed; disable this if your
                                  # preview looks "double-flipped" vs the native camera app
    # Capture resolution actually requested from the camera. Many external
    # cameras (e.g. DJI Osmo Pocket) default to a much higher resolution than
    # needed for gesture tracking, which directly slows down both MediaPipe
    # inference and the UI redraw -- capping this is the single biggest lever
    # for responsiveness.
    capture_width: int = 640
    capture_height: int = 480
    capture_fps: int = 30

    # ---- Gesture hold thresholding ----
    # number of consecutive stable frames required before a discrete
    # (non-motion) gesture fires
    gesture_hold_frames: int = 6

    # stricter hold requirement for pinky-dependent gestures (cut, paste,
    # ctrl+alt) since the pinky landmark is the least reliable
    pinky_gesture_hold_frames: int = 10
    pinky_extra_angle_margin_deg: float = 8.0  # extra strictness on curl/extend angle

    # ---- Click / drag / double-click timing ----
    click_timing_window_ms: int = 280  # quick pinch-release under this = single click
    double_click_window_ms: int = 280  # two pinches within this = double-click
    pinch_distance_threshold: float = 0.045  # normalized hand-landmark distance

    # ---- Motion gestures (scroll / volume / tab-view) ----
    scroll_sensitivity: float = 1.0
    volume_sensitivity: float = 1.0
    tab_flick_velocity_threshold: float = 0.035  # normalized units/frame
    motion_smoothing_alpha: float = 0.5  # EMA smoothing factor for relative motion

    # ---- Cursor mapping ----
    cursor_smoothing_alpha: float = 0.6  # EMA smoothing for absolute cursor position
                                           # (higher = snappier/less lag, lower = smoother/laggier)
    cursor_sensitivity: float = 3.0  # gain multiplier around the center of frame.
                                       # 1.0 = full frame maps 1:1 to screen (need
                                       # to reach literal camera edges for screen
                                       # corners). Higher = smaller hand movements
                                       # cover the whole screen. Range ~1-15.

    # ---- Safety ----
    os_control_enabled: bool = False  # MUST default to False
    safety_hotkey: str = "ctrl+alt+g"  # toggles os_control_enabled

    # ---- Voice ----
    whisper_model_size: str = "base.en"
    whisper_device: str = "cpu"  # "cpu" or "cuda"

    def save(self):
        with open(CONFIG_PATH, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls):
        if os.path.exists(CONFIG_PATH):
            try:
                with open(CONFIG_PATH, "r") as f:
                    data = json.load(f)
                return cls(**{**asdict(cls()), **data})
            except Exception:
                return cls()
        return cls()


# Singleton instance used app-wide. Mutate attributes in place;
# call SETTINGS.save() to persist.
SETTINGS = Settings.load()
