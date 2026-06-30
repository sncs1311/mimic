"""
Main PyQt6 application window. Wires together:
  HandTrackerThread -> GestureClassifier -> CursorController
and hosts the voice dictation flow + all required UI panels:
  - Homescreen: safety toggle, webcam preview w/ landmark overlay, source selectors
  - Gesture reference panel: full gesture -> action table, flags MVP-implemented ones
  - Settings: dominant hand, thresholds, sensitivities, voice model, sources
"""

from __future__ import annotations

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap, QFont
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QTabWidget, QComboBox, QSlider, QGroupBox, QTableWidget,
    QTableWidgetItem, QHeaderView, QFrame, QSizePolicy, QCheckBox
)

from .config import SETTINGS
from .hand_tracker import HandTrackerThread, TrackingFrame
from .gesture_classifier import GestureClassifier
from .cursor_controller import CursorController
from .voice_input import VoiceRecorderThread, type_text

try:
    import keyboard as global_hotkeys  # global (system-wide) hotkey support
    HAS_GLOBAL_HOTKEYS = True
except ImportError:
    HAS_GLOBAL_HOTKEYS = False


IMPLEMENTED_MVP = {
    "Cursor movement", "Left click", "Click-hold / drag", "Double-click",
    "Scroll up/down", "Copy (Ctrl+C)", "Paste (Ctrl+V)",
    "Ctrl", "Shift",
}

DOMINANT_TABLE = [
    ("Cursor movement", "Open hand, cursor follows palm position"),
    ("Left click", "Thumb+index pinch, quick tap-release"),
    ("Click-hold / drag", "Pinch held past threshold; drag until release"),
    ("Double-click", "Pinch twice within timing window"),
    ("Scroll up/down", "Thumb extended only, vertical motion"),
    ("Volume up/down", "Index+middle+ring extended, vertical motion"),
    ("Copy (Ctrl+C)", "Closed fist"),
    ("Cut (Ctrl+X)", "Thumb+pinky extended, others curled"),
    ("Paste (Ctrl+V)", "Pinky+index+thumb extended, middle+ring curled"),
    ("Tab/Task view", "Thumb extended, quick leftward flick"),
]

NONDOMINANT_TABLE = [
    ("Ctrl", "Index finger extended only"),
    ("Shift", "Index+middle extended"),
    ("Alt", "Index+middle+ring extended"),
    ("Alt+Shift", "Open palm, all 5 extended"),
    ("Ctrl+Shift", "Closed fist"),
    ("Ctrl+Alt", "Pinky+thumb+index extended, middle+ring curled"),
]


class HomeTab(QWidget):
    def __init__(self, window: "MainWindow"):
        super().__init__()
        self.window_ref = window
        layout = QVBoxLayout(self)

        # --- Safety toggle ---
        safety_box = QGroupBox("OS Cursor Control (Safety Toggle)")
        safety_layout = QHBoxLayout(safety_box)
        self.safety_btn = QPushButton("OS CONTROL: OFF")
        self.safety_btn.setCheckable(True)
        self.safety_btn.setMinimumHeight(50)
        self.safety_btn.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
        self._style_safety_button(False)
        self.safety_btn.clicked.connect(self.toggle_safety)
        safety_layout.addWidget(self.safety_btn)
        hint = QLabel(f"Hotkey: {SETTINGS.safety_hotkey}" if HAS_GLOBAL_HOTKEYS else
                      "Hotkey unavailable (install 'keyboard' package + run as admin)")
        hint.setStyleSheet("color: gray;")
        safety_layout.addWidget(hint)
        layout.addWidget(safety_box)

        # --- Webcam preview ---
        preview_box = QGroupBox("Camera Preview")
        preview_layout = QVBoxLayout(preview_box)
        self.preview_label = QLabel("Camera off")
        self.preview_label.setMinimumSize(480, 360)
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setStyleSheet("background:#111; color:#888; border-radius:6px;")
        preview_layout.addWidget(self.preview_label)

        src_row = QHBoxLayout()
        src_row.addWidget(QLabel("Webcam:"))
        self.camera_combo = QComboBox()
        self.camera_combo.addItems([f"Camera {i}" for i in range(4)])
        self.camera_combo.setCurrentIndex(SETTINGS.camera_index)
        self.camera_combo.currentIndexChanged.connect(self.on_camera_changed)
        src_row.addWidget(self.camera_combo)

        src_row.addWidget(QLabel("Mic:"))
        self.mic_combo = QComboBox()
        self._populate_mics()
        self.mic_combo.currentIndexChanged.connect(self.on_mic_changed)
        src_row.addWidget(self.mic_combo)
        preview_layout.addLayout(src_row)

        self.mirror_checkbox = QCheckBox("Mirror camera feed (turn off if preview looks reversed vs. your camera app)")
        self.mirror_checkbox.setChecked(SETTINGS.mirror_camera)
        self.mirror_checkbox.toggled.connect(self.on_mirror_toggled)
        preview_layout.addWidget(self.mirror_checkbox)

        layout.addWidget(preview_box)

        # --- Status row ---
        status_box = QGroupBox("Live Status")
        status_layout = QGridLayout(status_box)
        self.dom_hand_label = QLabel("Dominant hand: not detected")
        self.nondom_hand_label = QLabel("Modifiers: none")
        self.last_action_label = QLabel("Last action: -")
        status_layout.addWidget(self.dom_hand_label, 0, 0)
        status_layout.addWidget(self.nondom_hand_label, 1, 0)
        status_layout.addWidget(self.last_action_label, 2, 0)
        layout.addWidget(status_box)

        # --- Voice dictation ---
        voice_box = QGroupBox("Voice Dictation")
        voice_layout = QHBoxLayout(voice_box)
        self.dictate_btn = QPushButton("Start Dictation")
        self.dictate_btn.setCheckable(True)
        self.dictate_btn.clicked.connect(self.toggle_dictation)
        voice_layout.addWidget(self.dictate_btn)
        self.dictate_status = QLabel("Click into a text field, then press Start.")
        voice_layout.addWidget(self.dictate_status)
        layout.addWidget(voice_box)

        layout.addStretch(1)

    def _populate_mics(self):
        self.mic_combo.clear()
        self.mic_combo.addItem("System default")
        try:
            import sounddevice as sd
            for i, dev in enumerate(sd.query_devices()):
                if dev.get("max_input_channels", 0) > 0:
                    self.mic_combo.addItem(f"{i}: {dev['name']}")
        except Exception:
            pass

    def _style_safety_button(self, on: bool):
        if on:
            self.safety_btn.setText("OS CONTROL: ON")
            self.safety_btn.setStyleSheet("background-color:#2ecc71; color:white;")
        else:
            self.safety_btn.setText("OS CONTROL: OFF")
            self.safety_btn.setStyleSheet("background-color:#e74c3c; color:white;")

    def toggle_safety(self):
        SETTINGS.os_control_enabled = self.safety_btn.isChecked()
        self._style_safety_button(SETTINGS.os_control_enabled)

    def set_safety_state(self, on: bool):
        self.safety_btn.setChecked(on)
        SETTINGS.os_control_enabled = on
        self._style_safety_button(on)

    def on_camera_changed(self, idx: int):
        SETTINGS.camera_index = idx
        self.window_ref.restart_tracker()

    def on_mic_changed(self, idx: int):
        SETTINGS.mic_index = idx - 1  # -1 = "System default" entry

    def on_mirror_toggled(self, checked: bool):
        SETTINGS.mirror_camera = checked

    def toggle_dictation(self):
        self.window_ref.toggle_dictation(self.dictate_btn.isChecked())

    def update_preview(self, frame_bgr: np.ndarray):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(
            self.preview_label.width(), self.preview_label.height(),
            Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.FastTransformation)
        self.preview_label.setPixmap(pix)


class GestureReferenceTab(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Dominant hand gestures"))
        layout.addWidget(self._make_table(DOMINANT_TABLE))
        layout.addWidget(QLabel("Non-dominant hand gestures (modifiers, held state)"))
        layout.addWidget(self._make_table(NONDOMINANT_TABLE))
        note = QLabel("Green = implemented in this build. Gray = planned, not yet wired up.")
        note.setStyleSheet("color: gray;")
        layout.addWidget(note)

    def _make_table(self, rows):
        table = QTableWidget(len(rows), 3)
        table.setHorizontalHeaderLabels(["Action", "Gesture", "Status"])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.verticalHeader().setVisible(False)
        for r, (action, gesture) in enumerate(rows):
            table.setItem(r, 0, QTableWidgetItem(action))
            table.setItem(r, 1, QTableWidgetItem(gesture))
            implemented = action in IMPLEMENTED_MVP
            status_item = QTableWidgetItem("Implemented" if implemented else "Planned")
            status_item.setBackground(Qt.GlobalColor.darkGreen if implemented else Qt.GlobalColor.darkGray)
            table.setItem(r, 2, status_item)
        table.setMinimumHeight(40 + 30 * len(rows))
        return table


class SettingsTab(QWidget):
    def __init__(self, window: "MainWindow"):
        super().__init__()
        self.window_ref = window
        layout = QVBoxLayout(self)

        hand_box = QGroupBox("Dominant hand")
        hand_layout = QHBoxLayout(hand_box)
        self.hand_combo = QComboBox()
        self.hand_combo.addItems(["Right", "Left"])
        self.hand_combo.setCurrentText(SETTINGS.dominant_hand)
        self.hand_combo.currentTextChanged.connect(self.on_hand_changed)
        hand_layout.addWidget(self.hand_combo)
        layout.addWidget(hand_box)

        layout.addWidget(self._slider_row(
            "Gesture hold frames", 1, 20, SETTINGS.gesture_hold_frames,
            lambda v: setattr(SETTINGS, "gesture_hold_frames", v)))
        layout.addWidget(self._slider_row(
            "Pinky gesture hold frames", 1, 30, SETTINGS.pinky_gesture_hold_frames,
            lambda v: setattr(SETTINGS, "pinky_gesture_hold_frames", v)))
        layout.addWidget(self._slider_row(
            "Click timing window (ms)", 100, 600, SETTINGS.click_timing_window_ms,
            lambda v: setattr(SETTINGS, "click_timing_window_ms", v)))
        layout.addWidget(self._slider_row(
            "Scroll sensitivity (x10)", 1, 30, int(SETTINGS.scroll_sensitivity * 10),
            lambda v: setattr(SETTINGS, "scroll_sensitivity", v / 10)))
        layout.addWidget(self._slider_row(
            "Volume sensitivity (x10)", 1, 30, int(SETTINGS.volume_sensitivity * 10),
            lambda v: setattr(SETTINGS, "volume_sensitivity", v / 10)))
        layout.addWidget(self._slider_row(
            "Cursor responsiveness (x100, higher = snappier)", 10, 95, int(SETTINGS.cursor_smoothing_alpha * 100),
            lambda v: setattr(SETTINGS, "cursor_smoothing_alpha", v / 100)))
        layout.addWidget(self._slider_row(
            "Cursor sensitivity (x10, higher = smaller hand movement covers whole screen)", 10, 150, int(SETTINGS.cursor_sensitivity * 10),
            lambda v: setattr(SETTINGS, "cursor_sensitivity", v / 10)))

        res_box = QGroupBox("Capture resolution (lower = faster / more responsive)")
        res_layout = QHBoxLayout(res_box)
        self.res_combo = QComboBox()
        self.res_options = [(320, 240), (640, 480), (960, 540), (1280, 720)]
        self.res_combo.addItems([f"{w}x{h}" for w, h in self.res_options])
        current = (SETTINGS.capture_width, SETTINGS.capture_height)
        if current in self.res_options:
            self.res_combo.setCurrentIndex(self.res_options.index(current))
        else:
            self.res_combo.setCurrentIndex(1)
        self.res_combo.currentIndexChanged.connect(self.on_resolution_changed)
        res_layout.addWidget(self.res_combo)
        layout.addWidget(res_box)

        voice_box = QGroupBox("Voice model")
        voice_layout = QHBoxLayout(voice_box)
        self.model_combo = QComboBox()
        self.model_combo.addItems(["tiny.en", "base.en", "small.en", "medium.en"])
        self.model_combo.setCurrentText(SETTINGS.whisper_model_size)
        self.model_combo.currentTextChanged.connect(
            lambda v: setattr(SETTINGS, "whisper_model_size", v))
        voice_layout.addWidget(QLabel("Model:"))
        voice_layout.addWidget(self.model_combo)
        layout.addWidget(voice_box)

        save_btn = QPushButton("Save settings")
        save_btn.clicked.connect(SETTINGS.save)
        layout.addWidget(save_btn)

        layout.addStretch(1)

    def on_hand_changed(self, text: str):
        SETTINGS.dominant_hand = text
        self.window_ref.gesture_classifier = GestureClassifier()  # reset hold-state

    def on_resolution_changed(self, idx: int):
        w, h = self.res_options[idx]
        SETTINGS.capture_width = w
        SETTINGS.capture_height = h
        self.window_ref.restart_tracker()

    def _slider_row(self, label_text, lo, hi, init, on_change):
        box = QFrame()
        row = QHBoxLayout(box)
        label = QLabel(f"{label_text}: {init}")
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setMinimum(lo)
        slider.setMaximum(hi)
        slider.setValue(init)

        def _changed(v):
            label.setText(f"{label_text}: {v}")
            on_change(v)

        slider.valueChanged.connect(_changed)
        row.addWidget(label)
        row.addWidget(slider)
        return box


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Gesture + Voice Cursor")
        self.resize(900, 760)

        self.gesture_classifier = GestureClassifier()
        self.cursor_controller = CursorController()
        self.tracker_thread: HandTrackerThread | None = None
        self.voice_thread: VoiceRecorderThread | None = None

        tabs = QTabWidget()
        self.home_tab = HomeTab(self)
        self.gestures_tab = GestureReferenceTab()
        self.settings_tab = SettingsTab(self)
        tabs.addTab(self.home_tab, "Home")
        tabs.addTab(self.gestures_tab, "Gesture Reference")
        tabs.addTab(self.settings_tab, "Settings")
        self.setCentralWidget(tabs)

        self.start_tracker()
        self._setup_global_hotkey()

    # ---- tracker lifecycle ----
    def start_tracker(self):
        self.tracker_thread = HandTrackerThread(camera_index=SETTINGS.camera_index, want_preview=True)
        self.tracker_thread.frame_ready.connect(self.on_frame)
        self.tracker_thread.start()

    def restart_tracker(self):
        if self.tracker_thread is not None:
            self.tracker_thread.stop()
        self.start_tracker()

    def on_frame(self, tframe: TrackingFrame):
        if tframe.frame_bgr is not None:
            self.home_tab.update_preview(tframe.frame_bgr)

        events = self.gesture_classifier.update(tframe)
        last_action = None
        for ev in events:
            self.cursor_controller.handle_event(ev)
            if ev.kind not in ("cursor_move", "drag_move"):
                last_action = ev.kind

        dom = SETTINGS.dominant_hand
        nondom = "Left" if dom == "Right" else "Right"
        self.home_tab.dom_hand_label.setText(
            f"Dominant hand ({dom}): {'detected' if dom in tframe.hands else 'not detected'}")
        mods = self.gesture_classifier.modifiers
        active_mods = [k for k, v in mods.items() if v]
        self.home_tab.nondom_hand_label.setText(
            f"Modifiers ({nondom} hand): {', '.join(active_mods) if active_mods else 'none'}")
        if last_action:
            self.home_tab.last_action_label.setText(f"Last action: {last_action}")

    # ---- voice dictation ----
    def toggle_dictation(self, starting: bool):
        if starting:
            self.voice_thread = VoiceRecorderThread()
            self.voice_thread.status_changed.connect(self.on_voice_status)
            self.voice_thread.transcription_ready.connect(self.on_transcription)
            self.voice_thread.start()
            self.home_tab.dictate_btn.setText("Stop Dictation")
        else:
            if self.voice_thread is not None:
                self.voice_thread.request_stop()
            self.home_tab.dictate_btn.setText("Start Dictation")

    def on_voice_status(self, status: str):
        self.home_tab.dictate_status.setText(f"Status: {status}")

    def on_transcription(self, text: str):
        if text:
            self.home_tab.dictate_status.setText(f'Typed: "{text}"')
            type_text(text + " ")
        else:
            self.home_tab.dictate_status.setText("No speech detected / dictation off.")
        self.home_tab.dictate_btn.setChecked(False)
        self.home_tab.dictate_btn.setText("Start Dictation")

    # ---- global safety hotkey ----
    def _setup_global_hotkey(self):
        if not HAS_GLOBAL_HOTKEYS:
            return
        try:
            global_hotkeys.add_hotkey(SETTINGS.safety_hotkey, self._hotkey_toggle_safety)
        except Exception:
            pass

    def _hotkey_toggle_safety(self):
        self.home_tab.set_safety_state(not SETTINGS.os_control_enabled)

    def closeEvent(self, event):
        if self.tracker_thread is not None:
            self.tracker_thread.stop()
        if self.voice_thread is not None:
            self.voice_thread.request_stop()
            self.voice_thread.wait(1000)
        self.cursor_controller.release_all_modifiers()
        SETTINGS.save()
        super().closeEvent(event)


def run():
    app = QApplication([])
    win = MainWindow()
    win.show()
    app.exec()
