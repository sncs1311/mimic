# Gesture + Voice Controlled OS Cursor (Windows)

Webcam-driven hand-gesture mouse control + local voice dictation, replacing
mouse and keyboard for everyday desktop use. Two-handed control: your
dominant hand *is* the cursor and drives clicks/scroll/copy/paste; your
non-dominant hand holds modifier keys (Ctrl/Shift/Alt) that combine with
whatever the dominant hand is doing.

Built on MediaPipe Hands, PyAutoGUI, faster-whisper, and PyQt6.

## What's implemented

- Dominant hand is the cursor — it tracks your hand position continuously,
  pausing only while you're actively holding another gesture (scroll,
  volume, copy, etc.)
- Pinch (thumb+index) click / click-hold-drag / double-click, with proper
  timing-window disambiguation
- Scroll (thumb-only pose + vertical motion) and copy/paste (fist /
  open-palm pose)
- Non-dominant-hand Ctrl and Shift modifiers, held continuously and combined
  with dominant-hand clicks (e.g. Ctrl+Click)
- OS-control safety toggle, **default OFF**, plus a global hotkey
  (`ctrl+alt+g` by default) to flip it from anywhere
- One voice dictation flow: press Start Dictation, speak, press Stop —
  transcribed text is typed into whatever field has OS focus, fully offline
  after the first model download
- Gesture reference tab showing the full gesture table, flagging which rows
  are wired up vs. planned
- Live-tunable settings: dominant hand, gesture hold thresholds, click
  timing, cursor sensitivity & responsiveness, scroll/volume sensitivity,
  capture resolution, camera mirroring, voice model size

The architecture (`gesture_classifier.py` especially) already supports the
**entire** gesture table — cut, volume, tab-view, and all six modifier
combos are classified and hold-debounced, they're just not all wired to
actions yet. Extending coverage means adding a branch in
`cursor_controller.handle_event()`, not a rewrite.

## Requirements

Windows 10/11, Python 3.10+.

```bash
pip install -r requirements.txt
```

> **Important:** pin `mediapipe==0.10.14`. Versions 0.10.30+ restructured
> the package and dropped the legacy `mp.solutions.hands` API this app
> relies on — `requirements.txt` already pins this for you.

Notes:
- `keyboard` (for the global safety-toggle hotkey) needs the app run as
  Administrator to register global hotkeys reliably on Windows. Without
  elevation, just use the on-screen safety toggle button instead — nothing
  else needs admin rights.
- First voice dictation run downloads the selected Whisper model (`base.en`
  by default, ~140MB) once via faster-whisper/Hugging Face, then runs fully
  offline.
- For phone-as-webcam, install DroidCam or Iriun on your phone + the
  Windows client — it shows up as a regular camera index in the Webcam
  dropdown.
- If your camera's preview looks mirrored relative to its native app (some
  external cameras, e.g. DJI Osmo Pocket, output an already-mirrored feed),
  toggle "Mirror camera feed" off in the Home tab.

## Run

```bash
python app.py
```

## How it works

| File | Responsibility |
|---|---|
| `hand_tracker.py` | MediaPipe Hands on its own `QThread`; captures, mirrors, and emits landmarks + handedness + annotated preview every frame. Capture resolution is capped (default 640x480) since high-res external cameras otherwise bottleneck both inference and UI redraw. |
| `gesture_classifier.py` | Pure logic, no I/O. Rotation-invariant finger-extension via joint angles, pose matching, per-pose hold-frame debouncing (stricter for pinky-dependent poses), a pinch click/drag/double-click timing state machine, EMA-smoothed motion tracking for scroll/volume/flick, and continuous modifier-state tracking. Dominant/non-dominant vocabularies are fully separate pose lists, so a shape performed on the wrong hand can never fire the other hand's action. |
| `cursor_controller.py` | The only place that calls PyAutoGUI. Everything except modifier-state bookkeeping is gated behind the safety toggle. Cursor mapping uses a gain multiplier around frame-center so small hand movements can cover the full screen. |
| `voice_input.py` | Push-to-talk recorder thread (`sounddevice`) + `faster-whisper` transcription, typed via PyAutoGUI (also safety-toggle gated). |
| `main_window.py` | PyQt6 UI: Home, Gesture Reference, and Settings tabs. |
| `config.py` | Single `Settings` dataclass — every tunable lives here, persisted to `user_settings.json`. |

## Tuning tips

- **Cursor sensitivity** (default 3.0x): gain multiplier around frame-center.
  Higher = smaller hand movements cover the whole screen, but amplifies
  camera jitter too. 4-5x is a comfortable starting point; bring it down for
  precision work, push it up for big sweeping navigation.
- **Cursor responsiveness** (default 0.6): trades lag vs. jitter smoothing.
  Higher = snappier but shakier; lower = smoother but laggier. If the cursor
  feels twitchy, lower it slightly rather than touching sensitivity.
- **Gesture hold frames** (6) / **pinky gesture hold frames** (10): how many
  consecutive stable frames a pose needs before it fires. Effective time
  depends on your actual capture FPS — adjust if gestures feel sluggish or
  trigger-happy.
- **Capture resolution**: drop to 320x240 if things still feel laggy;
  raise it only if detection accuracy suffers.
- Thumb extension is distance-based (angle detection doesn't work well for
  the thumb's natural bend) — the threshold multiplier in
  `compute_finger_state()` may need tuning per-camera if thumb gestures feel
  off.

## Roadmap

- Wire up the remaining gesture-table rows (cut, volume, tab-view, Alt /
  Alt+Shift / Ctrl+Shift / Ctrl+Alt) — already classified, just not yet
  connected to actions
- User-defined/custom gesture calibration
- OS-level text-field focus auto-detection instead of manual dictation toggle
- Per-application gesture profiles
- Voice + gesture fusion
