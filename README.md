# Gesture + Voice Controlled OS Cursor (Windows)

MVP build. Webcam-driven hand-gesture mouse control + local voice dictation,
built on MediaPipe Hands + PyAutoGUI + faster-whisper + PyQt6.

## What's implemented in this MVP

- Live webcam preview with hand-landmark overlay (Home tab)
- Dominant-hand cursor movement (open hand) + pinch click / click-hold-drag / double-click,
  with proper timing-window disambiguation
- Dominant-hand scroll (thumb-only pose + vertical motion) and copy/paste
  (fist / pinky-index-thumb pose)
- Non-dominant-hand Ctrl and Shift modifiers, held continuously and combined
  with dominant-hand clicks (e.g. Ctrl+Click)
- OS-control safety toggle, default OFF, plus a global hotkey (`ctrl+alt+g`
  by default) to flip it from anywhere
- One voice dictation flow: press Start Dictation, speak, press Stop —
  transcribed text is typed into whatever field has OS focus
- Gesture reference tab showing the full planned gesture table, with
  "Implemented" vs "Planned" status per row
- Settings tab: dominant hand, hold-threshold tuning, click timing,
  scroll/volume sensitivity, voice model size

The architecture (gesture_classifier.py especially) is built to support the
**entire** gesture table from the spec — cut, volume, tab-view, Alt /
Alt+Shift / Ctrl+Shift / Ctrl+Alt modifiers are already classified and
hold-debounced, they're just not yet wired to `cursor_controller` actions
or marked "Implemented" in the reference tab. Wiring them up is adding a
branch in `cursor_controller.handle_event()` / `main_window.py`'s
`IMPLEMENTED_MVP` set — no rewrite needed.

## Requirements

Windows 10/11. Python 3.10+ recommended.

```
pip install -r requirements.txt
```

Notes:
- `keyboard` (for the global safety-toggle hotkey) requires running the app
  as Administrator on Windows to register global hotkeys reliably. If you'd
  rather not run as admin, just use the on-screen safety toggle button —
  everything else works without elevation.
- First voice dictation run will download the selected Whisper model
  (`base.en` by default, ~140MB) via faster-whisper/huggingface — needs
  internet once, then it's cached locally and fully offline.
- For phone-as-webcam, install DroidCam or Iriun on your phone + the Windows
  client, which exposes it as a regular camera index — select it from the
  "Webcam" dropdown like any other camera.

## Run

```
python app.py
```

## How it works, briefly

- `hand_tracker.py` — MediaPipe Hands on its own `QThread`, mirrors the
  frame and emits landmarks + handedness + an annotated preview every frame.
- `gesture_classifier.py` — pure logic, no I/O: rotation-invariant
  finger-extension via joint angles, pose matching, per-pose hold-frame
  debouncing (stricter for pinky-dependent poses), a pinch
  click/drag/double-click state machine driven by timing windows, EMA-smoothed
  motion tracking for scroll/volume/flick, and continuous modifier-state
  tracking for the non-dominant hand. Dominant/non-dominant vocabularies are
  fully separate pose lists keyed off `SETTINGS.dominant_hand`, so a shape
  performed on the wrong hand can never match the other hand's table.
- `cursor_controller.py` — the only place that calls PyAutoGUI. Everything
  except `modifier_changed` bookkeeping is gated behind
  `SETTINGS.os_control_enabled`.
- `voice_input.py` — push-to-talk style recorder thread (`sounddevice`) +
  `faster-whisper` transcription, typed via PyAutoGUI (also gated by the
  safety toggle, since it's OS-level input too).
- `main_window.py` — PyQt6 UI wiring it all together.
- `config.py` — single `Settings` dataclass, all tunables in one place,
  persisted to `user_settings.json` next to the package.

## Known tuning notes for real-world testing

- Thumb extension is detected via tip-to-index-MCP distance relative to a
  baseline (angle-based detection doesn't work well for the thumb's natural
  bend). The `1.15` multiplier in `compute_finger_state()` is a starting
  point — tune it if your thumb gestures feel too sensitive/insensitive.
- `gesture_hold_frames` (6) and `pinky_gesture_hold_frames` (10) are frame
  counts, so their effective time depends on your webcam's actual FPS —
  adjust in Settings if gestures feel sluggish or jittery at your framerate.
- `cursor_sensitivity` (default 3.0x) is a gain multiplier around frame-
  center — at 1.0x you'd need to reach the literal camera edges to hit
  screen corners; higher values let small hand movements cover the whole
  screen. Tunable live in Settings, range 1x-15x.
- `cursor_smoothing_alpha` (default 0.6) trades off responsiveness vs.
  jitter smoothing — higher is snappier/less lag, lower is smoother but
  laggier. Tunable live in Settings.
- Capture resolution (default 640x480 @30fps) is capped deliberately —
  external cameras like the DJI Osmo Pocket otherwise feed much higher-res
  frames than gesture tracking needs, which slows down both MediaPipe
  inference and the UI redraw. Lower it further (e.g. 320x240) in Settings
  if things still feel laggy on your machine; raise it only if detection
  accuracy suffers at low res.
