"""
Turns raw per-frame hand landmarks into semantic gesture events.

Responsibilities:
- Compute per-finger extended/curled state in a rotation-invariant way
  (joint angles, not just y-coordinate comparisons) so it works regardless
  of hand orientation on screen.
- Classify discrete poses (fist, open palm, pinch, etc.) per the gesture
  spec, with EXTRA strictness for pinky-dependent poses.
- Apply hold-thresholding: a discrete pose must be stable for N consecutive
  frames before it "fires" (prevents false triggers during transitions).
- Track motion gestures (scroll/volume/tab-flick) via frame-to-frame
  relative displacement of the wrist/palm point.
- Track the non-dominant hand's modifier state continuously (held, not
  one-shot).
- Strictly isolate dominant vs non-dominant gesture vocabularies: a pose
  performed on the wrong hand never fires the other hand's action.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Optional, Callable

from .config import SETTINGS
from .hand_tracker import HandSnapshot

# Landmark indices (MediaPipe Hands)
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20


def _angle(a, b, c) -> float:
    """Angle at point b formed by a-b-c, in degrees. ~180 = straight (extended)."""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    n1 = math.hypot(*v1)
    n2 = math.hypot(*v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    cos_a = max(-1.0, min(1.0, dot / (n1 * n2)))
    return math.degrees(math.acos(cos_a))


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


@dataclass
class FingerState:
    thumb: bool
    index: bool
    middle: bool
    ring: bool
    pinky: bool
    # raw angles, kept for pinky extra-confidence checks
    angles: dict


def compute_finger_state(lm: list, extra_pinky_margin: float = 0.0) -> FingerState:
    """lm: list of (x, y, z) normalized landmarks, 21 entries."""

    def joint_angle(mcp, pip, tip):
        return _angle(lm[mcp], lm[pip], lm[tip])

    idx_angle = joint_angle(INDEX_MCP, INDEX_PIP, INDEX_TIP)
    mid_angle = joint_angle(MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP)
    ring_angle = joint_angle(RING_MCP, RING_PIP, RING_TIP)
    pinky_angle = _angle(lm[PINKY_MCP], lm[PINKY_PIP], lm[PINKY_TIP])

    # Thumb: angle at IP joint is unreliable for extension (thumb always
    # somewhat bent); use distance of tip from the palm (index MCP) relative
    # to thumb MCP->index MCP distance instead.
    thumb_extension = _dist(lm[THUMB_TIP], lm[INDEX_MCP])
    thumb_baseline = _dist(lm[THUMB_MCP], lm[INDEX_MCP])
    thumb_extended = thumb_extension > thumb_baseline * 1.15

    EXT_THRESHOLD = 150.0  # degrees; > this counts as "extended"
    PINKY_EXT_THRESHOLD = 150.0 + extra_pinky_margin

    state = FingerState(
        thumb=thumb_extended,
        index=idx_angle > EXT_THRESHOLD,
        middle=mid_angle > EXT_THRESHOLD,
        ring=ring_angle > EXT_THRESHOLD,
        pinky=pinky_angle > PINKY_EXT_THRESHOLD,
        angles={"index": idx_angle, "middle": mid_angle, "ring": ring_angle, "pinky": pinky_angle},
    )
    return state


# ---------------------------------------------------------------------------
# Pose definitions
# ---------------------------------------------------------------------------
# Each pose is a predicate over FingerState. Poses that depend on pinky state
# are flagged `uses_pinky=True` so the caller can apply the stricter hold
# threshold + extra angle margin from SETTINGS.

@dataclass
class PoseDef:
    name: str
    predicate: Callable[[FingerState], bool]
    uses_pinky: bool = False


DOMINANT_POSES = [
    PoseDef("fist", lambda f: not f.thumb and not f.index and not f.middle and not f.ring and not f.pinky),
    PoseDef("scroll_pose", lambda f: f.thumb and not f.index and not f.middle and not f.ring and not f.pinky),
    PoseDef("volume_pose", lambda f: not f.thumb and f.index and f.middle and f.ring and not f.pinky),
    PoseDef("cut_pose", lambda f: f.thumb and not f.index and not f.middle and f.pinky, uses_pinky=True),
    PoseDef("paste_pose", lambda f: f.thumb and f.index and not f.middle and not f.ring and f.pinky, uses_pinky=True),
    PoseDef("tabview_pose", lambda f: f.thumb and not f.index and not f.middle and not f.ring and not f.pinky),
]

NONDOMINANT_POSES = [
    PoseDef("ctrl", lambda f: not f.thumb and f.index and not f.middle and not f.ring and not f.pinky),
    PoseDef("shift", lambda f: not f.thumb and f.index and f.middle and not f.ring and not f.pinky),
    PoseDef("alt", lambda f: not f.thumb and f.index and f.middle and f.ring and not f.pinky),
    PoseDef("alt_shift", lambda f: f.thumb and f.index and f.middle and f.ring and f.pinky),
    PoseDef("ctrl_shift", lambda f: not f.thumb and not f.index and not f.middle and not f.ring and not f.pinky),
    PoseDef("ctrl_alt", lambda f: f.thumb and f.index and not f.middle and not f.ring and f.pinky, uses_pinky=True),
]


def classify_pose(state: FingerState, candidates: list) -> Optional[str]:
    """Return the name of the first matching pose, or None.
    Poses are mutually exclusive by construction (distinct finger patterns)."""
    for pose in candidates:
        if pose.predicate(state):
            return pose.name
    return None


# ---------------------------------------------------------------------------
# Hold-threshold + per-hand gesture state machine
# ---------------------------------------------------------------------------

@dataclass
class HoldTracker:
    """Debounces a stream of classified pose names into stable "active pose"
    events, requiring N consecutive identical frames (more for pinky poses)."""
    current_candidate: Optional[str] = None
    candidate_count: int = 0
    stable_pose: Optional[str] = None

    def update(self, pose_name: Optional[str], uses_pinky: bool) -> tuple[Optional[str], bool]:
        """Returns (stable_pose, just_changed)."""
        required = SETTINGS.pinky_gesture_hold_frames if uses_pinky else SETTINGS.gesture_hold_frames

        if pose_name == self.current_candidate:
            self.candidate_count += 1
        else:
            self.current_candidate = pose_name
            self.candidate_count = 1

        if self.candidate_count >= required and self.stable_pose != self.current_candidate:
            self.stable_pose = self.current_candidate
            return self.stable_pose, True
        return self.stable_pose, False


class ClickStateMachine:
    """Implements pinch -> click/drag/double-click disambiguation.

    States: idle -> pinching -> (released quickly -> pending_click ->
    [second pinch within window -> double_click] OR [window expires -> single_click])
    OR (pinch held past threshold -> dragging -> released -> drag_end)
    """

    def __init__(self):
        self.is_pinching = False
        self.pinch_start_t = 0.0
        self.dragging = False
        self.pending_click_t: Optional[float] = None  # time of a completed quick pinch, awaiting double-click window

    def update(self, pinched: bool, now: float) -> Optional[str]:
        """Call every frame with current pinch boolean. Returns an event
        string when something fires: 'click', 'double_click', 'drag_start',
        'drag_move', 'drag_end', or None."""
        event = None

        if pinched and not self.is_pinching:
            # pinch just started
            self.is_pinching = True
            self.pinch_start_t = now

        elif pinched and self.is_pinching:
            held_ms = (now - self.pinch_start_t) * 1000
            if held_ms >= SETTINGS.click_timing_window_ms and not self.dragging:
                self.dragging = True
                event = "drag_start"
            elif self.dragging:
                event = "drag_move"

        elif not pinched and self.is_pinching:
            # pinch released
            held_ms = (now - self.pinch_start_t) * 1000
            self.is_pinching = False
            if self.dragging:
                self.dragging = False
                event = "drag_end"
            else:
                # quick pinch-release
                if self.pending_click_t is not None and \
                        (now - self.pending_click_t) * 1000 <= SETTINGS.double_click_window_ms:
                    self.pending_click_t = None
                    event = "double_click"
                else:
                    self.pending_click_t = now
                    event = None  # decided on next update() call / flush()

        # Resolve a pending single click whose double-click window has expired.
        if self.pending_click_t is not None and event is None:
            if (now - self.pending_click_t) * 1000 > SETTINGS.double_click_window_ms:
                self.pending_click_t = None
                event = "click"

        return event


class MotionTracker:
    """Tracks frame-to-frame relative displacement of a reference point
    (palm/wrist) for motion-based gestures (scroll, volume), with EMA
    smoothing, plus single-fire flick detection (tab-view)."""

    def __init__(self):
        self.last_point: Optional[tuple] = None
        self.smoothed_dx = 0.0
        self.smoothed_dy = 0.0
        self.flick_cooldown_until = 0.0

    def update(self, point: tuple, now: float) -> tuple:
        """Returns (dx, dy, flick_fired: bool)."""
        if self.last_point is None:
            self.last_point = point
            return 0.0, 0.0, False

        dx = point[0] - self.last_point[0]
        dy = point[1] - self.last_point[1]
        self.last_point = point

        a = SETTINGS.motion_smoothing_alpha
        self.smoothed_dx = a * dx + (1 - a) * self.smoothed_dx
        self.smoothed_dy = a * dy + (1 - a) * self.smoothed_dy

        flick_fired = False
        # leftward flick: large negative dx in a single frame, exceeding threshold
        if now > self.flick_cooldown_until and dx < -SETTINGS.tab_flick_velocity_threshold:
            flick_fired = True
            self.flick_cooldown_until = now + 0.6  # debounce repeated firing

        return self.smoothed_dx, self.smoothed_dy, flick_fired

    def reset(self):
        self.last_point = None
        self.smoothed_dx = 0.0
        self.smoothed_dy = 0.0


@dataclass
class GestureEvent:
    kind: str  # see emitted kinds below
    payload: dict = field(default_factory=dict)


class GestureClassifier:
    """Top-level per-frame classifier. Call update(tracking_frame) every
    frame; consume the returned list of GestureEvents.

    Emitted event kinds:
      cursor_move {x, y}                 -- dominant hand open, continuous
      click {} / double_click {} / drag_start {} / drag_move {dx,dy} / drag_end {}
      scroll {dy}
      volume {dy}
      copy {} / cut {} / paste {}
      tabview {}
      modifier_changed {ctrl, shift, alt}
    """

    def __init__(self):
        self.dom_hold = HoldTracker()
        self.nondom_hold = HoldTracker()
        self.click_sm = ClickStateMachine()
        self.scroll_motion = MotionTracker()
        self.volume_motion = MotionTracker()
        self.tab_motion = MotionTracker()
        self.cursor_smoothed: Optional[tuple] = None

        # currently-held modifier state (non-dominant hand), always available
        self.modifiers = {"ctrl": False, "shift": False, "alt": False}

        # one-shot pose -> action firing guard (only fire copy/cut/paste once
        # per hold-in, not every frame while held)
        self._last_fired_dom_pose: Optional[str] = None

    def _dom_label(self) -> str:
        return SETTINGS.dominant_hand

    def _nondom_label(self) -> str:
        return "Left" if SETTINGS.dominant_hand == "Right" else "Right"

    def update(self, tframe) -> list[GestureEvent]:
        events: list[GestureEvent] = []
        now = tframe.timestamp

        dom_hand: Optional[HandSnapshot] = tframe.hands.get(self._dom_label())
        nondom_hand: Optional[HandSnapshot] = tframe.hands.get(self._nondom_label())

        # ---------------- Dominant hand ----------------
        if dom_hand is not None:
            lm = dom_hand.landmarks
            finger_state = compute_finger_state(lm, extra_pinky_margin=SETTINGS.pinky_extra_angle_margin_deg)
            pose_name = classify_pose(finger_state, DOMINANT_POSES)

            uses_pinky = pose_name in ("cut_pose", "paste_pose")
            stable_pose, just_changed = self.dom_hold.update(pose_name, uses_pinky)

            # Cursor movement: the dominant hand IS the cursor. It tracks
            # continuously whenever no other discrete gesture pose is
            # actively held (so e.g. scroll/volume/copy poses correctly
            # suppress cursor drift while you're doing them, but no specific
            # "open hand" shape is required otherwise).
            pinch_dist = _dist(lm[THUMB_TIP], lm[INDEX_TIP])
            pinched = pinch_dist < SETTINGS.pinch_distance_threshold

            if not pinched and stable_pose is None:
                raw_x, raw_y = lm[INDEX_MCP][0], lm[INDEX_MCP][1]  # palm-ish reference point
                if self.cursor_smoothed is None:
                    self.cursor_smoothed = (raw_x, raw_y)
                else:
                    a = SETTINGS.cursor_smoothing_alpha
                    self.cursor_smoothed = (
                        a * raw_x + (1 - a) * self.cursor_smoothed[0],
                        a * raw_y + (1 - a) * self.cursor_smoothed[1],
                    )
                events.append(GestureEvent("cursor_move", {"x": self.cursor_smoothed[0], "y": self.cursor_smoothed[1]}))

            # Click / drag / double-click state machine runs off raw pinch distance,
            # independent of the hold-debounced discrete poses above.
            click_event = self.click_sm.update(pinched, now)
            if click_event == "click":
                events.append(GestureEvent("click"))
            elif click_event == "double_click":
                events.append(GestureEvent("double_click"))
            elif click_event == "drag_start":
                events.append(GestureEvent("drag_start"))
            elif click_event == "drag_move":
                events.append(GestureEvent("drag_move", {"x": lm[INDEX_MCP][0], "y": lm[INDEX_MCP][1]}))
            elif click_event == "drag_end":
                events.append(GestureEvent("drag_end"))

            # Motion gestures: only active while their pose is stably held.
            ref_point = (lm[WRIST][0], lm[WRIST][1])

            if stable_pose == "scroll_pose":
                dx, dy, _ = self.scroll_motion.update(ref_point, now)
                if abs(dy) > 1e-4:
                    events.append(GestureEvent("scroll", {"dy": dy * SETTINGS.scroll_sensitivity}))
            else:
                self.scroll_motion.reset()

            if stable_pose == "volume_pose":
                dx, dy, _ = self.volume_motion.update(ref_point, now)
                if abs(dy) > 1e-4:
                    events.append(GestureEvent("volume", {"dy": dy * SETTINGS.volume_sensitivity}))
            else:
                self.volume_motion.reset()

            if stable_pose == "tabview_pose":
                dx, dy, flick = self.tab_motion.update(ref_point, now)
                if flick:
                    events.append(GestureEvent("tabview"))
            else:
                self.tab_motion.reset()

            # One-shot discrete actions: fire exactly once when pose newly
            # becomes stable (just_changed), not every frame it's held.
            if just_changed:
                if stable_pose == "fist":
                    events.append(GestureEvent("copy"))
                elif stable_pose == "cut_pose":
                    events.append(GestureEvent("cut"))
                elif stable_pose == "paste_pose":
                    events.append(GestureEvent("paste"))
        else:
            self.cursor_smoothed = None
            self.scroll_motion.reset()
            self.volume_motion.reset()
            self.tab_motion.reset()

        # ---------------- Non-dominant hand (modifiers, held state) ----------------
        new_mods = {"ctrl": False, "shift": False, "alt": False}
        if nondom_hand is not None:
            lm = nondom_hand.landmarks
            finger_state = compute_finger_state(lm, extra_pinky_margin=SETTINGS.pinky_extra_angle_margin_deg)
            pose_name = classify_pose(finger_state, NONDOMINANT_POSES)
            uses_pinky = pose_name == "ctrl_alt"
            stable_pose, _ = self.nondom_hold.update(pose_name, uses_pinky)

            if stable_pose == "ctrl":
                new_mods["ctrl"] = True
            elif stable_pose == "shift":
                new_mods["shift"] = True
            elif stable_pose == "alt":
                new_mods["alt"] = True
            elif stable_pose == "alt_shift":
                new_mods["alt"] = True
                new_mods["shift"] = True
            elif stable_pose == "ctrl_shift":
                new_mods["ctrl"] = True
                new_mods["shift"] = True
            elif stable_pose == "ctrl_alt":
                new_mods["ctrl"] = True
                new_mods["alt"] = True
        else:
            self.nondom_hold = HoldTracker()  # reset debounce when hand leaves frame

        if new_mods != self.modifiers:
            self.modifiers = new_mods
            events.append(GestureEvent("modifier_changed", dict(self.modifiers)))

        return events
