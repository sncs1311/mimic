"""
Translates GestureEvents into actual OS-level input via PyAutoGUI.

Everything in here is gated by SETTINGS.os_control_enabled (the safety
toggle). When disabled, this module still receives events (so the UI can
show "would have clicked here" debug info) but performs NO real input.

Modifier-aware: dominant-hand click/double-click/drag are combined with
whatever the non-dominant hand's modifier state currently is (e.g. ctrl
held + click = Ctrl+Click), via pyautogui keyDown/keyUp bracketing.
"""

from __future__ import annotations

import pyautogui

from .config import SETTINGS
from .gesture_classifier import GestureEvent

pyautogui.FAILSAFE = False  # we have our own safety toggle; corner-abort would be
                              # annoying given the cursor is constantly hand-driven
pyautogui.PAUSE = 0  # we manage our own timing; PyAutoGUI's default inter-call
                       # delay would add latency to every single action


SCREEN_W, SCREEN_H = pyautogui.size()


class CursorController:
    def __init__(self):
        self.modifiers = {"ctrl": False, "shift": False, "alt": False}
        self._held_mod_keys: set[str] = set()

    # ---- coordinate mapping ----
    def _map_to_screen(self, x: float, y: float) -> tuple[int, int]:
        """x,y are normalized [0,1] hand coords. Apply a gain multiplier
        around frame-center so small hand movements can cover the full
        screen, then map to pixel coords."""
        g = SETTINGS.cursor_sensitivity
        x = 0.5 + (x - 0.5) * g
        y = 0.5 + (y - 0.5) * g
        x = min(1.0, max(0.0, x))
        y = min(1.0, max(0.0, y))
        return int(x * SCREEN_W), int(y * SCREEN_H)

    # ---- modifier bracketing ----
    def _sync_modifier_keys(self):
        """Press/release physical modifier keys to match self.modifiers,
        so they're held for the duration of whatever dominant-hand action
        follows (e.g. ctrl+click)."""
        if not SETTINGS.os_control_enabled:
            return
        desired = {k for k, v in self.modifiers.items() if v}
        to_press = desired - self._held_mod_keys
        to_release = self._held_mod_keys - desired
        for k in to_press:
            pyautogui.keyDown(k)
        for k in to_release:
            pyautogui.keyUp(k)
        self._held_mod_keys = desired

    def release_all_modifiers(self):
        for k in list(self._held_mod_keys):
            if SETTINGS.os_control_enabled:
                pyautogui.keyUp(k)
        self._held_mod_keys = set()

    # ---- main entry point ----
    def handle_event(self, ev: GestureEvent):
        if ev.kind == "modifier_changed":
            self.modifiers = {"ctrl": ev.payload.get("ctrl", False),
                               "shift": ev.payload.get("shift", False),
                               "alt": ev.payload.get("alt", False)}
            self._sync_modifier_keys()
            return

        if not SETTINGS.os_control_enabled:
            return  # safety toggle off: no real OS input beyond this point

        if ev.kind == "cursor_move":
            x, y = self._map_to_screen(ev.payload["x"], ev.payload["y"])
            pyautogui.moveTo(x, y, _pause=False)

        elif ev.kind == "click":
            self._sync_modifier_keys()
            pyautogui.click()

        elif ev.kind == "double_click":
            self._sync_modifier_keys()
            pyautogui.doubleClick()

        elif ev.kind == "drag_start":
            self._sync_modifier_keys()
            pyautogui.mouseDown()

        elif ev.kind == "drag_move":
            x, y = self._map_to_screen(ev.payload["x"], ev.payload["y"])
            pyautogui.moveTo(x, y, _pause=False)

        elif ev.kind == "drag_end":
            pyautogui.mouseUp()

        elif ev.kind == "scroll":
            amount = int(-ev.payload["dy"] * 800)  # invert: hand-up should scroll up
            if amount != 0:
                pyautogui.scroll(amount)

        elif ev.kind == "volume":
            # Volume isn't a continuous axis in the OS; step media keys a
            # number of times proportional to swipe magnitude.
            steps = int(abs(ev.payload["dy"]) * 40)
            steps = max(1, min(steps, 6)) if abs(ev.payload["dy"]) > 0.002 else 0
            key = "volumedown" if ev.payload["dy"] > 0 else "volumeup"
            for _ in range(steps):
                pyautogui.press(key)

        elif ev.kind == "copy":
            pyautogui.hotkey("ctrl", "c")

        elif ev.kind == "cut":
            pyautogui.hotkey("ctrl", "x")

        elif ev.kind == "paste":
            pyautogui.hotkey("ctrl", "v")

        elif ev.kind == "tabview":
            pyautogui.hotkey("win", "tab")
