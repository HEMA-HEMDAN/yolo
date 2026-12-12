from dataclasses import dataclass
import math
import os
import time
from typing import Any, Protocol, Sequence


class MouseController(Protocol):
    position: tuple[int, int]

    def press(self, button: Any) -> None: ...

    def release(self, button: Any) -> None: ...

    def close(self) -> None: ...


class X11MouseController:
    def __init__(self, display: Any, x_module: Any, xtest_module: Any):
        self._display = display
        self._x = x_module
        self._xtest = xtest_module
        self._closed = False

    @property
    def position(self) -> tuple[int, int]:
        pointer = self._display.screen().root.query_pointer()
        return pointer.root_x, pointer.root_y

    @position.setter
    def position(self, value: tuple[int, int]) -> None:
        self._xtest.fake_input(
            self._display,
            self._x.MotionNotify,
            x=value[0],
            y=value[1],
        )
        self._display.sync()

    def press(self, button: int) -> None:
        self._xtest.fake_input(self._display, self._x.ButtonPress, detail=button)
        self._display.sync()

    def release(self, button: int) -> None:
        self._xtest.fake_input(self._display, self._x.ButtonRelease, detail=button)
        self._display.sync()

    def close(self) -> None:
        if not self._closed:
            self._display.close()
            self._closed = True


@dataclass(frozen=True, slots=True)
class AirMouseConfig:
    preferred_hand: str = "Right"
    smoothing: float = 0.4
    pinch_activate: float = 0.3
    pinch_release: float = 0.46
    pinch_confirm_frames: int = 2
    click_cooldown_seconds: float = 0.45


@dataclass(frozen=True, slots=True)
class AirMouseStatus:
    enabled: bool
    selected_hand: str | None
    cursor_position: tuple[int, int] | None
    gesture: str
    feedback: str


def map_landmark_to_screen(
    x: float,
    y: float,
    screen_width: int,
    screen_height: int,
    *,
    mirrored_input: bool = True,
) -> tuple[int, int]:
    if screen_width < 1 or screen_height < 1:
        raise ValueError("Screen dimensions must be positive.")

    normalized_x = min(1.0, max(0.0, x))
    normalized_y = min(1.0, max(0.0, y))
    if not mirrored_input:
        normalized_x = 1.0 - normalized_x

    return (
        round(normalized_x * (screen_width - 1)),
        round(normalized_y * (screen_height - 1)),
    )


def pinch_distance_ratios(landmarks: Sequence[Any]) -> tuple[float, float] | None:
    if len(landmarks) <= 12:
        return None

    wrist = landmarks[0]
    middle_mcp = landmarks[9]
    palm_size = math.hypot(middle_mcp.x - wrist.x, middle_mcp.y - wrist.y)
    if palm_size < 1e-6:
        return None

    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    middle_tip = landmarks[12]
    return (
        math.hypot(thumb_tip.x - index_tip.x, thumb_tip.y - index_tip.y)
        / palm_size,
        math.hypot(thumb_tip.x - middle_tip.x, thumb_tip.y - middle_tip.y)
        / palm_size,
    )


def select_hand(hands: Sequence[Any], preferred_hand: str = "Right") -> Any | None:
    if not hands:
        return None
    for hand in hands:
        if hand.side == preferred_hand:
            return hand
    return hands[0]


class CursorSmoother:
    def __init__(self, smoothing: float = 0.4):
        if not 0.0 < smoothing <= 1.0:
            raise ValueError("Smoothing must be greater than 0 and at most 1.")
        self.smoothing = smoothing
        self._position: tuple[float, float] | None = None

    def update(self, target: tuple[int, int]) -> tuple[int, int]:
        if self._position is None:
            self._position = (float(target[0]), float(target[1]))
        else:
            self._position = (
                self._position[0]
                + self.smoothing * (target[0] - self._position[0]),
                self._position[1]
                + self.smoothing * (target[1] - self._position[1]),
            )
        return round(self._position[0]), round(self._position[1])

    def reset(self) -> None:
        self._position = None


class PinchDetector:
    def __init__(
        self,
        activate_threshold: float = 0.3,
        release_threshold: float = 0.46,
        confirm_frames: int = 2,
    ):
        if activate_threshold >= release_threshold:
            raise ValueError("Pinch activation threshold must be below release threshold.")
        if confirm_frames < 1:
            raise ValueError("Pinch confirmation must require at least one frame.")
        self.activate_threshold = activate_threshold
        self.release_threshold = release_threshold
        self.confirm_frames = confirm_frames
        self.active = False
        self._activation_count = 0
        self._release_count = 0

    def update(self, distance_ratio: float | None) -> bool:
        if distance_ratio is None or not math.isfinite(distance_ratio):
            self.reset()
            return False

        if self.active:
            if distance_ratio >= self.release_threshold:
                self._release_count += 1
                if self._release_count >= self.confirm_frames:
                    self.reset()
            else:
                self._release_count = 0
            return False

        if distance_ratio <= self.activate_threshold:
            self._activation_count += 1
            if self._activation_count >= self.confirm_frames:
                self.active = True
                self._activation_count = 0
                return True
        else:
            self._activation_count = 0
        return False

    def reset(self) -> None:
        self.active = False
        self._activation_count = 0
        self._release_count = 0


class AirMouse:
    def __init__(
        self,
        screen_width: int,
        screen_height: int,
        mouse: MouseController,
        left_button: Any,
        right_button: Any,
        config: AirMouseConfig | None = None,
    ):
        if screen_width < 1 or screen_height < 1:
            raise ValueError("Screen dimensions must be positive.")

        self.screen_width = screen_width
        self.screen_height = screen_height
        self._mouse = mouse
        self._left_button = left_button
        self._right_button = right_button
        self.config = config or AirMouseConfig()
        self.enabled = False
        self.cursor_position: tuple[int, int] | None = None
        self.selected_hand: str | None = None
        self._previous_hand: str | None = None
        self._smoother = CursorSmoother(self.config.smoothing)
        self._left_pinch = self._new_pinch_detector()
        self._right_pinch = self._new_pinch_detector()
        self._last_click_at: float | None = None
        self._feedback = ""
        self._feedback_until = 0.0
        self._held_buttons: set[Any] = set()

    @classmethod
    def create_for_x11(
        cls,
        config: AirMouseConfig | None = None,
    ) -> "AirMouse":
        session_type = os.environ.get("XDG_SESSION_TYPE", "").lower()
        if session_type != "x11":
            raise RuntimeError(
                "Air Mouse requires an X11 desktop session; the current session is "
                f"{session_type or 'unknown'}."
            )
        if not os.environ.get("DISPLAY"):
            raise RuntimeError("X11 cursor control is unavailable because DISPLAY is unset.")

        try:
            from Xlib import X
            from Xlib.display import Display
            from Xlib.ext import xtest

            display = Display()
            try:
                if not display.has_extension("XTEST"):
                    raise RuntimeError("The X11 server does not provide the XTEST extension.")
                screen = display.screen()
                screen_width = screen.width_in_pixels
                screen_height = screen.height_in_pixels
                mouse = X11MouseController(display, X, xtest)
            except BaseException:
                try:
                    display.close()
                finally:
                    raise
        except Exception as error:
            raise RuntimeError(f"Could not initialize X11 mouse control: {error}") from error

        return cls(
            screen_width,
            screen_height,
            mouse,
            1,
            3,
            config,
        )

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        self._reset_tracking_state()
        if not enabled:
            self._release_all_buttons()

    def update(self, hands: Sequence[Any], now: float | None = None) -> AirMouseStatus:
        timestamp = time.monotonic() if now is None else now
        hand = select_hand(hands, self.config.preferred_hand)
        self.selected_hand = hand.side if hand is not None else None
        gesture = hand.gesture if hand is not None else "No hand"

        target = self._target_position(hand) if hand is not None else None
        if not self.enabled:
            self._reset_tracking_state()
            self._release_all_buttons()
            return self._status(
                gesture,
                target if target is not None else self.cursor_position,
                timestamp,
            )

        if hand is None:
            self._previous_hand = None
            self._reset_motion_and_pinches()
            self._release_all_buttons()
            return self._status("No hand", self.cursor_position, timestamp)

        if self._previous_hand != hand.side:
            self._reset_motion_and_pinches()
            self._previous_hand = hand.side

        if hand.gesture == "Closed Fist":
            self._reset_motion_and_pinches()
            self._release_all_buttons()
            return self._status("Closed Fist (paused)", self.cursor_position, timestamp)

        if target is None:
            self._reset_motion_and_pinches()
            self._release_all_buttons()
            return self._status("Hand landmarks unavailable", self.cursor_position, timestamp)

        cursor_position = self._smoother.update(target)
        try:
            self._mouse.position = cursor_position
            self.cursor_position = cursor_position
            ratios = pinch_distance_ratios(hand.landmarks)
            left_ratio, right_ratio = ratios if ratios is not None else (None, None)
            left_transition = self._left_pinch.update(left_ratio)
            right_transition = self._right_pinch.update(right_ratio)
            if left_transition != right_transition:
                button = self._left_button if left_transition else self._right_button
                action = "Left click" if left_transition else "Right click"
                if (
                    self._last_click_at is None
                    or timestamp - self._last_click_at >= self.config.click_cooldown_seconds
                ):
                    self._click(button)
                    self._last_click_at = timestamp
                    self._feedback = action
                    self._feedback_until = timestamp + 0.7
        except BaseException:
            self.enabled = False
            self._reset_tracking_state()
            self._release_all_buttons()
            raise

        return self._status(gesture, cursor_position, timestamp)

    def close(self) -> None:
        self.enabled = False
        self._reset_tracking_state()
        try:
            self._release_all_buttons()
        finally:
            self._mouse.close()

    def _new_pinch_detector(self) -> PinchDetector:
        return PinchDetector(
            self.config.pinch_activate,
            self.config.pinch_release,
            self.config.pinch_confirm_frames,
        )

    def _target_position(self, hand: Any) -> tuple[int, int] | None:
        if len(hand.landmarks) <= 8:
            return None
        fingertip = hand.landmarks[8]
        return map_landmark_to_screen(
            fingertip.x,
            fingertip.y,
            self.screen_width,
            self.screen_height,
            mirrored_input=True,
        )

    def _status(
        self,
        gesture: str,
        cursor_position: tuple[int, int] | None,
        now: float,
    ) -> AirMouseStatus:
        feedback = self._feedback if now < self._feedback_until else ""
        return AirMouseStatus(
            enabled=self.enabled,
            selected_hand=self.selected_hand,
            cursor_position=cursor_position,
            gesture=gesture,
            feedback=feedback,
        )

    def _reset_motion_and_pinches(self) -> None:
        self._smoother.reset()
        self._left_pinch.reset()
        self._right_pinch.reset()

    def _reset_tracking_state(self) -> None:
        self._reset_motion_and_pinches()
        self._previous_hand = None

    def _click(self, button: Any) -> None:
        self._held_buttons.add(button)
        try:
            self._mouse.press(button)
            self._mouse.release(button)
        except BaseException:
            self._release_all_buttons()
            raise
        else:
            self._held_buttons.discard(button)

    def _release_all_buttons(self) -> None:
        errors = []
        for button in tuple(self._held_buttons):
            try:
                self._mouse.release(button)
            except Exception as error:
                errors.append(error)
            else:
                self._held_buttons.discard(button)
        if errors:
            raise RuntimeError("Could not release all Air Mouse buttons.") from errors[0]
