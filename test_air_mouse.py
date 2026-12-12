from types import SimpleNamespace
import unittest

from air_mouse import (
    AirMouse,
    AirMouseConfig,
    CursorSmoother,
    PinchDetector,
    map_landmark_to_screen,
    pinch_distance_ratios,
    select_hand,
)
from hand_tracking import HandObservation


class MockMouse:
    def __init__(self):
        self.events = []
        self.pressed = set()
        self._position = (0, 0)

    @property
    def position(self):
        return self._position

    @position.setter
    def position(self, value):
        self._position = value
        self.events.append(("move", value))

    def press(self, button):
        self.pressed.add(button)
        self.events.append(("press", button))

    def release(self, button):
        self.pressed.discard(button)
        self.events.append(("release", button))

    def close(self):
        self.events.append(("close",))


def make_hand(
    side="Right",
    gesture="Open Palm",
    x=0.25,
    y=0.5,
    index_pinch_distance=0.8,
    middle_pinch_distance=0.8,
):
    landmarks = [SimpleNamespace(x=0.1, y=0.1) for _ in range(21)]
    landmarks[0] = SimpleNamespace(x=0.0, y=0.0)
    thumb_x = x - index_pinch_distance
    landmarks[4] = SimpleNamespace(x=thumb_x, y=y)
    landmarks[8] = SimpleNamespace(x=x, y=y)
    landmarks[9] = SimpleNamespace(x=0.0, y=1.0)
    landmarks[12] = SimpleNamespace(
        x=thumb_x + middle_pinch_distance,
        y=y,
    )
    return HandObservation(
        side=side,
        handedness_confidence=0.99,
        landmarks=landmarks,
        gesture=gesture,
        gesture_confidence=0.9,
    )


class FailingPressMouse(MockMouse):
    def press(self, button):
        super().press(button)
        raise RuntimeError("mock press failure")


class AirMouseTests(unittest.TestCase):
    def setUp(self):
        self.mouse = MockMouse()
        self.air_mouse = AirMouse(
            1000,
            500,
            self.mouse,
            "left",
            "right",
            AirMouseConfig(smoothing=0.5, click_cooldown_seconds=0.8),
        )

    def test_coordinate_mapping_clamps_and_accounts_for_mirrored_preview(self):
        self.assertEqual(
            map_landmark_to_screen(0.25, 0.5, 1000, 500, mirrored_input=True),
            (250, 250),
        )
        self.assertEqual(
            map_landmark_to_screen(0.25, 0.5, 1000, 500, mirrored_input=False),
            (749, 250),
        )
        self.assertEqual(map_landmark_to_screen(-1, 2, 1000, 500), (0, 499))

    def test_cursor_smoothing_reduces_single_frame_jump(self):
        smoother = CursorSmoother(0.5)
        self.assertEqual(smoother.update((0, 0)), (0, 0))
        self.assertEqual(smoother.update((100, 100)), (50, 50))

    def test_pinch_hysteresis_and_consecutive_frame_confirmation(self):
        detector = PinchDetector(0.3, 0.5, confirm_frames=2)
        self.assertFalse(detector.update(0.29))
        self.assertTrue(detector.update(0.25))
        self.assertTrue(detector.active)
        self.assertFalse(detector.update(0.4))
        self.assertTrue(detector.active)
        self.assertFalse(detector.update(0.51))
        self.assertFalse(detector.update(0.51))
        self.assertFalse(detector.active)

    def test_pinch_distances_are_normalized_by_palm_size(self):
        landmarks = [SimpleNamespace(x=0.0, y=0.0) for _ in range(21)]
        landmarks[9] = SimpleNamespace(x=0.0, y=2.0)
        landmarks[4] = SimpleNamespace(x=0.5, y=0.5)
        landmarks[8] = SimpleNamespace(x=0.7, y=0.5)
        landmarks[12] = SimpleNamespace(x=0.9, y=0.5)

        ratios = pinch_distance_ratios(landmarks)

        self.assertIsNotNone(ratios)
        assert ratios is not None
        self.assertAlmostEqual(ratios[0], 0.1)
        self.assertAlmostEqual(ratios[1], 0.2)

    def test_mouse_is_disabled_by_default(self):
        status = self.air_mouse.update([make_hand()])

        self.assertFalse(status.enabled)
        self.assertEqual(self.mouse.events, [])

    def test_right_hand_is_preferred_and_left_hand_is_configurable(self):
        hands = [make_hand("Left"), make_hand("Right")]
        self.assertEqual(select_hand(hands, "Right").side, "Right")
        self.assertEqual(select_hand(hands, "Left").side, "Left")

    def test_click_requires_debounce_and_cannot_repeat_while_held_or_during_cooldown(self):
        self.air_mouse.set_enabled(True)
        pinched = make_hand(index_pinch_distance=0.2)
        self.air_mouse.update([pinched], now=1.0)
        self.air_mouse.update([pinched], now=1.1)
        for timestamp in (1.2, 1.3, 1.4):
            self.air_mouse.update([pinched], now=timestamp)

        self.assertEqual(
            [event for event in self.mouse.events if event == ("press", "left")],
            [("press", "left")],
        )

        released = make_hand(index_pinch_distance=0.8)
        self.air_mouse.update([released], now=1.5)
        self.air_mouse.update([released], now=1.6)
        self.air_mouse.update([pinched], now=1.7)
        self.air_mouse.update([pinched], now=1.8)
        self.assertEqual(
            [event for event in self.mouse.events if event == ("press", "left")],
            [("press", "left")],
        )

        self.air_mouse.update([released], now=1.9)
        self.air_mouse.update([released], now=2.0)
        self.air_mouse.update([pinched], now=2.1)
        self.air_mouse.update([pinched], now=2.2)
        self.assertEqual(
            [event for event in self.mouse.events if event == ("press", "left")],
            [("press", "left"), ("press", "left")],
        )

    def test_thumb_middle_pinch_triggers_right_click(self):
        self.air_mouse.set_enabled(True)
        hand = make_hand(index_pinch_distance=0.8, middle_pinch_distance=0.2)
        self.air_mouse.update([hand], now=1.0)
        self.air_mouse.update([hand], now=1.1)

        self.assertIn(("press", "right"), self.mouse.events)
        self.assertIn(("release", "right"), self.mouse.events)

    def test_no_hand_pauses_and_releases_a_held_button(self):
        self.air_mouse.set_enabled(True)
        self.mouse.press("left")
        self.air_mouse._held_buttons.add("left")
        moves_before = [event for event in self.mouse.events if event[0] == "move"]

        status = self.air_mouse.update([], now=1.0)

        self.assertEqual(status.gesture, "No hand")
        self.assertEqual(
            [event for event in self.mouse.events if event[0] == "move"],
            moves_before,
        )
        self.assertNotIn("left", self.mouse.pressed)
        self.assertEqual(self.air_mouse._held_buttons, set())

    def test_closed_fist_pauses_cursor_movement(self):
        self.air_mouse.set_enabled(True)
        self.air_mouse.update([make_hand()], now=1.0)
        moves_before = [event for event in self.mouse.events if event[0] == "move"]

        status = self.air_mouse.update([make_hand(gesture="Closed Fist")], now=1.1)

        self.assertEqual(status.gesture, "Closed Fist (paused)")
        self.assertEqual(
            [event for event in self.mouse.events if event[0] == "move"],
            moves_before,
        )

    def test_close_releases_any_held_button(self):
        self.air_mouse.set_enabled(True)
        self.mouse.press("right")
        self.air_mouse._held_buttons.add("right")

        self.air_mouse.close()

        self.assertFalse(self.air_mouse.enabled)
        self.assertNotIn("right", self.mouse.pressed)
        self.assertEqual(self.air_mouse._held_buttons, set())

    def test_disabling_releases_any_held_button(self):
        self.air_mouse.set_enabled(True)
        self.mouse.press("left")
        self.air_mouse._held_buttons.add("left")

        self.air_mouse.set_enabled(False)

        self.assertFalse(self.air_mouse.enabled)
        self.assertNotIn("left", self.mouse.pressed)

    def test_mouse_exception_releases_button_and_disables_control(self):
        mouse = FailingPressMouse()
        air_mouse = AirMouse(1000, 500, mouse, "left", "right")
        air_mouse.set_enabled(True)
        hand = make_hand(index_pinch_distance=0.2)
        air_mouse.update([hand], now=1.0)

        with self.assertRaisesRegex(RuntimeError, "mock press failure"):
            air_mouse.update([hand], now=1.1)

        self.assertFalse(air_mouse.enabled)
        self.assertNotIn("left", mouse.pressed)


if __name__ == "__main__":
    unittest.main()
