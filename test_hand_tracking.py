from pathlib import Path
import unittest

from hand_tracking import HandGestureRecognizer


class HandGestureSmoothingTests(unittest.TestCase):
    def setUp(self):
        self.recognizer = HandGestureRecognizer.__new__(HandGestureRecognizer)
        self.recognizer._gesture_history = {}

    def test_waits_for_three_matching_frames_and_averages_confidence(self):
        first = self.recognizer._smooth_gesture("Left", "Open Palm", 0.6)
        second = self.recognizer._smooth_gesture("Left", "Open Palm", 0.9)
        stable = self.recognizer._smooth_gesture("Left", "Open Palm", 0.9)

        self.assertEqual(first, ("Stabilizing...", 0.0))
        self.assertEqual(second, ("Stabilizing...", 0.0))
        self.assertEqual(stable[0], "Open Palm")
        self.assertAlmostEqual(stable[1], 0.8)

    def test_missing_model_asset_has_explicit_error(self):
        missing_asset = Path(__file__).parent / "missing-gesture-model.task"

        with self.assertRaisesRegex(FileNotFoundError, "Gesture model asset not found"):
            HandGestureRecognizer(missing_asset)


if __name__ == "__main__":
    unittest.main()
