from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

import index
from hand_tracking import HandTrackingFrame
from virtual_objects import Scene


class MockCapture:
    def __init__(self, _camera_index):
        self.frames = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(8)]
        self.released = False

    def isOpened(self):
        return True

    def set(self, *_args):
        return True

    def read(self):
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def release(self):
        self.released = True


class ExperimentIntegrationTests(unittest.TestCase):
    def test_creative_studio_uses_shared_capture_and_recognizer(self):
        capture = MockCapture(0)
        recognizer = MagicMock()
        recognizer.detect.return_value = HandTrackingFrame(
            np.zeros((480, 640, 3), dtype=np.uint8),
            [],
        )
        yolo_result = MagicMock()
        yolo_result.plot.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
        yolo_model = MagicMock()
        yolo_model.track.return_value = [yolo_result]
        studio = MagicMock()
        studio.active = "selection"
        studio.exit_requested = False
        keys = iter((ord("6"), ord("q")))

        with (
            patch.object(index, "YOLO", return_value=yolo_model),
            patch.object(index.cv2, "VideoCapture", return_value=capture) as capture_factory,
            patch.object(index, "HandGestureRecognizer", return_value=recognizer),
            patch.object(index, "CreativeStudio", return_value=studio),
            patch.object(index.cv2, "imshow"),
            patch.object(index.cv2, "setMouseCallback"),
            patch.object(index.cv2, "waitKeyEx", side_effect=lambda _delay: next(keys)),
            patch.object(index.cv2, "destroyAllWindows"),
        ):
            self.assertEqual(index.main(), 0)

        self.assertEqual(capture_factory.call_count, 1)
        studio.update.assert_called()
        studio.close.assert_called_once()
        recognizer.detect.assert_called()
        self.assertTrue(capture.released)

    def test_all_modes_share_one_capture_and_one_hand_inference_per_frame(self):
        capture = MockCapture(0)
        tracking_frame = HandTrackingFrame(
            np.zeros((480, 640, 3), dtype=np.uint8),
            [],
        )
        recognizer = MagicMock()
        recognizer.detect.return_value = tracking_frame
        recognizer.render.side_effect = lambda frame, _fps, _lines=(): frame.image
        yolo_result = MagicMock()
        yolo_result.plot.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
        yolo_model = MagicMock()
        yolo_model.track.return_value = [yolo_result]
        air_mouse = MagicMock()
        air_mouse.enabled = False
        air_mouse.config.preferred_hand = "Right"
        air_mouse.update.return_value = SimpleNamespace(
            cursor_position=None,
            selected_hand=None,
            gesture="No hand",
            feedback="",
            enabled=False,
        )
        scene = Scene()
        keys = iter(
            (
                ord("2"),
                ord("3"),
                ord("4"),
                ord("1"),
                ord("q"),
            )
        )

        with (
            patch.object(index, "YOLO", return_value=yolo_model),
            patch.object(index.cv2, "VideoCapture", return_value=capture) as capture_factory,
            patch.object(index, "HandGestureRecognizer", return_value=recognizer),
            patch.object(index, "AirMouse") as air_mouse_factory,
            patch.object(index, "Scene", return_value=scene) as scene_factory,
            patch.object(index.cv2, "imshow"),
            patch.object(index.cv2, "waitKeyEx", side_effect=lambda _delay: next(keys)),
            patch.object(index.cv2, "destroyAllWindows"),
        ):
            air_mouse_factory.create_for_x11.return_value = air_mouse
            self.assertEqual(index.main(), 0)

        self.assertEqual(capture_factory.call_count, 1)
        self.assertEqual(recognizer.detect.call_count, 3)
        self.assertEqual(yolo_model.track.call_count, 2)
        self.assertEqual(scene_factory.call_count, 1)
        self.assertTrue(capture.released)
        air_mouse.close.assert_called_once()
        recognizer.close.assert_called_once()

    def test_virtual_object_keyboard_controls_work_without_a_webcam(self):
        capture = MockCapture(0)
        tracking_frame = HandTrackingFrame(
            np.zeros((480, 640, 3), dtype=np.uint8),
            [],
        )
        recognizer = MagicMock()
        recognizer.detect.return_value = tracking_frame
        recognizer.render.side_effect = lambda frame, _fps, _lines=(): frame.image
        yolo_result = MagicMock()
        yolo_result.plot.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
        yolo_model = MagicMock()
        yolo_model.track.return_value = [yolo_result]
        scene = Scene()
        keys = iter(
            (
                ord("4"),
                ord("n"),
                9,
                ord("r"),
                ord("c"),
                65535,
                ord("h"),
                ord(" "),
                ord(" "),
                ord("q"),
            )
        )

        with (
            patch.object(index, "YOLO", return_value=yolo_model),
            patch.object(index.cv2, "VideoCapture", return_value=capture),
            patch.object(index, "HandGestureRecognizer", return_value=recognizer),
            patch.object(index, "Scene", return_value=scene),
            patch.object(index.cv2, "imshow"),
            patch.object(index.cv2, "waitKeyEx", side_effect=lambda _delay: next(keys)),
            patch.object(index.cv2, "destroyAllWindows"),
        ):
            self.assertEqual(index.main(), 0)

        self.assertEqual(len(scene.objects), 3)
        self.assertEqual(recognizer.detect.call_count, 7)

    def test_virtual_house_uses_shared_camera_and_returns_on_escape(self):
        capture = MockCapture(0)
        recognizer = MagicMock()
        recognizer.detect.return_value = HandTrackingFrame(
            np.zeros((480, 640, 3), dtype=np.uint8),
            [],
        )
        yolo_result = MagicMock()
        yolo_result.plot.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
        yolo_model = MagicMock()
        yolo_model.track.return_value = [yolo_result]
        house = MagicMock()
        house.exit_requested = False
        tracker = MagicMock()
        tracker.hands = []
        keys = iter((ord("5"), 27, ord("q")))

        with (
            patch.object(index, "YOLO", return_value=yolo_model),
            patch.object(index.cv2, "VideoCapture", return_value=capture) as capture_factory,
            patch.object(index, "HandGestureRecognizer", return_value=recognizer),
            patch.object(index, "create_virtual_house", return_value=house),
            patch.object(index, "AsyncHandTracker", return_value=tracker),
            patch.object(index.cv2, "imshow"),
            patch.object(index.cv2, "waitKeyEx", side_effect=lambda _delay: next(keys)),
            patch.object(index.cv2, "destroyAllWindows"),
        ):
            self.assertEqual(index.main(), 0)

        self.assertEqual(capture_factory.call_count, 1)
        self.assertEqual(recognizer.detect.call_count, 0)
        tracker.submit.assert_called_once()
        tracker.close.assert_called_once()
        house.update.assert_called_once()
        house.step.assert_called_once()
        house.close.assert_called_once()
        self.assertTrue(capture.released)


if __name__ == "__main__":
    unittest.main()
