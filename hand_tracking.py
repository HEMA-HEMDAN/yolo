from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Sequence

import cv2


@dataclass(slots=True)
class HandObservation:
    side: str
    handedness_confidence: float
    landmarks: Sequence[Any]
    gesture: str
    gesture_confidence: float
    world_landmarks: Sequence[Any] | None = None


@dataclass(slots=True)
class HandTrackingFrame:
    image: Any
    hands: list[HandObservation]


class HandGestureRecognizer:
    _GESTURE_NAMES = {
        "Open_Palm": "Open Palm",
        "Closed_Fist": "Closed Fist",
        "Thumb_Up": "Thumb Up",
        "Thumb_Down": "Thumb Down",
        "Victory": "Victory / Peace",
        "Pointing_Up": "Pointing Up",
        "ILoveYou": "I Love You",
    }

    def __init__(self, model_path: Path):
        if not model_path.is_file():
            raise FileNotFoundError(f"Gesture model asset not found: {model_path}")

        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import (
                GestureRecognizer,
                GestureRecognizerOptions,
                HandLandmarksConnections,
            )
            from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
                VisionTaskRunningMode,
            )
        except ImportError as error:
            raise ImportError(
                "MediaPipe is required for hand tracking. Install it in the project "
                "virtual environment with: pip install mediapipe"
            ) from error

        options = GestureRecognizerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=VisionTaskRunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._mp = mp
        self._connections = HandLandmarksConnections.HAND_CONNECTIONS
        self._recognizer = GestureRecognizer.create_from_options(options)
        self._last_timestamp_ms = 0
        self._gesture_history: dict[str, deque[tuple[str | None, float]]] = {}

    def detect(self, frame) -> HandTrackingFrame:
        # MediaPipe handedness assumes a mirrored selfie-camera input.
        image_bgr = cv2.flip(frame, 1)
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=image_rgb,
        )

        timestamp_ms = max(time.monotonic_ns() // 1_000_000, self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        result = self._recognizer.recognize_for_video(image, timestamp_ms)

        visible_hands: set[str] = set()
        hands = []
        for index, landmarks in enumerate(result.hand_landmarks):
            if index < len(result.handedness) and result.handedness[index]:
                handedness = result.handedness[index][0]
                side = handedness.category_name
                handedness_score = handedness.score
            else:
                side = "Unknown"
                handedness_score = 0.0
            visible_hands.add(side)

            gesture_name, gesture_score = self._top_gesture(result, index)
            stable_gesture, stable_score = self._smooth_gesture(
                side,
                gesture_name,
                gesture_score,
            )
            hands.append(
                HandObservation(
                    side=side,
                    handedness_confidence=handedness_score,
                    landmarks=landmarks,
                    gesture=stable_gesture,
                    gesture_confidence=stable_score,
                    world_landmarks=None,
                )
            )

        self._gesture_history = {
            side: history
            for side, history in self._gesture_history.items()
            if side in visible_hands
        }
        return HandTrackingFrame(image=image_bgr, hands=hands)

    def render(
        self,
        tracking_frame: HandTrackingFrame,
        fps: float,
        status_lines: Sequence[str] = (),
    ):
        image_bgr = tracking_frame.image
        height, width = image_bgr.shape[:2]
        for hand in tracking_frame.hands:
            points = [
                (
                    min(width - 1, max(0, int(point.x * width))),
                    min(height - 1, max(0, int(point.y * height))),
                )
                for point in hand.landmarks
            ]
            for connection in self._connections:
                cv2.line(
                    image_bgr,
                    points[connection.start],
                    points[connection.end],
                    (255, 170, 55),
                    2,
                    cv2.LINE_AA,
                )
            for point in points:
                cv2.circle(image_bgr, point, 4, (40, 245, 255), -1, cv2.LINE_AA)

            label_x = min(point[0] for point in points)
            label_y = max(
                95 + 23 * len(status_lines),
                min(point[1] for point in points) - 42,
            )
            gesture_text = (
                f"{hand.gesture} ({hand.gesture_confidence:.2f})"
                if hand.gesture_confidence
                else hand.gesture
            )
            lines = [
                f"{hand.side} (ID {hand.handedness_confidence:.2f})",
                gesture_text,
            ]
            text_width = max(
                cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)[0][0]
                for line in lines
            )
            label_x = min(label_x, max(0, width - text_width - 12))
            cv2.rectangle(
                image_bgr,
                (label_x, label_y - 33),
                (label_x + text_width + 10, label_y + 4),
                (25, 25, 25),
                cv2.FILLED,
            )
            cv2.putText(
                image_bgr,
                lines[0],
                (label_x + 5, label_y - 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                image_bgr,
                lines[1],
                (label_x + 5, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (120, 255, 120),
                2,
                cv2.LINE_AA,
            )

        cv2.putText(
            image_bgr,
            f"HANDS {len(tracking_frame.hands)}  |  FPS {fps:.1f}",
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        for index, line in enumerate(status_lines):
            if line.startswith("AIR MOUSE: ACTIVE"):
                color = (90, 255, 120)
            elif line.startswith("AIR MOUSE: INACTIVE"):
                color = (0, 210, 255)
            else:
                color = (255, 255, 255)
            cv2.putText(
                image_bgr,
                line,
                (12, 55 + 23 * index),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )
        cv2.putText(
            image_bgr,
            "1: YOLO  2: Hands  3: Air Mouse  4: Sandbox  5: House  6: Studio  Q / Esc: Exit",
            (12, height - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return image_bgr

    def process(self, frame, fps: float):
        return self.render(self.detect(frame), fps)

    def _top_gesture(self, result, index: int) -> tuple[str | None, float]:
        if index >= len(result.gestures) or not result.gestures[index]:
            return None, 0.0
        category = max(result.gestures[index], key=lambda item: item.score)
        name = self._GESTURE_NAMES.get(category.category_name)
        return name, category.score if name else 0.0

    def _smooth_gesture(
        self,
        side: str,
        gesture_name: str | None,
        confidence: float,
    ) -> tuple[str, float]:
        history = self._gesture_history.setdefault(side, deque(maxlen=5))
        history.append((gesture_name, confidence))
        counts = Counter(name for name, _ in history if name is not None)
        if not counts:
            return "No gesture", 0.0

        stable_name, count = counts.most_common(1)[0]
        if count < 3:
            return "Stabilizing...", 0.0

        stable_confidence = sum(
            score for name, score in history if name == stable_name
        ) / count
        return stable_name, stable_confidence

    def close(self) -> None:
        self._recognizer.close()
