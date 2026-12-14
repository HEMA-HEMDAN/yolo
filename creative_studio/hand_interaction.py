from dataclasses import dataclass
from typing import Any, Iterable, Sequence
import math


@dataclass(frozen=True, slots=True)
class HandEvent:
    name: str
    side: str
    position: tuple[float, float]
    landmarks: tuple[tuple[float, float, float], ...]
    confidence: float = 0.0
    timestamp: float = 0.0


@dataclass(frozen=True, slots=True)
class HandState:
    side: str
    position: tuple[float, float]
    fingertip_positions: tuple[tuple[float, float], ...]
    gesture: str
    confidence: float
    pinch_active: bool
    pinch_started: bool
    pinch_released: bool
    velocity: tuple[float, float]
    visible: bool = True


class SharedHandInteraction:
    """Stable, smoothed hand state independent of canvas and piano rendering."""

    def __init__(
        self,
        smoothing: float = 0.55,
        pinch_threshold: float = 0.34,
        pinch_release_threshold: float = 0.52,
        confidence_threshold: float = 0.62,
        preferred_hand: str = "Right",
    ):
        self.smoothing = min(0.95, max(0.05, smoothing))
        self.pinch_threshold = pinch_threshold
        self.pinch_release_threshold = pinch_release_threshold
        self.confidence_threshold = confidence_threshold
        self.preferred_hand = preferred_hand
        self._smoothed: dict[str, tuple[float, float]] = {}
        self._old_tip: dict[str, tuple[float, float]] = {}
        self._pinch_active: dict[str, bool] = {}
        self._pinch_candidate: dict[str, int] = {}
        self._release_candidate: dict[str, int] = {}
        self._gesture: dict[str, str] = {}

    @staticmethod
    def _distance(
        first: tuple[float, float],
        second: tuple[float, float],
    ) -> float:
        return math.hypot(first[0] - second[0], first[1] - second[1])

    def update(
        self,
        hands: Sequence[Any],
        width: int,
        height: int,
        delta_time: float,
        timestamp: float,
    ) -> tuple[list[HandState], tuple[HandEvent, ...]]:
        states: list[HandState] = []
        events: list[HandEvent] = []
        seen: set[str] = set()
        for hand in hands:
            side = getattr(hand, "side", "Unknown")
            landmarks = getattr(hand, "landmarks", ())
            if side not in ("Left", "Right") or len(landmarks) < 21:
                continue
            seen.add(side)
            confidence = float(
                getattr(hand, "handedness_confidence", 1.0)
            )
            points = tuple(
                (
                    float(getattr(point, "x", 0.5)) * width,
                    float(getattr(point, "y", 0.5)) * height,
                    float(getattr(point, "z", 0.0)),
                )
                for point in landmarks[:21]
            )
            raw_tip = (points[8][0], points[8][1])
            old = self._smoothed.get(side)
            if old is None:
                tip = raw_tip
            else:
                alpha = self.smoothing
                tip = (
                    old[0] + alpha * (raw_tip[0] - old[0]),
                    old[1] + alpha * (raw_tip[1] - old[1]),
                )
            self._smoothed[side] = tip
            fingertip_positions = tuple(
                (points[index][0], points[index][1])
                for index in (4, 8, 12, 16, 20)
            )

            wrist = (points[0][0], points[0][1])
            palm = (points[9][0], points[9][1])
            palm_size = max(1.0, self._distance(wrist, palm))
            pinch_distance = self._distance(
                fingertip_positions[0],
                fingertip_positions[1],
            )
            pinch_ratio = pinch_distance / palm_size

            pinch_active = self._pinch_active.get(side, False)
            pinch_started = False
            pinch_released = False
            if pinch_active:
                if pinch_ratio >= self.pinch_release_threshold:
                    self._release_candidate[side] = self._release_candidate.get(side, 0) + 1
                    if self._release_candidate[side] >= 2:
                        pinch_active = False
                        pinch_released = True
                        self._release_candidate[side] = 0
                else:
                    self._release_candidate[side] = 0
            else:
                if pinch_ratio <= self.pinch_threshold:
                    self._pinch_candidate[side] = self._pinch_candidate.get(side, 0) + 1
                    if self._pinch_candidate[side] >= 2:
                        pinch_active = True
                        pinch_started = True
                        self._pinch_candidate[side] = 0
                else:
                    self._pinch_candidate[side] = 0
            self._pinch_active[side] = pinch_active

            gesture = str(getattr(hand, "gesture", "No gesture"))
            gesture_confidence = float(
                getattr(hand, "gesture_confidence", 0.0)
            )
            if gesture_confidence < self.confidence_threshold:
                gesture = "Pointing" if pinch_ratio > self.pinch_release_threshold and fingertip_positions[1][1] < wrist[1] else "Open Palm"
            if pinch_active:
                gesture = "Pinch"

            previous_gesture = self._gesture.get(side)
            if gesture != previous_gesture:
                self._gesture[side] = gesture
                events.append(
                    HandEvent(
                        "GestureChanged",
                        side,
                        tip,
                        points,
                        max(confidence, gesture_confidence),
                        timestamp,
                    )
                )
            if pinch_started:
                events.append(
                    HandEvent("PinchStarted", side, tip, points, confidence, timestamp)
                )
            if pinch_released:
                events.append(
                    HandEvent("PinchReleased", side, tip, points, confidence, timestamp)
                )

            old_tip = self._old_tip.get(side)
            if old_tip is None:
                velocity = (0.0, 0.0)
            else:
                dt = max(delta_time, 1e-3)
                velocity = (
                    (tip[0] - old_tip[0]) / dt,
                    (tip[1] - old_tip[1]) / dt,
                )
            self._old_tip[side] = tip
            states.append(
                HandState(
                    side=side,
                    position=tip,
                    fingertip_positions=fingertip_positions,
                    gesture=gesture,
                    confidence=max(confidence, gesture_confidence),
                    pinch_active=pinch_active,
                    pinch_started=pinch_started,
                    pinch_released=pinch_released,
                    velocity=velocity,
                )
            )

        for side in tuple(self._smoothed):
            if side not in seen:
                self._smoothed.pop(side, None)
                self._old_tip.pop(side, None)
                self._pinch_active.pop(side, None)
                self._pinch_candidate.pop(side, None)
                self._release_candidate.pop(side, None)
                self._gesture.pop(side, None)
                events.append(
                    HandEvent(
                        "HandLost",
                        side,
                        (0.0, 0.0),
                        (),
                        0.0,
                        timestamp,
                    )
                )
        return states, tuple(events)

    def reset(self) -> None:
        self._smoothed.clear()
        self._old_tip.clear()
        self._pinch_active.clear()
        self._pinch_candidate.clear()
        self._release_candidate.clear()
        self._gesture.clear()
