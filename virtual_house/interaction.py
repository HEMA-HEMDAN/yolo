from dataclasses import dataclass
import math
from typing import Any, Sequence


@dataclass(frozen=True, slots=True)
class PinchEvent:
    active: bool
    started: bool = False
    released: bool = False


@dataclass(frozen=True, slots=True)
class PunchEvent:
    triggered: bool = False
    strength: float = 0.0
    direction: tuple[float, float] = (0.0, 1.0)


class PinchDebouncer:
    def __init__(
        self,
        activate_threshold: float = 0.34,
        release_threshold: float = 0.52,
        confirm_frames: int = 2,
    ):
        if not 0 < activate_threshold < release_threshold:
            raise ValueError("Pinch activation must be below its release threshold.")
        if confirm_frames < 1:
            raise ValueError("Pinch confirmation must be positive.")
        self.activate_threshold = activate_threshold
        self.release_threshold = release_threshold
        self.confirm_frames = confirm_frames
        self.active = False
        self._activate_count = 0
        self._release_count = 0

    def update(self, ratio: float) -> PinchEvent:
        if not math.isfinite(ratio):
            return PinchEvent(active=self.active)
        if self.active:
            if ratio >= self.release_threshold:
                self._release_count += 1
                if self._release_count >= self.confirm_frames:
                    self.active = False
                    self._release_count = 0
                    return PinchEvent(active=False, released=True)
            else:
                self._release_count = 0
            return PinchEvent(active=True)
        if ratio <= self.activate_threshold:
            self._activate_count += 1
            if self._activate_count >= self.confirm_frames:
                self.active = True
                self._activate_count = 0
                return PinchEvent(active=True, started=True)
        else:
            self._activate_count = 0
        return PinchEvent(active=False)

    def reset(self) -> PinchEvent:
        was_active = self.active
        self.active = False
        self._activate_count = 0
        self._release_count = 0
        return PinchEvent(active=False, released=was_active)


@dataclass(frozen=True, slots=True)
class MappedHand:
    side: str
    points: tuple[tuple[float, float, float], ...]
    pinch: PinchEvent
    punch: PunchEvent = PunchEvent()

    @property
    def index_tip(self) -> tuple[float, float, float]:
        return self.points[8]


class HandMapper:
    """Maps mirrored webcam landmarks into a camera-relative interaction volume."""

    def __init__(
        self,
        lateral_span: float = 1.8,
        vertical_span: float = 1.35,
        smoothing: float = 0.42,
        minimum_depth: float = 1.45,
        maximum_depth: float = 3.2,
    ):
        if lateral_span <= 0 or vertical_span <= 0:
            raise ValueError("Hand mapping spans must be positive.")
        if not 0 < smoothing <= 1:
            raise ValueError("Hand smoothing must be in (0, 1].")
        self.lateral_span = lateral_span
        self.vertical_span = vertical_span
        self.smoothing = smoothing
        self.minimum_depth = minimum_depth
        self.maximum_depth = maximum_depth
        self._pinches: dict[str, PinchDebouncer] = {}
        self._smoothed: dict[str, tuple[tuple[float, float, float], ...]] = {}
        self._punch_history: dict[str, list[tuple[float, tuple[float, float, float]]]] = {}
        self._punch_cooldown: dict[str, float] = {}

    def map_hands(
        self,
        hands: Sequence[Any],
        camera_position: Sequence[float],
        heading_degrees: float,
        delta_time: float,
    ) -> tuple[list[MappedHand], tuple[str, ...]]:
        camera_x, camera_y, camera_z = map(float, camera_position)
        heading = math.radians(heading_degrees)
        forward = (-math.sin(heading), math.cos(heading))
        right = (math.cos(heading), math.sin(heading))
        mapped: list[MappedHand] = []
        seen: set[str] = set()

        for hand in hands:
            side = getattr(hand, "side", "Unknown")
            landmarks = getattr(hand, "landmarks", ())
            if side not in ("Left", "Right") or len(landmarks) < 21:
                continue
            seen.add(side)
            wrist_z = float(getattr(landmarks[0], "z", 0.0))
            points = []
            for landmark in landmarks[:21]:
                lateral = (float(landmark.x) - 0.5) * self.lateral_span
                vertical = (0.5 - float(landmark.y)) * self.vertical_span
                relative_depth = float(getattr(landmark, "z", wrist_z)) - wrist_z
                depth = min(
                    self.maximum_depth,
                    max(
                        self.minimum_depth,
                        2.2 - relative_depth * 1.5,
                    ),
                )
                points.append(
                    (
                        camera_x + forward[0] * depth + right[0] * lateral,
                        camera_y + forward[1] * depth + right[1] * lateral,
                        camera_z + vertical,
                    )
                )

            old = self._smoothed.get(side)
            if old is not None:
                alpha = min(
                    1.0,
                    self.smoothing * max(0.35, min(2.0, delta_time * 30.0)),
                )
                points = [
                    tuple(previous + alpha * (current - previous) for previous, current in zip(old_point, point))
                    for old_point, point in zip(old, points)
                ]
            filtered = tuple(points)
            self._smoothed[side] = filtered

            wrist = landmarks[0]
            palm = landmarks[9]
            thumb, index = landmarks[4], landmarks[8]
            palm_size = math.hypot(float(palm.x) - float(wrist.x), float(palm.y) - float(wrist.y))
            pinch_distance = math.hypot(float(thumb.x) - float(index.x), float(thumb.y) - float(index.y))
            ratio = pinch_distance / palm_size if palm_size > 1e-6 else math.inf
            detector = self._pinches.setdefault(side, PinchDebouncer())
            pinch = detector.update(ratio)

            cooldown = max(0.0, self._punch_cooldown.get(side, 0.0) - delta_time)
            self._punch_cooldown[side] = cooldown
            history = self._punch_history.setdefault(side, [])
            index_tip = filtered[8]
            history.append((delta_time, index_tip))
            history[:] = history[-6:]
            punch = PunchEvent()
            if cooldown <= 1e-6 and len(history) >= 3:
                start_time = sum(sample_dt for sample_dt, _ in history[:-1])
                start = history[0][1]
                end = index_tip
                elapsed = max(1e-3, start_time)
                velocity = tuple((end_axis - start_axis) / elapsed for end_axis, start_axis in zip(end, start))
                forward = -math.sin(heading), math.cos(heading)
                forward_speed = velocity[0] * forward[0] + velocity[1] * forward[1]
                lateral_speed = velocity[0] * right[0] + velocity[1] * right[1]
                speed = math.hypot(forward_speed, lateral_speed)
                if speed > 2.8:
                    punch = PunchEvent(True, min(9.0, speed), (forward_speed / speed, lateral_speed / speed))
                    self._punch_cooldown[side] = 0.8
                    history.clear()
            mapped.append(MappedHand(side, filtered, pinch, punch))

        lost = tuple(side for side in tuple(self._pinches) if side not in seen)
        for side in lost:
            self._pinches.pop(side).reset()
            self._smoothed.pop(side, None)
            self._punch_history.pop(side, None)
            self._punch_cooldown.pop(side, None)
        return mapped, lost

    def reset(self) -> None:
        self._pinches.clear()
        self._smoothed.clear()
        self._punch_history.clear()
        self._punch_cooldown.clear()
