from dataclasses import dataclass, field
from pathlib import Path
import math
import time
from typing import Sequence

import cv2
import numpy as np

from .config import StudioConfig
from .hand_interaction import HandState, SharedHandInteraction


PALETTE = (
    (255, 255, 255),
    (255, 90, 90),
    (255, 190, 70),
    (255, 240, 90),
    (90, 220, 120),
    (80, 190, 255),
    (150, 120, 255),
    (255, 120, 220),
)


@dataclass(slots=True)
class Stroke:
    points: list[tuple[int, int]] = field(default_factory=list)
    color: tuple[int, int, int] = (255, 200, 80)
    size: int = 14
    brush: str = "Standard"
    eraser: bool = False


class AirCanvas:
    def __init__(self, config: StudioConfig | None = None):
        self.config = config or StudioConfig()
        self.width = 1280
        self.height = 720
        self.canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.canvas[:] = (18, 24, 34)
        self.strokes: list[Stroke] = []
        self.redo_stack: list[Stroke] = []
        self.current: Stroke | None = None
        self.color = tuple(self.config.default_color)
        self.brush = self.config.brush_name
        self.style = self.config.canvas_style
        self.brush_size = max(2, int(self.config.brush_size))
        self.eraser = False
        self.symmetry = False
        self.mirrored = bool(self.config.mirrored_drawing)
        self.grid = False
        self.particles: list[tuple[float, float, tuple[int, int, int], float]] = []
        self.cursor: tuple[int, int] | None = None
        self.drawing = False
        self.tracking_status = "Waiting"
        self.gesture_status = "No hand"
        self.interaction = SharedHandInteraction(
            smoothing=self.config.landmark_smoothing,
            pinch_threshold=self.config.pinch_threshold,
            pinch_release_threshold=self.config.pinch_release_threshold,
            confidence_threshold=self.config.gesture_confidence,
            preferred_hand=self.config.left_right_preference,
        )
        self.exit_requested = False
        self.requested_mode = "creative_studio"
        self._mouse_position: tuple[int, int] | None = None
        self._mouse_down = False

    def set_mouse_position(self, position: tuple[int, int] | None) -> None:
        self._mouse_position = position

    def set_mouse_down(self, active: bool) -> None:
        self._mouse_down = active

    def update(
        self,
        hands: Sequence[object],
        delta_time: float,
    ) -> np.ndarray:
        states, events = self.interaction.update(
            hands,
            self.width,
            self.height,
            delta_time,
            time.monotonic(),
        )
        if not states:
            self.tracking_status = "Lost"
            if self.drawing:
                self.drawing = False
                self.current = None
        else:
            self.tracking_status = f"{len(states)} hand(s)"
            self.gesture_status = " / ".join(
                f"{state.side}: {state.gesture}" for state in states
            )
            state = next(
                (
                    item
                    for item in states
                    if item.side == self.interaction.preferred_hand
                ),
                states[0],
            )
            x, y = state.position
            self.cursor = (int(x), int(y))
            if state.pinch_started:
                self.begin_stroke(self.cursor)
            if state.pinch_released:
                self.end_stroke()
            if state.gesture == "Closed Fist":
                self.eraser = True
            elif state.gesture == "Open Palm":
                self.eraser = False
                if self.drawing:
                    self.end_stroke()
            elif state.gesture != "Pinch":
                self.eraser = False
            if self.drawing and state.pinch_active:
                self.add_point(self.cursor)

        if self._mouse_position is not None and not states:
            self.cursor = self._mouse_position
            if self._mouse_down:
                if not self.drawing:
                    self.begin_stroke(self.cursor)
                self.add_point(self.cursor)
            elif self.drawing:
                self.end_stroke()
        elif self._mouse_position is not None:
            self.cursor = self._mouse_position

        for event in events:
            if event.name == "HandLost":
                self.drawing = False
                self.current = None
        self._update_particles(delta_time)
        return self.render()

    def begin_stroke(self, point: tuple[int, int]) -> None:
        if point[0] < 0 or point[1] < 80 or point[1] > self.height - 80:
            return
        self.drawing = True
        self.current = Stroke(
            points=[point],
            color=self.color,
            size=self.brush_size,
            brush=self.brush,
            eraser=self.eraser,
        )

    def add_point(self, point: tuple[int, int]) -> None:
        if not self.drawing or self.current is None:
            return
        if point[1] < 80 or point[1] > self.height - 80:
            return
        if not self.current.points:
            self.current.points.append(point)
            return
        previous = self.current.points[-1]
        distance = math.hypot(point[0] - previous[0], point[1] - previous[1])
        if distance < 1.5:
            return
        steps = max(1, int(distance / 5.0))
        for step in range(1, steps + 1):
            interpolated = (
                int(previous[0] + (point[0] - previous[0]) * step / steps),
                int(previous[1] + (point[1] - previous[1]) * step / steps),
            )
            self.current.points.append(interpolated)
            if self.symmetry:
                mirrored = (self.width - interpolated[0], interpolated[1])
                if mirrored not in self.current.points:
                    self.current.points.append(mirrored)
        if self.style == "Effects" and self.brush in ("Particle", "Spray"):
            for _ in range(3 if self.brush == "Particle" else 7):
                angle = np.random.random() * math.tau
                radius = np.random.random() * self.brush_size
                self.particles.append(
                    (
                        point[0] + math.cos(angle) * radius,
                        point[1] + math.sin(angle) * radius,
                        self._brush_color(point),
                        1.0,
                    )
                )
                if len(self.particles) > 500:
                    del self.particles[:100]

    def end_stroke(self) -> None:
        if self.current is not None and len(self.current.points) > 0:
            self.strokes.append(self.current)
            self.redo_stack.clear()
        self.current = None
        self.drawing = False

    def undo(self) -> bool:
        if not self.strokes:
            return False
        self.redo_stack.append(self.strokes.pop())
        return True

    def redo(self) -> bool:
        if not self.redo_stack:
            return False
        self.strokes.append(self.redo_stack.pop())
        return True

    def clear(self) -> bool:
        if not self.strokes and self.current is None:
            return True
        self.strokes.clear()
        self.current = None
        self.drawing = False
        self.redo_stack.clear()
        return True

    def save(self, path: str | Path) -> bool:
        output = self.render()
        return bool(cv2.imwrite(str(path), output))

    def cycle_brush(self, direction: int = 1) -> str:
        brushes = (
            "Standard",
            "Neon",
            "Rainbow",
            "Particle",
            "Spray",
            "Glow",
        )
        index = brushes.index(self.brush) if self.brush in brushes else 0
        self.brush = brushes[(index + direction) % len(brushes)]
        return self.brush

    def cycle_color(self, direction: int = 1) -> tuple[int, int, int]:
        index = PALETTE.index(self.color) if self.color in PALETTE else 0
        self.color = PALETTE[(index + direction) % len(PALETTE)]
        return self.color

    def _brush_color(self, point: tuple[int, int]) -> tuple[int, int, int]:
        if self.style != "Effects" or self.brush != "Rainbow":
            return self.color
        hue = int((point[0] * 0.7 + time.monotonic() * 180) % 180)
        return tuple(
            int(value)
            for value in cv2.cvtColor(
                np.uint8([[[hue, 255, 255]]]),
                cv2.COLOR_HSV2BGR,
            )[0][0]
        )

    def _update_particles(self, delta_time: float) -> None:
        updated = []
        for x, y, color, life in self.particles:
            y -= 18.0 * delta_time
            life -= delta_time * 1.1
            if life > 0:
                updated.append((x, y, color, life))
        self.particles = updated[-500:]

    def _draw_stroke(self, output: np.ndarray, stroke: Stroke) -> None:
        if len(stroke.points) < 1:
            return
        if stroke.eraser:
            color = (18, 24, 34)
        else:
            color = stroke.color
        thickness = 2 if stroke.eraser else stroke.size
        for index in range(1, len(stroke.points)):
            cv2.line(
                output,
                stroke.points[index - 1],
                stroke.points[index],
                color,
                thickness,
                cv2.LINE_AA,
            )
        if len(stroke.points) == 1:
            cv2.circle(
                output,
                stroke.points[0],
                max(2, thickness // 2),
                color,
                -1,
                cv2.LINE_AA,
            )
        if not stroke.eraser and stroke.brush in ("Neon", "Glow"):
            glow = cv2.GaussianBlur(output, (0, 0), stroke.size / 3)
            cv2.addWeighted(glow, 0.45, output, 0.55, 0, output)

    def render(self) -> np.ndarray:
        output = self.canvas.copy()
        if self.grid:
            for x in range(0, self.width, 40):
                cv2.line(output, (x, 80), (x, self.height - 80), (40, 48, 58), 1)
            for y in range(80, self.height - 80, 40):
                cv2.line(output, (0, y), (self.width, y), (40, 48, 58), 1)
        for stroke in self.strokes:
            self._draw_stroke(output, stroke)
        if self.current is not None:
            self._draw_stroke(output, self.current)
        for x, y, color, life in self.particles:
            cv2.circle(
                output,
                (int(x), int(y)),
                max(1, int(self.brush_size * life / 3)),
                color,
                -1,
                cv2.LINE_AA,
            )
        cv2.rectangle(output, (0, 0), (self.width, 76), (30, 38, 50), -1)
        cv2.rectangle(
            output,
            (0, self.height - 76),
            (self.width, self.height),
            (30, 38, 50),
            -1,
        )
        cv2.putText(
            output,
            f"AIR CANVAS  {self.style}  |  {self.brush}",
            (20, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (235, 245, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            output,
            f"Hand: {self.tracking_status}  Gesture: {self.gesture_status}",
            (20, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (160, 220, 245),
            1,
            cv2.LINE_AA,
        )
        x = 20
        for color in PALETTE:
            cv2.rectangle(output, (x, self.height - 62), (x + 38, self.height - 24), color, -1)
            if color == self.color:
                cv2.rectangle(output, (x - 2, self.height - 64), (x + 40, self.height - 22), (255, 255, 255), 2)
            x += 48
        cv2.putText(
            output,
            (
                "B brush  C color  [ ] size  E eraser  U undo  Y redo  "
                "X clear  S save  G grid  H symmetry  V classic/effects  Esc studio"
            ),
            (x + 10, self.height - 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (220, 235, 245),
            1,
            cv2.LINE_AA,
        )
        if self.cursor is not None:
            cv2.circle(
                output,
                self.cursor,
                max(5, self.brush_size // 2),
                (255, 255, 255) if not self.eraser else (80, 180, 255),
                2,
                cv2.LINE_AA,
            )
        return output

    def close(self) -> None:
        self.interaction.reset()
