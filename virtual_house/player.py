from dataclasses import dataclass
import math
from typing import Iterable, Sequence


@dataclass(frozen=True, slots=True)
class PlayerCollider:
    x: float
    y: float
    half_x: float
    half_y: float


@dataclass(frozen=True, slots=True)
class PlayerConfig:
    walk_speed: float = 3.2
    sprint_multiplier: float = 1.7
    radius: float = 0.28
    minimum_x: float = -4.55
    maximum_x: float = 4.55
    minimum_y: float = -3.55
    maximum_y: float = 7.55


def apply_mouse_look(
    heading_degrees: float,
    pitch_degrees: float,
    delta_x: float,
    delta_y: float,
    sensitivity: float,
    invert_y: bool = False,
) -> tuple[float, float]:
    heading = heading_degrees - delta_x * sensitivity
    pitch_direction = 1.0 if invert_y else -1.0
    pitch = min(
        78.0,
        max(-78.0, pitch_degrees + delta_y * sensitivity * pitch_direction),
    )
    return heading, pitch


def movement_delta(
    keys: Iterable[str],
    heading_degrees: float,
    delta_time: float,
    config: PlayerConfig | None = None,
) -> tuple[float, float]:
    settings = config or PlayerConfig()
    pressed = set(keys)
    heading = math.radians(heading_degrees)
    forward_x, forward_y = -math.sin(heading), math.cos(heading)
    right_x, right_y = math.cos(heading), math.sin(heading)
    dx = dy = 0.0
    if "w" in pressed:
        dx += forward_x
        dy += forward_y
    if "s" in pressed:
        dx -= forward_x
        dy -= forward_y
    if "d" in pressed:
        dx += right_x
        dy += right_y
    if "a" in pressed:
        dx -= right_x
        dy -= right_y
    magnitude = math.hypot(dx, dy)
    if magnitude <= 1e-8:
        return 0.0, 0.0
    speed = settings.walk_speed * (
        settings.sprint_multiplier if "shift" in pressed else 1.0
    )
    distance = speed * max(0.0, delta_time) / magnitude
    return dx * distance, dy * distance


def resolve_movement(
    x: float,
    y: float,
    delta_x: float,
    delta_y: float,
    colliders: Sequence[PlayerCollider],
    config: PlayerConfig | None = None,
) -> tuple[float, float]:
    settings = config or PlayerConfig()
    radius_squared = settings.radius**2
    step_count = max(
        1,
        math.ceil(
            max(abs(delta_x), abs(delta_y))
            / max(settings.radius * 0.5, 0.05)
        ),
    )
    step_x, step_y = delta_x / step_count, delta_y / step_count
    current_x, current_y = x, y

    for _ in range(step_count):
        candidate_x = min(
            settings.maximum_x,
            max(settings.minimum_x, current_x + step_x),
        )
        candidate_y = min(
            settings.maximum_y,
            max(settings.minimum_y, current_y + step_y),
        )
        for collider in colliders:
            nearest_x = max(
                collider.x - collider.half_x,
                min(candidate_x, collider.x + collider.half_x),
            )
            nearest_y = max(
                collider.y - collider.half_y,
                min(candidate_y, collider.y + collider.half_y),
            )
            dx, dy = candidate_x - nearest_x, candidate_y - nearest_y
            distance_squared = dx * dx + dy * dy
            if distance_squared >= radius_squared:
                continue
            if distance_squared <= 1e-8:
                if abs(step_x) > abs(step_y):
                    candidate_x = current_x
                else:
                    candidate_y = current_y
                continue
            distance = math.sqrt(distance_squared)
            correction = settings.radius - distance
            candidate_x += dx / distance * correction
            candidate_y += dy / distance * correction
        current_x, current_y = candidate_x, candidate_y
    return current_x, current_y
