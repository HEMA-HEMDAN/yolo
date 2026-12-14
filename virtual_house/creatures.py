from dataclasses import dataclass
from enum import Enum
import math


class CreatureState(str, Enum):
    IDLE = "Idle"
    WANDER = "Wander"
    NOTICE = "Notice Player"
    FOLLOW = "Follow"
    ESCAPE = "Escape"
    MISCHIEF = "Mischief"
    HIT = "Hit Reaction"
    RECOVER = "Recover"
    PLAY = "Playful"


@dataclass(frozen=True, slots=True)
class CreatureDirective:
    state: CreatureState
    velocity: tuple[float, float, float]
    mischief: bool = False


@dataclass(slots=True)
class CreatureBrain:
    name: str
    state: CreatureState = CreatureState.IDLE
    wander_phase: float = 0.0
    recovery_time: float = 0.0
    play_time: float = 0.0
    mischief_time: float = 3.0
    hit_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    held: bool = False
    caught: bool = False

    def hit(self, direction: tuple[float, float], strength: float) -> None:
        magnitude = math.hypot(*direction)
        if magnitude <= 1e-6:
            direction = (0.0, 1.0)
            magnitude = 1.0
        scale = min(9.0, max(2.0, strength))
        self.hit_velocity = (
            direction[0] / magnitude * scale,
            direction[1] / magnitude * scale,
            min(5.0, 1.2 + scale * 0.35),
        )
        self.state = CreatureState.HIT
        self.recovery_time = 0.55

    def touched(self) -> None:
        if self.state not in (CreatureState.HIT, CreatureState.RECOVER):
            self.state = CreatureState.PLAY
            self.play_time = 0.8

    def update(
        self,
        position: tuple[float, float, float],
        player_position: tuple[float, float, float],
        delta_time: float,
    ) -> CreatureDirective:
        dt = max(0.0, delta_time)
        if self.held:
            return CreatureDirective(self.state, (0.0, 0.0, 0.0))
        if self.state == CreatureState.HIT:
            vx, vy, vz = self.hit_velocity
            vz -= 8.5 * dt
            self.hit_velocity = (vx * max(0.0, 1 - dt), vy * max(0.0, 1 - dt), vz)
            self.recovery_time -= dt
            if self.recovery_time <= 0:
                self.state = CreatureState.RECOVER
                self.recovery_time = 0.35
            return CreatureDirective(CreatureState.HIT, self.hit_velocity)
        if self.state == CreatureState.RECOVER:
            self.recovery_time -= dt
            if self.recovery_time <= 0:
                self.state = CreatureState.IDLE
            return CreatureDirective(CreatureState.RECOVER, (0.0, 0.0, 0.0))
        if self.state == CreatureState.PLAY:
            self.play_time -= dt
            if self.play_time > 0:
                return CreatureDirective(CreatureState.PLAY, (0.0, 0.0, 0.0))
            self.state = CreatureState.IDLE

        dx = player_position[0] - position[0]
        dy = player_position[1] - position[1]
        distance = math.hypot(dx, dy)
        self.wander_phase += dt * 0.55
        mischief = False

        if self.name == "Buddy":
            if distance < 3.8:
                self.state = CreatureState.FOLLOW
                velocity = self._direction(dx, dy, 1.15)
            elif distance < 6.0:
                self.state = CreatureState.NOTICE
                velocity = (0.0, 0.0, 0.0)
            else:
                self.state = CreatureState.WANDER
                velocity = self._wander(0.55)
        elif self.name == "Runner":
            if distance < 5.0:
                self.state = CreatureState.ESCAPE
                velocity = self._direction(-dx, -dy, 1.8)
            elif distance < 7.0:
                self.state = CreatureState.NOTICE
                velocity = (0.0, 0.0, 0.0)
            else:
                self.state = CreatureState.WANDER
                velocity = self._wander(0.8)
        else:
            self.mischief_time -= dt
            if distance < 7.0:
                self.state = CreatureState.MISCHIEF
            else:
                self.state = CreatureState.WANDER
            if self.mischief_time <= 0:
                self.mischief_time = 4.5
                mischief = True
            velocity = self._wander(0.7)
        return CreatureDirective(self.state, velocity, mischief)

    def _wander(self, speed: float) -> tuple[float, float, float]:
        return (
            math.cos(self.wander_phase) * speed,
            math.sin(self.wander_phase * 0.73) * speed,
            0.0,
        )

    @staticmethod
    def _direction(
        x: float,
        y: float,
        speed: float,
    ) -> tuple[float, float, float]:
        magnitude = math.hypot(x, y)
        if magnitude <= 1e-6:
            return 0.0, 0.0, 0.0
        return x / magnitude * speed, y / magnitude * speed, 0.0
