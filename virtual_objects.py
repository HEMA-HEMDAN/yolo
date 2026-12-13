from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import math
import time
from typing import Any, Sequence

import cv2
import numpy as np


@dataclass(slots=True)
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray

    def __post_init__(self):
        self.vertices = np.asarray(self.vertices, dtype=np.float32)
        self.faces = np.asarray(self.faces, dtype=np.int32).reshape(-1, 3)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
            raise ValueError("Mesh vertices must have shape (n, 3).")
        if self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError("Mesh faces must contain triangles with shape (n, 3).")
        if not np.isfinite(self.vertices).all():
            raise ValueError("Mesh vertices must be finite.")
        if self.faces.size and (
            self.faces.min() < 0 or self.faces.max() >= len(self.vertices)
        ):
            raise ValueError("Mesh faces reference a missing vertex.")


def cube_mesh() -> Mesh:
    vertices = [
        (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
        (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
    ]
    faces = [
        (0, 3, 2), (0, 2, 1), (4, 5, 6), (4, 6, 7),
        (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5),
        (0, 1, 5), (0, 5, 4), (3, 7, 6), (3, 6, 2),
    ]
    return Mesh(vertices, faces)


def sphere_mesh(rings: int = 6, segments: int = 10) -> Mesh:
    if rings < 2 or segments < 3:
        raise ValueError("A sphere needs at least 2 rings and 3 segments.")
    vertices = [(0.0, 1.0, 0.0)]
    for ring in range(1, rings):
        phi = math.pi * ring / rings
        for segment in range(segments):
            theta = 2.0 * math.pi * segment / segments
            vertices.append(
                (
                    math.sin(phi) * math.cos(theta),
                    math.cos(phi),
                    math.sin(phi) * math.sin(theta),
                )
            )
    south = len(vertices)
    vertices.append((0.0, -1.0, 0.0))

    faces = []
    for segment in range(segments):
        next_segment = (segment + 1) % segments
        faces.append((0, 1 + segment, 1 + next_segment))
        for ring in range(rings - 2):
            first = 1 + ring * segments + segment
            first_next = 1 + ring * segments + next_segment
            below = first + segments
            below_next = first_next + segments
            faces.extend(
                ((first, below, first_next), (first_next, below, below_next))
            )
        last_ring = 1 + (rings - 2) * segments
        faces.append((south, last_ring + next_segment, last_ring + segment))
    return Mesh(vertices, faces)


def pyramid_mesh() -> Mesh:
    vertices = [
        (-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1), (0, 1, 0)
    ]
    faces = [
        (0, 2, 1), (0, 3, 2),
        (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4),
    ]
    return Mesh(vertices, faces)


def torus_mesh(rings: int = 12, sides: int = 6) -> Mesh:
    if rings < 3 or sides < 3:
        raise ValueError("A torus needs at least 3 rings and 3 sides.")
    major_radius = 0.72
    minor_radius = 0.28
    vertices = []
    for ring in range(rings):
        theta = 2.0 * math.pi * ring / rings
        for side in range(sides):
            phi = 2.0 * math.pi * side / sides
            radius = major_radius + minor_radius * math.cos(phi)
            vertices.append(
                (
                    radius * math.cos(theta),
                    minor_radius * math.sin(phi),
                    radius * math.sin(theta),
                )
            )
    faces = []
    for ring in range(rings):
        next_ring = (ring + 1) % rings
        for side in range(sides):
            next_side = (side + 1) % sides
            a = ring * sides + side
            b = next_ring * sides + side
            c = next_ring * sides + next_side
            d = ring * sides + next_side
            faces.extend(((a, b, d), (b, c, d)))
    return Mesh(vertices, faces)


MESH_GENERATORS = {
    "Cube": cube_mesh,
    "Sphere": sphere_mesh,
    "Pyramid": pyramid_mesh,
    "Torus": torus_mesh,
}
OBJECT_COLORS = {
    "Cube": (240, 125, 55),
    "Sphere": (95, 205, 110),
    "Pyramid": (65, 155, 240),
    "Torus": (205, 95, 210),
}


@dataclass(slots=True)
class VirtualObject:
    object_id: str
    object_type: str
    mesh: Mesh
    position: np.ndarray
    rotation: np.ndarray
    scale: float
    color: tuple[int, int, int]
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    angular_velocity: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float32)
    )
    selected: bool = False
    mass: float = 1.0
    restitution: float = 0.48
    frozen: bool = False
    destroyed: bool = False
    interaction_state: str = "idle"

    def __post_init__(self):
        self.position = np.asarray(self.position, dtype=np.float32)
        self.rotation = np.asarray(self.rotation, dtype=np.float32)
        self.velocity = np.asarray(self.velocity, dtype=np.float32)
        self.angular_velocity = np.asarray(self.angular_velocity, dtype=np.float32)
        if self.position.shape != (3,) or self.rotation.shape != (3,):
            raise ValueError("Object position and rotation must contain three values.")
        if self.velocity.shape != (3,) or self.angular_velocity.shape != (3,):
            raise ValueError("Object velocity vectors must contain three values.")
        if not all(
            np.isfinite(values).all()
            for values in (
                self.position,
                self.rotation,
                self.velocity,
                self.angular_velocity,
            )
        ):
            raise ValueError("Object transforms and velocities must be finite.")
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Object scale must be a positive finite number.")
        if not math.isfinite(self.mass) or self.mass <= 0:
            raise ValueError("Object mass must be a positive finite number.")


@dataclass(frozen=True, slots=True)
class VirtualCamera:
    width: int = 640
    height: int = 480
    focal_x: float = 500.0
    focal_y: float = 500.0
    near_plane: float = 0.1
    max_screen_extent: float = 4096.0

    @property
    def center_x(self) -> float:
        return self.width / 2.0

    @property
    def center_y(self) -> float:
        return self.height / 2.0

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Projection points must have shape (n, 3).")
        valid = (
            np.isfinite(points).all(axis=1)
            & (points[:, 2] >= self.near_plane)
        )
        projected = np.full((len(points), 2), np.nan, dtype=np.float32)
        if valid.any():
            visible = points[valid]
            projected[valid, 0] = (
                self.focal_x * visible[:, 0] / visible[:, 2] + self.center_x
            )
            projected[valid, 1] = (
                self.focal_y * visible[:, 1] / visible[:, 2] + self.center_y
            )
        valid &= (
            np.abs(projected[:, 0]) <= self.max_screen_extent
        ) & (np.abs(projected[:, 1]) <= self.max_screen_extent)
        return projected, valid

    def screen_to_world(self, point: tuple[float, float], depth: float) -> np.ndarray:
        if not math.isfinite(depth) or depth < self.near_plane:
            raise ValueError("World projection depth must be in front of the camera.")
        x, y = point
        return np.asarray(
            (
                (x - self.center_x) * depth / self.focal_x,
                (y - self.center_y) * depth / self.focal_y,
                depth,
            ),
            dtype=np.float32,
        )


@dataclass(slots=True)
class PhysicsConfig:
    gravity: float = -7.5
    ground_y: float = -1.55
    restitution: float = 0.55
    friction: float = 0.82
    linear_damping: float = 0.995
    angular_damping: float = 0.985
    maximum_speed: float = 8.0
    fixed_timestep: float = 1 / 60
    world_x: float = 2.2
    world_z: tuple[float, float] = (1.8, 7.0)


@dataclass(slots=True)
class Particle:
    position: np.ndarray
    velocity: np.ndarray
    lifetime: float
    size: float
    color: tuple[int, int, int]
    alpha: float = 1.0
    initial_lifetime: float = 1.0

    def __post_init__(self):
        self.position = np.asarray(self.position, dtype=np.float32)
        self.velocity = np.asarray(self.velocity, dtype=np.float32)
        self.initial_lifetime = self.lifetime


class ParticleSystem:
    def __init__(self, maximum_particles: int = 420):
        self.maximum_particles = maximum_particles
        self.particles: list[Particle] = []
        self.rings: list[dict[str, Any]] = []

    def burst(
        self,
        position: Sequence[float],
        color: tuple[int, int, int] = (255, 220, 90),
        count: int = 24,
        speed: float = 2.8,
    ) -> None:
        origin = np.asarray(position, dtype=np.float32)
        for _ in range(min(count, max(0, self.maximum_particles - len(self.particles)))):
            direction = np.random.default_rng().normal(size=3)
            direction[2] *= 0.45
            length = float(np.linalg.norm(direction))
            if length < 1e-6:
                direction[:] = (0, 1, 0)
            else:
                direction /= length
            velocity = direction * np.random.default_rng().uniform(0.45, 1.0) * speed
            lifetime = float(np.random.default_rng().uniform(0.35, 0.75))
            self.particles.append(
                Particle(
                    origin.copy(),
                    velocity.astype(np.float32),
                    lifetime,
                    float(np.random.default_rng().uniform(2.0, 5.5)),
                    color,
                )
            )
        self.particles[:] = self.particles[-self.maximum_particles:]

    def trail(
        self,
        position: Sequence[float],
        color: tuple[int, int, int] = (80, 240, 255),
    ) -> None:
        if len(self.particles) >= self.maximum_particles:
            return
        rng = np.random.default_rng()
        self.particles.append(
            Particle(
                np.asarray(position, dtype=np.float32),
                rng.normal(0.0, 0.12, 3).astype(np.float32),
                0.35,
                float(rng.uniform(1.5, 3.5)),
                color,
            )
        )

    def add_ring(
        self,
        position: Sequence[float],
        color: tuple[int, int, int] = (80, 240, 255),
        radius: float = 0.1,
        lifetime: float = 0.55,
    ) -> None:
        self.rings.append(
            {
                "position": np.asarray(position, dtype=np.float32),
                "radius": radius,
                "max_radius": max(radius, 2.5),
                "lifetime": lifetime,
                "initial_lifetime": lifetime,
                "color": color,
            }
        )

    def advance(self, delta_time: float) -> None:
        dt = min(max(float(delta_time), 0.0), 0.05)
        for particle in self.particles:
            particle.velocity[1] -= 3.2 * dt
            particle.position += particle.velocity * dt
            particle.lifetime -= dt
            particle.alpha = max(0.0, particle.lifetime / particle.initial_lifetime)
        self.particles[:] = [particle for particle in self.particles if particle.lifetime > 0]
        for ring in self.rings:
            ring["lifetime"] -= dt
            progress = 1.0 - ring["lifetime"] / ring["initial_lifetime"]
            ring["radius"] = ring["radius"] + (ring["max_radius"] - ring["radius"]) * min(
                1.0, dt * 5.0 + progress * 0.08
            )
        self.rings[:] = [ring for ring in self.rings if ring["lifetime"] > 0]

    def reset(self) -> None:
        self.particles.clear()
        self.rings.clear()

    def update(self, delta_time: float) -> None:
        self.advance(delta_time)


class PowerType(str, Enum):
    GRAVITY_GUN = "Gravity Gun"
    SHOCKWAVE = "Shockwave"
    EXPLOSION = "Explosion"
    FREEZE = "Freeze"
    MAGNET = "Magnet"
    SLOW_MOTION = "Slow Motion"


class GameMode(str, Enum):
    FREE_PLAY = "Free Play"
    TARGET_SMASH = "Target Smash"
    CATCH_OBJECTS = "Catch Objects"
    CHAOS_SURVIVAL = "Chaos Survival"


@dataclass(slots=True)
class GameState:
    mode: GameMode = GameMode.FREE_PLAY
    power: PowerType = PowerType.GRAVITY_GUN
    score: int = 0
    missed: int = 0
    survival_time: float = 0.0
    targets_remaining: int = 0
    paused: bool = False
    feedback: str = "Free Play ready"


PhysicsSystem = PhysicsConfig


def rotation_matrix(rotation: Sequence[float]) -> np.ndarray:
    x_angle, y_angle, z_angle = map(float, rotation)
    sx, cx = math.sin(x_angle), math.cos(x_angle)
    sy, cy = math.sin(y_angle), math.cos(y_angle)
    sz, cz = math.sin(z_angle), math.cos(z_angle)
    rotate_x = np.asarray(
        ((1, 0, 0), (0, cx, -sx), (0, sx, cx)), dtype=np.float32
    )
    rotate_y = np.asarray(
        ((cy, 0, sy), (0, 1, 0), (-sy, 0, cy)), dtype=np.float32
    )
    rotate_z = np.asarray(
        ((cz, -sz, 0), (sz, cz, 0), (0, 0, 1)), dtype=np.float32
    )
    return rotate_z @ rotate_y @ rotate_x


def transform_vertices(obj: VirtualObject) -> np.ndarray:
    return obj.mesh.vertices @ rotation_matrix(obj.rotation).T * obj.scale + obj.position


class Scene:
    def __init__(
        self,
        camera: VirtualCamera | None = None,
        physics: PhysicsConfig | None = None,
    ):
        self.camera = camera or VirtualCamera()
        self.physics = physics or PhysicsConfig()
        self.objects: list[VirtualObject] = []
        self._next_id = 1
        self._next_type = 0
        self.selected_id: str | None = None
        self.particles = ParticleSystem()
        self.game = GameState()
        self.slow_motion_factor = 1.0
        self.slow_motion_remaining = 0.0
        self._physics_accumulator = 0.0
        self._mode_spawn_timer = 0.0
        self.maximum_objects = 32
        self.reset_scene()

    def create_object(
        self,
        object_type: str,
        position: Sequence[float] = (0.0, 0.0, 4.0),
        scale: float = 0.5,
        rotation: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> VirtualObject:
        if len(self.objects) >= self.maximum_objects:
            return self.objects[0]
        if object_type not in MESH_GENERATORS:
            raise ValueError(f"Unknown virtual object type: {object_type}")
        mass = 0.7 if object_type == "Sphere" else 1.0
        if object_type == "Torus":
            mass = 1.3
        obj = VirtualObject(
            object_id=f"object-{self._next_id}",
            object_type=object_type,
            mesh=MESH_GENERATORS[object_type](),
            position=np.asarray(position, dtype=np.float32),
            rotation=np.asarray(rotation, dtype=np.float32),
            scale=scale,
            color=OBJECT_COLORS[object_type],
            mass=mass,
            restitution=self.physics.restitution,
        )
        self._next_id += 1
        self.objects.append(obj)
        return obj

    def create_next_object(self) -> VirtualObject:
        object_type = tuple(MESH_GENERATORS)[self._next_type % len(MESH_GENERATORS)]
        self._next_type += 1
        offset = (self._next_id - 1) % 4
        x = (-0.9, 0.9, -0.5, 0.5)[offset]
        y = (-0.5, -0.5, 0.5, 0.5)[offset]
        return self.create_object(
            object_type,
            position=(x, y, 4.5),
            scale=0.42,
        )

    def reset_scene(self) -> None:
        self.objects = []
        self.selected_id = None
        self._next_id = 1
        self._next_type = 0
        if hasattr(self, "particles"):
            self.particles.reset()
        self.create_object("Cube", (-0.95, -0.1, 4.0), 0.48)
        self.create_object("Sphere", (0.85, -0.25, 4.4), 0.53)
        self.create_object("Pyramid", (-0.1, 0.85, 4.3), 0.44)
        self.create_object("Torus", (0.05, -0.95, 4.8), 0.48)
        self.select_object(self.objects[0].object_id)

    def select_object(self, object_id: str | None) -> VirtualObject | None:
        if object_id is not None and not any(
            obj.object_id == object_id for obj in self.objects
        ):
            return None
        self.selected_id = object_id
        for obj in self.objects:
            obj.selected = obj.object_id == object_id
        return self.selected

    @property
    def selected(self) -> VirtualObject | None:
        return next(
            (obj for obj in self.objects if obj.object_id == self.selected_id),
            None,
        )

    def cycle_selection(self, step: int = 1) -> VirtualObject | None:
        if not self.objects:
            self.selected_id = None
            return None
        current = next(
            (i for i, obj in enumerate(self.objects) if obj.object_id == self.selected_id),
            -1,
        )
        selected = self.objects[(current + step) % len(self.objects)]
        return self.select_object(selected.object_id)

    def remove_selected(self) -> VirtualObject | None:
        selected = self.selected
        if selected is None:
            return None
        self.objects.remove(selected)
        if self.objects:
            self.select_object(self.objects[0].object_id)
        else:
            self.select_object(None)
        return selected

    def reset_selected(self) -> None:
        selected = self.selected
        if selected is None:
            return
        initial = next(
            (
                (kind, position, scale)
                for kind, position, scale in (
                    ("Cube", (-0.95, -0.1, 4.0), 0.48),
                    ("Sphere", (0.85, -0.25, 4.4), 0.53),
                    ("Pyramid", (-0.1, 0.85, 4.3), 0.44),
                    ("Torus", (0.05, -0.95, 4.8), 0.48),
                )
                if kind == selected.object_type
            ),
            None,
        )
        selected.position[:] = initial[1] if initial else (0.0, 0.0, 4.0)
        selected.rotation[:] = 0
        selected.scale = initial[2] if initial else 0.5
        selected.velocity[:] = 0
        selected.angular_velocity[:] = 0

    def hit_test(self, point: tuple[float, float]) -> VirtualObject | None:
        nearest: tuple[float, VirtualObject] | None = None
        for obj in self.objects:
            camera_vertices = transform_vertices(obj)
            projected, valid = self.camera.project(camera_vertices)
            for face in obj.mesh.faces:
                if not valid[face].all():
                    continue
                triangle = projected[face]
                depth = _triangle_depth(point, triangle, camera_vertices[face, 2])
                if depth is not None and (nearest is None or depth < nearest[0]):
                    nearest = (depth, obj)
        if nearest is None:
            return None
        return nearest[1]

    def advance(self, delta_time: float) -> None:
        dt = min(max(float(delta_time), 0.0), 0.05)
        if dt == 0:
            return
        if self.slow_motion_remaining > 0:
            self.slow_motion_remaining = max(
                0.0, self.slow_motion_remaining - dt
            )
            if self.slow_motion_remaining == 0:
                self.slow_motion_factor = 1.0
        dt *= self.slow_motion_factor
        self._physics_accumulator += dt
        while self._physics_accumulator >= self.physics.fixed_timestep:
            self._step_physics(self.physics.fixed_timestep)
            self._physics_accumulator -= self.physics.fixed_timestep
        self.particles.advance(min(delta_time, 0.05))
        self.update_game_mode(min(delta_time, 0.05))

    def _step_physics(self, dt: float) -> None:
        for obj in self.objects:
            if obj.destroyed or obj.frozen or obj.interaction_state.startswith("grab"):
                continue
            obj.velocity[1] += self.physics.gravity * dt
            obj.position += obj.velocity * dt
            obj.rotation += obj.angular_velocity * dt
            obj.velocity[0] *= math.exp(-0.35 * dt)
            obj.velocity[2] *= math.exp(-0.35 * dt)
            obj.velocity *= self.physics.linear_damping
            obj.angular_velocity *= math.exp(-3.5 * dt)
            speed = float(np.linalg.norm(obj.velocity))
            if speed > self.physics.maximum_speed:
                obj.velocity *= self.physics.maximum_speed / speed

            radius = obj.scale * (0.9 if obj.object_type == "Sphere" else 0.82)
            if obj.position[1] - radius <= self.physics.ground_y:
                obj.position[1] = self.physics.ground_y + radius
                if obj.velocity[1] < 0:
                    obj.velocity[1] = -obj.velocity[1] * obj.restitution
                    obj.velocity[0] *= self.physics.friction
                    obj.velocity[2] *= self.physics.friction
                    obj.angular_velocity += np.asarray(
                        (
                            obj.velocity[2] * 0.18,
                            obj.velocity[0] * 0.18,
                            obj.velocity[0] * 0.12,
                        ),
                        dtype=np.float32,
                    )
                    if abs(obj.velocity[1]) < 0.12:
                        obj.velocity[1] = 0

            obj.position[0] = np.clip(
                obj.position[0],
                -self.physics.world_x,
                self.physics.world_x,
            )
            obj.position[1] = np.clip(obj.position[1], self.physics.ground_y, 1.8)
            obj.position[2] = np.clip(
                obj.position[2],
                self.physics.world_z[0],
                self.physics.world_z[1],
            )
            if np.linalg.norm(obj.velocity) < 0.025:
                obj.velocity[:] = 0
            if np.linalg.norm(obj.angular_velocity) < 0.025:
                obj.angular_velocity[:] = 0
        self._resolve_object_collisions()

    def _radius(self, obj: VirtualObject) -> float:
        return obj.scale * (0.92 if obj.object_type == "Sphere" else 0.78)

    def _resolve_object_collisions(self) -> None:
        for index, first in enumerate(self.objects):
            if first.destroyed or first.frozen:
                continue
            for second in self.objects[index + 1:]:
                if second.destroyed or second.frozen:
                    continue
                delta = second.position - first.position
                distance = float(np.linalg.norm(delta))
                minimum = self._radius(first) + self._radius(second)
                if distance >= minimum:
                    continue
                if distance < 1e-5:
                    normal = np.asarray((0.0, 1.0, 0.0), dtype=np.float32)
                    distance = 0.0
                else:
                    normal = delta / distance
                overlap = minimum - distance
                total_mass = first.mass + second.mass
                first_share = second.mass / total_mass
                second_share = first.mass / total_mass
                first.position -= normal * overlap * first_share
                second.position += normal * overlap * second_share

                relative_velocity = second.velocity - first.velocity
                separating = float(np.dot(relative_velocity, normal))
                if separating < 0:
                    restitution = min(first.restitution, second.restitution)
                    impulse = -(1.0 + restitution) * separating / (
                        1.0 / first.mass + 1.0 / second.mass
                    )
                    first.velocity -= impulse / first.mass * normal
                    second.velocity += impulse / second.mass * normal
                    tangent = second.velocity - first.velocity
                    tangent -= np.dot(tangent, normal) * normal
                    tangent_length = float(np.linalg.norm(tangent))
                    if tangent_length > 1e-5:
                        spin = np.clip(
                            tangent_length * 0.12,
                            -2.0,
                            2.0,
                        )
                        first.angular_velocity += normal * spin
                        second.angular_velocity -= normal * spin

    def apply_impulse(
        self,
        object_id: str | None,
        impulse: Sequence[float],
    ) -> bool:
        obj = self.selected if object_id is None else next(
            (item for item in self.objects if item.object_id == object_id),
            None,
        )
        if obj is None or obj.frozen or obj.destroyed:
            return False
        force = np.asarray(impulse, dtype=np.float32)
        obj.velocity += force / obj.mass
        speed = float(np.linalg.norm(obj.velocity))
        if speed > self.physics.maximum_speed:
            obj.velocity *= self.physics.maximum_speed / speed
        obj.angular_velocity += (
            np.asarray((force[1], force[2], force[0]), dtype=np.float32)
            * (0.12 / obj.mass)
        )
        return True

    def shockwave(
        self,
        position: Sequence[float] | None = None,
        radius: float = 3.5,
        strength: float = 5.0,
    ) -> int:
        origin = np.asarray(
            position if position is not None else (
                self.selected.position if self.selected is not None
                else (0.0, 0.0, 4.0)
            ),
            dtype=np.float32,
        )
        affected = 0
        for obj in self.objects:
            if obj.destroyed or obj.frozen:
                continue
            delta = obj.position - origin
            distance = float(np.linalg.norm(delta))
            if distance <= radius:
                if distance < 0.08:
                    delta = np.asarray((0.0, 1.0, 0.1), dtype=np.float32)
                    distance = float(np.linalg.norm(delta))
                impulse = delta / distance * strength * (1.0 - distance / radius)
                obj.velocity += impulse / obj.mass
                affected += 1
        self.particles.add_ring(origin, (90, 225, 255), 0.12, 0.6)
        self.game.feedback = f"Shockwave  |  {affected} affected"
        return affected

    def explosion(
        self,
        position: Sequence[float] | None = None,
        radius: float = 2.6,
        strength: float = 7.5,
        destroy: bool = False,
    ) -> int:
        origin = np.asarray(
            position if position is not None else (
                self.selected.position if self.selected is not None
                else (0.0, 0.0, 4.0)
            ),
            dtype=np.float32,
        )
        affected = 0
        for obj in list(self.objects):
            if obj.destroyed:
                continue
            delta = obj.position - origin
            distance = float(np.linalg.norm(delta))
            if distance <= radius:
                if obj.frozen:
                    obj.frozen = False
                if distance < 0.08:
                    delta = np.asarray((0.0, 1.0, 0.1), dtype=np.float32)
                    distance = float(np.linalg.norm(delta))
                impulse = delta / distance * strength * (1.0 - distance / radius)
                obj.velocity += impulse / obj.mass
                obj.angular_velocity += np.asarray(
                    (impulse[2], impulse[0], impulse[1]),
                    dtype=np.float32,
                ) * 0.35
                affected += 1
                if destroy:
                    self.destroy_object(obj.object_id)
        self.particles.burst(origin, (255, 175, 55), 42, 4.2)
        self.particles.add_ring(origin, (255, 110, 55), 0.15, 0.72)
        self.game.feedback = f"Explosion  |  {affected} scattered"
        if destroy:
            self.game.score += affected
        return affected

    def freeze_selected(self, duration: float = 4.0) -> bool:
        obj = self.selected
        if obj is None:
            return False
        obj.frozen = not obj.frozen
        obj.interaction_state = "frozen" if obj.frozen else "idle"
        if obj.frozen:
            obj.velocity[:] = 0
            obj.angular_velocity[:] = 0
            self.particles.burst(obj.position, (100, 220, 255), 14, 0.8)
            self.game.feedback = "Freeze activated"
        else:
            self.game.feedback = "Freeze released"
        return obj.frozen

    def freeze_all(self, duration: float = 4.0) -> int:
        count = 0
        for obj in self.objects:
            if not obj.destroyed:
                obj.frozen = True
                obj.velocity[:] = 0
                obj.angular_velocity[:] = 0
                count += 1
        self.game.feedback = f"Freeze  |  {count} objects"
        return count

    def magnet(
        self,
        position: Sequence[float] | None = None,
        radius: float = 3.0,
        strength: float = 10.0,
    ) -> int:
        origin = np.asarray(
            position if position is not None else (
                self.selected.position if self.selected is not None
                else (0.0, 0.0, 4.0)
            ),
            dtype=np.float32,
        )
        affected = 0
        for obj in self.objects:
            if obj.destroyed or obj.frozen:
                continue
            delta = origin - obj.position
            distance = float(np.linalg.norm(delta))
            if distance > 1e-5 and distance <= radius:
                force = delta / distance * strength * (1.0 - distance / radius)
                obj.velocity += force * 0.016 / obj.mass
                affected += 1
                if affected <= 6:
                    self.particles.trail(obj.position, (140, 180, 255))
        self.game.feedback = f"Magnet  |  {affected} attracted"
        return affected

    def set_slow_motion(self, duration: float = 4.0, factor: float = 0.25) -> None:
        self.slow_motion_factor = float(np.clip(factor, 0.05, 1.0))
        self.slow_motion_remaining = max(0.0, duration)
        self.game.feedback = "Slow Motion"

    def set_power(self, power: PowerType | str) -> PowerType:
        if not isinstance(power, PowerType):
            power = PowerType(power)
        self.game.power = power
        self.game.feedback = f"{power.value} selected"
        return power

    def cycle_power(self, step: int = 1) -> PowerType:
        powers = list(PowerType)
        index = powers.index(self.game.power)
        power = powers[(index + step) % len(powers)]
        return self.set_power(power)

    def set_mode(self, mode: GameMode | str) -> GameState:
        if not isinstance(mode, GameMode):
            mode = GameMode(mode)
        self.game.mode = mode
        self.game.score = 0
        self.game.missed = 0
        self.game.survival_time = 0.0
        self.game.feedback = f"{mode.value} ready"
        self.reset_challenge()
        return self.game

    def cycle_mode(self, step: int = 1) -> GameMode:
        modes = list(GameMode)
        index = modes.index(self.game.mode)
        mode = modes[(index + step) % len(modes)]
        self.set_mode(mode)
        return mode

    def reset_challenge(self) -> None:
        self._mode_spawn_timer = 0.0
        self.game.score = 0
        self.game.missed = 0
        self.game.survival_time = 0.0
        if self.game.mode == GameMode.FREE_PLAY:
            self.reset_scene()
        elif self.game.mode == GameMode.TARGET_SMASH:
            self.reset_scene()
            for index, obj in enumerate(self.objects):
                obj.color = (255, 95, 95)
                obj.position[:] = (
                    (-1.2 + index * 0.75),
                    0.55,
                    4.2 + (index % 2) * 0.4,
                )
            self.game.targets_remaining = len(self.objects)
        elif self.game.mode == GameMode.CATCH_OBJECTS:
            self.reset_scene()
            self.game.score = 0
        elif self.game.mode == GameMode.CHAOS_SURVIVAL:
            self.reset_scene()
            self.game.score = 0

    def destroy_object(self, object_id: str | None = None) -> bool:
        obj = self.selected if object_id is None else next(
            (item for item in self.objects if item.object_id == object_id),
            None,
        )
        if obj is None:
            return False
        position = obj.position.copy()
        color = obj.color
        self.particles.burst(position, color, 26, 3.2)
        obj.destroyed = True
        self.objects.remove(obj)
        if self.objects:
            self.select_object(self.objects[0].object_id)
        else:
            self.select_object(None)
        self.game.targets_remaining = max(0, self.game.targets_remaining - 1)
        self.game.score += 1
        self.game.feedback = "Object destroyed"
        return True

    def remove_object(self, object_id: str | None = None) -> bool:
        obj = self.selected if object_id is None else next(
            (item for item in self.objects if item.object_id == object_id),
            None,
        )
        if obj is None:
            return False
        self.objects.remove(obj)
        if self.objects:
            self.select_object(self.objects[0].object_id)
        else:
            self.select_object(None)
        return True

    def reset_world(self) -> None:
        self.reset_scene()

    def spawn_object(
        self,
        object_type: str,
        position: Sequence[float] = (0.0, 0.0, 4.0),
        scale: float = 0.45,
    ) -> VirtualObject:
        obj = self.create_object(object_type, position, scale)
        self.select_object(obj.object_id)
        return obj

    def freeze_object(self, object_id: str | None = None) -> bool:
        obj = self.selected if object_id is None else next(
            (item for item in self.objects if item.object_id == object_id),
            None,
        )
        if obj is None:
            return False
        obj.frozen = True
        obj.velocity[:] = 0
        obj.angular_velocity[:] = 0
        return True

    def unfreeze_object(self, object_id: str | None = None) -> bool:
        obj = self.selected if object_id is None else next(
            (item for item in self.objects if item.object_id == object_id),
            None,
        )
        if obj is None:
            return False
        obj.frozen = False
        return True

    def update_game_mode(self, delta_time: float) -> None:
        if self.game.mode == GameMode.FREE_PLAY:
            return
        self._mode_spawn_timer += delta_time
        if self.game.mode == GameMode.CHAOS_SURVIVAL:
            self.game.survival_time += delta_time
            interval = max(0.7, 2.2 - self.game.survival_time * 0.015)
            if self._mode_spawn_timer >= interval:
                self._mode_spawn_timer = 0.0
                if len(self.objects) < self.maximum_objects:
                    obj = self.create_next_object()
                    obj.position[:] = (
                        float(np.random.uniform(-1.8, 1.8)),
                        float(np.random.uniform(0.6, 1.5)),
                        float(np.random.uniform(3.5, 5.5)),
                    )
                    obj.velocity[:] = (
                        float(np.random.uniform(-0.8, 0.8)),
                        float(np.random.uniform(-1.2, 0.2)),
                        0.0,
                    )
                self.game.score = int(self.game.survival_time * 10)
        elif self.game.mode == GameMode.CATCH_OBJECTS:
            if self._mode_spawn_timer >= 1.35:
                self._mode_spawn_timer = 0.0
                if len(self.objects) < self.maximum_objects:
                    obj = self.create_next_object()
                    obj.position[:] = (
                        float(np.random.uniform(-1.7, 1.7)),
                        1.45,
                        float(np.random.uniform(3.5, 5.5)),
                    )
                    obj.velocity[:] = 0
            caught = []
            for obj in list(self.objects):
                if obj.position[1] < self.physics.ground_y - 0.45:
                    caught.append(obj)
            for obj in caught:
                self.game.missed += 1
                self.particles.burst(obj.position, (255, 80, 80), 10, 1.5)
                self.objects.remove(obj)

    def render(self, image: np.ndarray) -> np.ndarray:
        if image.shape[1] != self.camera.width or image.shape[0] != self.camera.height:
            raise ValueError(
                f"Expected a {self.camera.width}x{self.camera.height} image, "
                f"got {image.shape[1]}x{image.shape[0]}."
            )

        # Dark neon floor grid; it is deliberately projected as a few simple lines.
        floor_points = []
        for x in np.arange(-2.2, 2.21, 0.55):
            floor_points.append(
                (np.asarray((x, self.physics.ground_y - 0.03, 1.8)),
                 np.asarray((x, self.physics.ground_y - 0.03, 7.0)))
            )
        for z in np.arange(1.8, 7.01, 0.55):
            floor_points.append(
                (np.asarray((-2.2, self.physics.ground_y - 0.03, z)),
                 np.asarray((2.2, self.physics.ground_y - 0.03, z)))
            )
        overlay = image
        for first, second in floor_points:
            projected, valid = self.camera.project(
                np.asarray((first, second), dtype=np.float32)
            )
            if valid.all():
                cv2.line(
                    overlay,
                    tuple(np.rint(projected[0]).astype(int)),
                    tuple(np.rint(projected[1]).astype(int)),
                    (35, 85, 105),
                    1,
                    cv2.LINE_AA,
                )

        draw_faces = []
        edge_segments: dict[str, set[tuple[int, int]]] = {}
        camera_vertices_by_id = {}
        projected_by_id = {}
        valid_by_id = {}

        for obj in self.objects:
            camera_vertices = transform_vertices(obj)
            projected, valid = self.camera.project(camera_vertices)
            camera_vertices_by_id[obj.object_id] = camera_vertices
            projected_by_id[obj.object_id] = projected
            valid_by_id[obj.object_id] = valid
            for face in obj.mesh.faces:
                if not valid[face].all():
                    continue
                triangle = projected[face]
                if abs(_signed_area(triangle)) < 0.5:
                    continue
                if np.any(np.abs(triangle) > self.camera.max_screen_extent):
                    continue
                draw_faces.append(
                    (
                        float(camera_vertices[face, 2].mean()),
                        obj,
                        face,
                    )
                )
                for start, end in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
                    edge_segments.setdefault(obj.object_id, set()).add(
                        (min(int(start), int(end)), max(int(start), int(end)))
                    )

        light = np.asarray((-0.45, -0.6, -0.66), dtype=np.float32)
        light /= np.linalg.norm(light)
        for _, obj, face in sorted(draw_faces, key=lambda item: item[0], reverse=True):
            camera_vertices = camera_vertices_by_id[obj.object_id]
            projected = projected_by_id[obj.object_id]
            triangle = projected[face]
            normal = np.cross(
                camera_vertices[face[1]] - camera_vertices[face[0]],
                camera_vertices[face[2]] - camera_vertices[face[0]],
            )
            normal_length = float(np.linalg.norm(normal))
            if normal_length < 1e-8:
                continue
            normal /= normal_length
            intensity = 0.28 + 0.72 * abs(float(np.dot(normal, light)))
            color = np.asarray(obj.color, dtype=np.float32) * intensity
            if obj.selected:
                color = color * 0.78 + np.asarray((45, 245, 255), dtype=np.float32) * 0.22
            points = np.rint(triangle).astype(np.int32)
            cv2.fillConvexPoly(
                image,
                points,
                tuple(int(channel) for channel in np.clip(color, 0, 255)),
                lineType=cv2.LINE_AA,
            )

        for obj in self.objects:
            vertices = projected_by_id.get(obj.object_id)
            valid = valid_by_id.get(obj.object_id)
            if vertices is None or valid is None:
                continue
            if obj.frozen:
                color = (255, 220, 90)
            else:
                color = (40, 250, 255) if obj.selected else (25, 35, 45)
            thickness = 2 if obj.selected else 1
            for start, end in edge_segments.get(obj.object_id, ()):
                if not valid[start] or not valid[end]:
                    continue
                cv2.line(
                    image,
                    tuple(np.rint(vertices[start]).astype(int)),
                    tuple(np.rint(vertices[end]).astype(int)),
                    color,
                    thickness,
                    cv2.LINE_AA,
                )
        for particle in self.particles.particles:
            projected, valid = self.camera.project(
                particle.position.reshape(1, 3)
            )
            if valid[0]:
                center = tuple(np.rint(projected[0]).astype(int))
                radius = max(1, int(particle.size))
                alpha = particle.alpha
                color = tuple(
                    int(channel * alpha)
                    for channel in particle.color
                )
                cv2.circle(image, center, radius, color, -1, cv2.LINE_AA)
        for ring in self.particles.rings:
            projected, valid = self.camera.project(
                ring["position"].reshape(1, 3)
            )
            if valid[0]:
                center = tuple(np.rint(projected[0]).astype(int))
                radius = max(4, int(ring["radius"] * 45))
                alpha = max(0.0, ring["lifetime"] / ring["initial_lifetime"])
                color = tuple(
                    int(channel * alpha)
                    for channel in ring["color"]
                )
                cv2.circle(image, center, radius, color, 2, cv2.LINE_AA)
        return image


def _signed_area(triangle: np.ndarray) -> float:
    return float(
        (triangle[1, 0] - triangle[0, 0]) * (triangle[2, 1] - triangle[0, 1])
        - (triangle[1, 1] - triangle[0, 1]) * (triangle[2, 0] - triangle[0, 0])
    )


def _triangle_depth(
    point: tuple[float, float],
    triangle: np.ndarray,
    depths: np.ndarray,
) -> float | None:
    area = _signed_area(triangle)
    if abs(area) < 1e-8:
        return None
    p = np.asarray(point, dtype=np.float32)
    w0 = _signed_area(np.asarray((triangle[1], triangle[2], p))) / area
    w1 = _signed_area(np.asarray((triangle[2], triangle[0], p))) / area
    w2 = 1.0 - w0 - w1
    if min(w0, w1, w2) < -1e-5:
        return None
    depth = float(w0 * depths[0] + w1 * depths[1] + w2 * depths[2])
    return depth if math.isfinite(depth) else None


class ManipulationState(str, Enum):
    IDLE = "IDLE"
    HOVERING = "HOVERING"
    SINGLE_HAND_GRAB = "SINGLE_HAND_GRAB"
    TWO_HAND_TRANSFORM = "TWO_HAND_TRANSFORM"
    RELEASED_WITH_MOMENTUM = "RELEASED_WITH_MOMENTUM"


@dataclass(frozen=True, slots=True)
class PinchEvent:
    active: bool
    started: bool = False
    released: bool = False


class HandPinchDetector:
    def __init__(
        self,
        activate_threshold: float = 0.34,
        release_threshold: float = 0.52,
        confirm_frames: int = 2,
        smoothing: float = 0.45,
    ):
        if not 0 < activate_threshold < release_threshold:
            raise ValueError("Pinch activation must be below its release threshold.")
        if confirm_frames < 1 or not 0 < smoothing <= 1:
            raise ValueError("Pinch confirmation and smoothing must be positive.")
        self.activate_threshold = activate_threshold
        self.release_threshold = release_threshold
        self.confirm_frames = confirm_frames
        self.smoothing = smoothing
        self.active = False
        self.filtered_ratio: float | None = None
        self._activate_count = 0
        self._release_count = 0

    def update(
        self,
        landmarks: Sequence[Any],
        world_landmarks: Sequence[Any] | None = None,
    ) -> PinchEvent:
        if len(landmarks) <= 9:
            return PinchEvent(active=self.active)
        if world_landmarks is not None and len(world_landmarks) > 9:
            wrist = world_landmarks[0]
            palm = world_landmarks[9]
            thumb, index = world_landmarks[4], world_landmarks[8]
            palm_size = math.sqrt(
                (palm.x - wrist.x) ** 2
                + (palm.y - wrist.y) ** 2
                + (palm.z - wrist.z) ** 2
            )
            pinch_distance = math.sqrt(
                (thumb.x - index.x) ** 2
                + (thumb.y - index.y) ** 2
                + (thumb.z - index.z) ** 2
            )
        else:
            wrist = landmarks[0]
            palm = landmarks[9]
            thumb, index = landmarks[4], landmarks[8]
            palm_size = math.hypot(palm.x - wrist.x, palm.y - wrist.y)
            pinch_distance = math.hypot(thumb.x - index.x, thumb.y - index.y)
        if not math.isfinite(palm_size) or palm_size < 1e-6:
            return PinchEvent(active=self.active)
        ratio = pinch_distance / palm_size
        if not math.isfinite(ratio):
            return PinchEvent(active=self.active)
        if self.filtered_ratio is None:
            self.filtered_ratio = ratio
        else:
            self.filtered_ratio += self.smoothing * (ratio - self.filtered_ratio)

        if self.active:
            if self.filtered_ratio >= self.release_threshold:
                self._release_count += 1
                if self._release_count >= self.confirm_frames:
                    self.active = False
                    self._release_count = 0
                    return PinchEvent(active=False, released=True)
            else:
                self._release_count = 0
            return PinchEvent(active=True)

        if self.filtered_ratio <= self.activate_threshold:
            self._activate_count += 1
            if self._activate_count >= self.confirm_frames:
                self.active = True
                self._activate_count = 0
                return PinchEvent(active=True, started=True)
        else:
            self._activate_count = 0
        return PinchEvent(active=False)

    def reset(self) -> None:
        self.active = False
        self.filtered_ratio = None
        self._activate_count = 0
        self._release_count = 0


@dataclass(slots=True)
class _HandSample:
    hand: Any
    point: tuple[float, float]
    missing_frames: int = 0


@dataclass(slots=True)
class _SingleGrab:
    side: str
    offset: np.ndarray
    start_rotation: np.ndarray
    palm_angle: float
    palm_tilt: tuple[float, float]


@dataclass(slots=True)
class _TwoHandGrab:
    sides: tuple[str, str]
    midpoint_world: np.ndarray
    distance: float
    angle: float
    position: np.ndarray
    rotation: np.ndarray
    scale: float
    palm_tilt: tuple[float, float]


@dataclass(frozen=True, slots=True)
class InteractionConfig:
    pinch_activate: float = 0.34
    pinch_release: float = 0.52
    pinch_confirm_frames: int = 2
    pinch_smoothing: float = 0.45
    hand_loss_grace_frames: int = 4
    move_smoothing: float = 0.62
    rotation_sensitivity: float = 0.65
    minimum_scale: float = 0.18
    maximum_scale: float = 1.2
    maximum_throw_speed: float = 2.2


class ObjectInteraction:
    """CPU-side gesture state machine; independent of camera capture and UI."""

    def __init__(
        self,
        scene: Scene,
        config: InteractionConfig | None = None,
        clock=time.monotonic,
    ):
        self.scene = scene
        self.camera = scene.camera
        self.config = config or InteractionConfig()
        self.clock = clock
        self.state = ManipulationState.IDLE
        self.paused = False
        self._pinchers: dict[str, HandPinchDetector] = {}
        self._samples: dict[str, _HandSample] = {}
        self._single: _SingleGrab | None = None
        self._two_hand: _TwoHandGrab | None = None
        self._motion_history: deque[tuple[float, np.ndarray]] = deque(maxlen=6)
        self._last_interaction_time = self.clock()
        self._hovered_id: str | None = None
        self._gesture_cooldown: float = 0.0
        self._open_palm_side: str | None = None

    @property
    def hovered_object(self) -> VirtualObject | None:
        return next(
            (obj for obj in self.scene.objects if obj.object_id == self._hovered_id),
            None,
        )

    def set_paused(self, paused: bool) -> None:
        if self.paused == paused:
            return
        self.paused = paused
        if paused:
            self._release_grab(with_momentum=False)
            self._samples.clear()
            for detector in self._pinchers.values():
                detector.reset()
            self.state = ManipulationState.IDLE

    def cancel(self) -> None:
        self._release_grab(with_momentum=False)
        self._samples.clear()
        for detector in self._pinchers.values():
            detector.reset()
        self._hovered_id = None

    def update(
        self,
        hands: Sequence[Any],
        delta_time: float,
        now: float | None = None,
    ) -> ManipulationState:
        timestamp = self.clock() if now is None else now
        dt = min(max(float(delta_time), 0.0), 0.05)
        self.scene.advance(dt)
        if self.paused:
            self.state = ManipulationState.IDLE
            return self.state
        self._gesture_cooldown = max(0.0, self._gesture_cooldown - dt)

        seen: set[str] = set()
        started: set[str] = set()
        released: set[str] = set()
        current_hands: dict[str, Any] = {}
        for hand in hands:
            side = hand.side
            if side == "Unknown":
                continue
            seen.add(side)
            current_hands[side] = hand
            detector = self._pinchers.setdefault(
                side,
                HandPinchDetector(
                    self.config.pinch_activate,
                    self.config.pinch_release,
                    self.config.pinch_confirm_frames,
                    self.config.pinch_smoothing,
                ),
            )
            event = detector.update(
                hand.landmarks,
                getattr(hand, "world_landmarks", None),
            )
            if event.started:
                started.add(side)
            if event.released:
                released.add(side)
            if event.active:
                self._samples[side] = _HandSample(
                    hand=hand,
                    point=self._pinch_point(hand, side),
                )
            elif side in self._samples:
                self._samples.pop(side, None)

        for side in tuple(self._samples):
            if side in seen:
                continue
            sample = self._samples[side]
            sample.missing_frames += 1
            if sample.missing_frames > self.config.hand_loss_grace_frames:
                self._samples.pop(side, None)
                self._pinchers.pop(side, None)
                released.add(side)

        if self._gesture_cooldown <= 0:
            for side, hand in current_hands.items():
                gesture = getattr(hand, "gesture", "")
                point = self._pinch_point(hand, side)
                world = self.camera.screen_to_world(
                    point,
                    float(self.scene.selected.position[2])
                    if self.scene.selected is not None
                    else 4.0,
                )
                if gesture == "Closed Fist":
                    selected = self.scene.hit_test(point)
                    if selected is not None:
                        self.scene.select_object(selected.object_id)
                        self.scene.destroy_object(selected.object_id)
                        self._gesture_cooldown = 0.8
                        break
                elif gesture == "Open Palm":
                    affected = 0
                    for obj in self.scene.objects:
                        distance = float(np.linalg.norm(obj.position - world))
                        if distance < 2.2 and not obj.frozen:
                            direction = obj.position - world
                            length = float(np.linalg.norm(direction))
                            if length > 1e-5:
                                obj.velocity += (
                                    direction / length * 1.2 * (1.0 - distance / 2.2)
                                    / obj.mass
                                )
                                affected += 1
                    if affected:
                        self.scene.game.feedback = f"Palm push  |  {affected} objects"
                        self._gesture_cooldown = 0.18

        if self.state == ManipulationState.SINGLE_HAND_GRAB:
            if self._single and self._single.side in released:
                self._transition_to_remaining_hand(timestamp)
            elif len(self._samples) >= 2:
                samples = list(self._samples.values())[:2]
                self._begin_two_hand(samples[0], samples[1])
        elif self.state == ManipulationState.TWO_HAND_TRANSFORM:
            if self._two_hand:
                remaining = [
                    side for side in self._two_hand.sides if side in self._samples
                ]
                if len(remaining) < 2:
                    self._transition_to_remaining_hand(timestamp)

        if self.state in (
            ManipulationState.SINGLE_HAND_GRAB,
            ManipulationState.TWO_HAND_TRANSFORM,
        ):
            self._update_active_grab(timestamp)
            return self.state

        if not self.scene.objects:
            self._hovered_id = None
            self.state = ManipulationState.IDLE
            return self.state

        hover_point = self._hover_point(current_hands)
        hovered = self.scene.hit_test(hover_point) if hover_point is not None else None
        self._hovered_id = hovered.object_id if hovered else None
        if started:
            candidates = [self._samples[side] for side in started if side in self._samples]
            if len(candidates) >= 2:
                midpoint = self._midpoint(candidates[0].point, candidates[1].point)
                selected = self.scene.hit_test(midpoint)
            elif candidates:
                selected = self.scene.hit_test(candidates[0].point)
            else:
                selected = None
            if selected is not None:
                self.scene.select_object(selected.object_id)
                self._begin_grab(timestamp)
                self._update_active_grab(timestamp)
                return self.state

        if hovered is not None and self.state != ManipulationState.RELEASED_WITH_MOMENTUM:
            self.scene.select_object(hovered.object_id)
            self.state = ManipulationState.HOVERING
        elif self.state != ManipulationState.RELEASED_WITH_MOMENTUM:
            self.state = ManipulationState.IDLE
        if self.state == ManipulationState.RELEASED_WITH_MOMENTUM:
            selected = self.scene.selected
            if selected is None or np.linalg.norm(selected.velocity) < 0.025:
                self.state = ManipulationState.HOVERING if hovered else ManipulationState.IDLE
        return self.state

    def _begin_grab(self, timestamp: float) -> None:
        selected = self.scene.selected
        if selected is None or not self._samples:
            return
        if self.scene.game.mode == GameMode.CATCH_OBJECTS:
            self.scene.game.score += 1
            self.scene.game.feedback = "Caught!"
        samples = list(self._samples.values())
        if len(samples) >= 2:
            self._begin_two_hand(samples[0], samples[1])
        else:
            self._begin_single(samples[0], timestamp)
        selected.velocity[:] = 0
        selected.angular_velocity[:] = 0

    def _begin_single(self, sample: _HandSample, timestamp: float) -> None:
        selected = self.scene.selected
        if selected is None:
            return
        selected.interaction_state = "grab_single"
        world_point = self.camera.screen_to_world(sample.point, float(selected.position[2]))
        selected.position[:] = _clamp_position(selected.position, self.camera)
        self._single = _SingleGrab(
            sample.hand.side,
            selected.position[:2].copy() - world_point[:2],
            selected.rotation.copy(),
            self._palm_angle(sample.hand),
            self._palm_tilt(sample.hand),
        )
        self._two_hand = None
        self._motion_history.clear()
        self._motion_history.append((timestamp, selected.position.copy()))
        self.state = ManipulationState.SINGLE_HAND_GRAB

    def _begin_two_hand(self, first: _HandSample, second: _HandSample) -> None:
        selected = self.scene.selected
        if selected is None:
            return
        selected.interaction_state = "grab_two"
        midpoint = self._midpoint(first.point, second.point)
        distance = max(self._distance(first.point, second.point), 1e-5)
        midpoint_world = self.camera.screen_to_world(
            midpoint,
            float(selected.position[2]),
        )
        self._two_hand = _TwoHandGrab(
            (first.hand.side, second.hand.side),
            midpoint_world,
            distance,
            self._angle(first.point, second.point),
            selected.position.copy(),
            selected.rotation.copy(),
            selected.scale,
            self._average_tilt(first.hand, second.hand),
        )
        self._single = None
        self._motion_history.clear()
        self.state = ManipulationState.TWO_HAND_TRANSFORM

    def _update_active_grab(self, timestamp: float) -> None:
        selected = self.scene.selected
        if selected is None:
            self._clear_grab()
            self.state = ManipulationState.IDLE
            return
        if self.state == ManipulationState.SINGLE_HAND_GRAB and self._single:
            sample = self._samples.get(self._single.side)
            if sample is None or sample.missing_frames:
                return
            world_point = self.camera.screen_to_world(
                sample.point,
                float(self._single.start_rotation[0] * 0 + selected.position[2]),
            )
            target = selected.position.copy()
            target[:2] = world_point[:2] + self._single.offset
            target = _clamp_position(target, self.camera)
            selected.position += self.config.move_smoothing * (target - selected.position)
            selected.rotation[:] = self._single.start_rotation
            palm_angle = self._palm_angle(sample.hand)
            angle_delta = _wrapped_angle(palm_angle - self._single.palm_angle)
            selected.rotation[2] += angle_delta * self.config.rotation_sensitivity
            tilt = self._palm_tilt(sample.hand)
            selected.rotation[0] += (
                tilt[0] - self._single.palm_tilt[0]
            ) * self.config.rotation_sensitivity
            selected.rotation[1] += (
                tilt[1] - self._single.palm_tilt[1]
            ) * self.config.rotation_sensitivity
            selected.velocity[:] = 0
            selected.angular_velocity[:] = 0
            self._record_motion(timestamp, selected.position)
        elif self.state == ManipulationState.TWO_HAND_TRANSFORM and self._two_hand:
            first = self._samples.get(self._two_hand.sides[0])
            second = self._samples.get(self._two_hand.sides[1])
            if first is None or second is None:
                return
            if first.missing_frames or second.missing_frames:
                return
            self._apply_two_hand_transform(selected, first, second)
            self._record_motion(timestamp, selected.position)

    def _apply_two_hand_transform(
        self,
        selected: VirtualObject,
        first: _HandSample,
        second: _HandSample,
    ) -> None:
        baseline = self._two_hand
        if baseline is None:
            return
        midpoint = self._midpoint(first.point, second.point)
        midpoint_world = self.camera.screen_to_world(midpoint, float(baseline.position[2]))
        target = baseline.position + (midpoint_world - baseline.midpoint_world)
        selected.position[:] = _clamp_position(target, self.camera)
        distance = self._distance(first.point, second.point)
        selected.scale = float(
            np.clip(
                baseline.scale * distance / baseline.distance,
                self.config.minimum_scale,
                self.config.maximum_scale,
            )
        )
        selected.rotation[:] = baseline.rotation
        angle_delta = _wrapped_angle(
            self._angle(first.point, second.point) - baseline.angle
        )
        selected.rotation[2] += angle_delta
        tilt = self._average_tilt(first.hand, second.hand)
        selected.rotation[0] += (
            tilt[0] - baseline.palm_tilt[0]
        ) * self.config.rotation_sensitivity
        selected.rotation[1] += (
            tilt[1] - baseline.palm_tilt[1]
        ) * self.config.rotation_sensitivity
        selected.velocity[:] = 0
        selected.angular_velocity[:] = 0

    def _transition_to_remaining_hand(self, timestamp: float) -> None:
        selected = self.scene.selected
        remaining = list(self._samples.values())
        self._single = None
        self._two_hand = None
        if selected is None or not remaining:
            self._release_grab(with_momentum=True)
            return
        self._motion_history.clear()
        self._begin_single(remaining[0], timestamp)

    def _release_grab(self, with_momentum: bool) -> None:
        selected = self.scene.selected
        if selected is not None:
            selected.velocity[:] = self._estimated_velocity() if with_momentum else 0
            selected.velocity[:] = _limit_vector(
                selected.velocity,
                self.config.maximum_throw_speed,
            )
        self._clear_grab()
        if (
            with_momentum
            and selected is not None
            and np.linalg.norm(selected.velocity) > 0.05
        ):
            self.state = ManipulationState.RELEASED_WITH_MOMENTUM
        else:
            self.state = ManipulationState.IDLE

    def _clear_grab(self) -> None:
        selected = self.scene.selected
        if selected is not None and selected.interaction_state.startswith("grab"):
            selected.interaction_state = "idle"
        self._single = None
        self._two_hand = None
        self._motion_history.clear()

    def _estimated_velocity(self) -> np.ndarray:
        if len(self._motion_history) < 2:
            return np.zeros(3, dtype=np.float32)
        start_time, start_position = self._motion_history[0]
        end_time, end_position = self._motion_history[-1]
        elapsed = end_time - start_time
        if elapsed <= 1e-4:
            return np.zeros(3, dtype=np.float32)
        return (end_position - start_position) / elapsed

    def _record_motion(self, timestamp: float, position: np.ndarray) -> None:
        if self._motion_history and timestamp <= self._motion_history[-1][0]:
            return
        self._motion_history.append((timestamp, position.copy()))

    def _pinch_point(self, hand: Any, side: str) -> tuple[float, float]:
        width, height = self.camera.width, self.camera.height
        thumb, index = hand.landmarks[4], hand.landmarks[8]
        return (
            (thumb.x + index.x) * 0.5 * width,
            (thumb.y + index.y) * 0.5 * height,
        )

    def _hover_point(
        self,
        current_hands: dict[str, Any],
    ) -> tuple[float, float] | None:
        if not current_hands:
            return None
        hand = next(iter(current_hands.values()))
        fingertip = hand.landmarks[8]
        return fingertip.x * self.camera.width, fingertip.y * self.camera.height

    @staticmethod
    def _midpoint(
        first: tuple[float, float],
        second: tuple[float, float],
    ) -> tuple[float, float]:
        return (0.5 * (first[0] + second[0]), 0.5 * (first[1] + second[1]))

    @staticmethod
    def _distance(
        first: tuple[float, float],
        second: tuple[float, float],
    ) -> float:
        return math.hypot(second[0] - first[0], second[1] - first[1])

    @staticmethod
    def _angle(
        first: tuple[float, float],
        second: tuple[float, float],
    ) -> float:
        return math.atan2(second[1] - first[1], second[0] - first[0])

    @staticmethod
    def _palm_angle(hand: Any) -> float:
        if len(hand.landmarks) <= 17:
            return 0.0
        index_mcp, pinky_mcp = hand.landmarks[5], hand.landmarks[17]
        return math.atan2(pinky_mcp.y - index_mcp.y, pinky_mcp.x - index_mcp.x)

    @staticmethod
    def _palm_tilt(hand: Any) -> tuple[float, float]:
        world = getattr(hand, "world_landmarks", None)
        if world is None or len(world) <= 17:
            return 0.0, 0.0
        wrist = np.asarray((world[0].x, world[0].y, world[0].z), dtype=np.float32)
        index_mcp = np.asarray(
            (world[5].x, world[5].y, world[5].z), dtype=np.float32
        )
        pinky_mcp = np.asarray(
            (world[17].x, world[17].y, world[17].z), dtype=np.float32
        )
        normal = np.cross(index_mcp - wrist, pinky_mcp - wrist)
        length = float(np.linalg.norm(normal))
        if length < 1e-6:
            return 0.0, 0.0
        normal /= length
        return (
            math.atan2(float(normal[1]), abs(float(normal[2])) + 1e-6),
            math.atan2(float(normal[0]), abs(float(normal[2])) + 1e-6),
        )

    def _average_tilt(self, first: Any, second: Any) -> tuple[float, float]:
        first_tilt = self._palm_tilt(first)
        second_tilt = self._palm_tilt(second)
        return (
            0.5 * (first_tilt[0] + second_tilt[0]),
            0.5 * (first_tilt[1] + second_tilt[1]),
        )


def _wrapped_angle(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _clamp_position(position: np.ndarray, camera: VirtualCamera) -> np.ndarray:
    result = np.asarray(position, dtype=np.float32).copy()
    result[0] = np.clip(result[0], -2.2, 2.2)
    result[1] = np.clip(result[1], -1.8, 1.8)
    result[2] = np.clip(result[2], max(1.5, camera.near_plane + 0.1), 7.0)
    return result


def _limit_vector(vector: np.ndarray, maximum_length: float) -> np.ndarray:
    result = np.asarray(vector, dtype=np.float32).copy()
    length = float(np.linalg.norm(result))
    if length > maximum_length > 0:
        result *= maximum_length / length
    return result

