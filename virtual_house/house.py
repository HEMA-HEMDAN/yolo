from dataclasses import dataclass
import math
from typing import Any, Sequence

from panda3d.core import (
    AmbientLight,
    DirectionalLight,
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    LineSegs,
    PointLight,
    TextNode,
    Vec3,
    WindowProperties,
    loadPrcFileData,
)

from direct.gui.OnscreenText import OnscreenText
from direct.showbase.ShowBase import ShowBase

from .interaction import HandMapper, MappedHand
from .audio import AudioManager
from .creatures import CreatureBrain
from .gameplay import HouseGameState
from .player import (
    PlayerCollider,
    PlayerConfig,
    apply_mouse_look,
    movement_delta,
    resolve_movement,
)


@dataclass(slots=True)
class HouseConfig:
    width: int = 1024
    height: int = 640
    mouse_sensitivity: float = 0.13
    invert_mouse_y: bool = False
    walk_speed: float = 3.2
    sprint_multiplier: float = 1.7
    player_radius: float = 0.28
    eye_height: float = 1.65


@dataclass(slots=True)
class Collider:
    x: float
    y: float
    half_x: float
    half_y: float
    door: Any = None


@dataclass(slots=True)
class HouseObject:
    name: str
    node: Any
    radius: float
    kind: str = "prop"
    velocity: Any = None
    target: Any = None
    origin_position: Any = None
    enabled: bool = True
    grabbed: bool = False
    door_open: bool = False


@dataclass(slots=True)
class HouseCreature:
    name: str
    node: Any
    brain: CreatureBrain


HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (17, 0),
)

WALL_COLOR = (0.32, 0.39, 0.47, 1.0)
TRIM_COLOR = (0.12, 0.18, 0.24, 1.0)
FLOOR_COLORS = (
    (0.40, 0.31, 0.23, 1.0),
    (0.30, 0.34, 0.31, 1.0),
    (0.38, 0.28, 0.23, 1.0),
    (0.35, 0.41, 0.44, 1.0),
    (0.26, 0.30, 0.34, 1.0),
)


def _cube_geometry(name: str, color: Sequence[float]) -> GeomNode:
    vertex_data = GeomVertexData(
        name,
        GeomVertexFormat.getV3n3c4(),
        Geom.UHStatic,
    )
    vertex_writer = GeomVertexWriter(vertex_data, "vertex")
    normal_writer = GeomVertexWriter(vertex_data, "normal")
    color_writer = GeomVertexWriter(vertex_data, "color")
    triangles = GeomTriangles(Geom.UHStatic)
    faces = (
        (((-1, -1, -1), (-1, 1, -1), (1, 1, -1), (1, -1, -1)), (0, 0, -1)),
        (((-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)), (0, 0, 1)),
        (((-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)), (0, -1, 0)),
        (((-1, 1, -1), (-1, 1, 1), (1, 1, 1), (1, 1, -1)), (0, 1, 0)),
        (((-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1)), (-1, 0, 0)),
        (((1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)), (1, 0, 0)),
    )
    for face_index, (corners, normal) in enumerate(faces):
        first = face_index * 4
        for corner in corners:
            vertex_writer.addData3f(*corner)
            normal_writer.addData3f(*normal)
            color_writer.addData4f(*color)
        triangles.addVertices(first, first + 1, first + 2)
        triangles.addVertices(first, first + 2, first + 3)
    geometry = Geom(vertex_data)
    geometry.addPrimitive(triangles)
    node = GeomNode(name)
    node.addGeom(geometry)
    return node


def _sphere_geometry(name: str, color: Sequence[float]) -> GeomNode:
    vertex_data = GeomVertexData(
        name,
        GeomVertexFormat.getV3n3c4(),
        Geom.UHStatic,
    )
    vertex_writer = GeomVertexWriter(vertex_data, "vertex")
    normal_writer = GeomVertexWriter(vertex_data, "normal")
    color_writer = GeomVertexWriter(vertex_data, "color")
    triangles = GeomTriangles(Geom.UHStatic)
    rings, segments = 7, 10
    vertices = []
    for ring in range(rings + 1):
        phi = math.pi * ring / rings
        for segment in range(segments):
            theta = math.tau * segment / segments
            point = (
                math.sin(phi) * math.cos(theta),
                math.sin(phi) * math.sin(theta),
                math.cos(phi),
            )
            vertices.append(point)
            vertex_writer.addData3f(*point)
            normal_writer.addData3f(*point)
            color_writer.addData4f(*color)
    for ring in range(rings):
        for segment in range(segments):
            a = ring * segments + segment
            b = ring * segments + (segment + 1) % segments
            c = (ring + 1) * segments + segment
            d = (ring + 1) * segments + (segment + 1) % segments
            triangles.addVertices(a, c, b)
            triangles.addVertices(b, c, d)
    geometry = Geom(vertex_data)
    geometry.addPrimitive(triangles)
    node = GeomNode(name)
    node.addGeom(geometry)
    return node


class VirtualHouse:
    def __init__(self, config: HouseConfig | None = None):
        self.config = config or HouseConfig()
        loadPrcFileData(
            "virtual-house",
            "\n".join(
                (
                    "audio-library-name null",
                    "sync-video false",
                    "show-frame-rate-meter false",
                    f"win-size {self.config.width} {self.config.height}",
                    "window-title Vision Playground - Virtual House",
                    "cursor-hidden true",
                    "framebuffer-multisample 0",
                    "textures-power-2 none",
                )
            ),
        )
        self.base = ShowBase()
        if self.base.win is None:
            self.base.destroy()
            raise RuntimeError("Panda3D could not create a Virtual House window.")
        self.closed = False
        self.exit_requested = False
        self.requested_mode: str | None = None
        self.quit_requested = False
        self.paused = False
        self.keys: set[str] = set()
        self.colliders: list[Collider] = []
        self.objects: list[HouseObject] = []
        self.doors: list[HouseObject] = []
        self.creatures: list[HouseCreature] = []
        self.game = HouseGameState()
        self.audio = None
        self._star_nodes: dict[str, Any] = {}
        self.hand_mapper = HandMapper()
        self.ceiling_nodes: list[Any] = []
        self.ceilings_visible = False
        self.hand_nodes: dict[str, list[Any]] = {}
        self.hand_lines: dict[str, Any] = {}
        self.hand_visibility: dict[str, float] = {"Left": 0.0, "Right": 0.0}
        self._selected: HouseObject | None = None
        self._grabbed: HouseObject | None = None
        self._grabbed_side: str | None = None
        self._grab_offset = None
        self._grab_history: list[tuple[float, Any]] = []
        self._keyboard_grabbed = False
        self._pitch = 0.0
        self._footstep_timer = 0.0
        self._jump_velocity = 0.0
        self._jump_held = False
        self._ground_height = self.config.eye_height
        try:
            self._build_world()
            self._build_creatures()
            self._build_collectibles()
            self._build_hands()
            self._build_hud()
            self.audio = AudioManager(self.base)
            self._configure_player()
            self.base.accept("escape", self.toggle_pause)
            self.base.accept("enter", self.resume)
            self.base.accept("backspace", self.return_to_selector)
            self.base.accept("q", self.request_quit)
            self.base.accept("e", self.interact)
            self.base.accept("tab", self.toggle_info)
            self.base.accept("i", self.toggle_mouse_invert)
            self.base.accept("=", self.adjust_mouse_sensitivity, [0.01])
            self.base.accept("-", self.adjust_mouse_sensitivity, [-0.01])
            for key, mode in (
                ("1", "yolo"),
                ("2", "hands"),
                ("3", "air_mouse"),
                ("4", "virtual_objects"),
                ("5", "virtual_house"),
            ):
                self.base.accept(key, self.request_mode, [mode])
            self.base.accept("c", self.toggle_ceilings)
            for key in ("w", "a", "s", "d", "shift", "space"):
                self.base.accept(key, self.keys.add, [key])
                self.base.accept(f"{key}-up", self.keys.discard, [key])
            self.base.accept("window-event", self._window_event)
        except Exception:
            self.base.destroy()
            self.closed = True
            raise

    def _box(
        self,
        name: str,
        position: Sequence[float],
        size: Sequence[float],
        color: Sequence[float],
        parent: Any = None,
        solid: bool = False,
    ) -> Any:
        parent = parent or self.base.render
        node = parent.attachNewNode(_cube_geometry(name, color))
        node.setPos(*position)
        node.setScale(*(float(value) / 2 for value in size))
        if solid:
            self.colliders.append(
                Collider(
                    float(position[0]),
                    float(position[1]),
                    float(size[0]) / 2,
                    float(size[1]) / 2,
                )
            )
        return node

    def _sphere(
        self,
        name: str,
        position: Sequence[float],
        scale: float,
        color: Sequence[float],
        parent: Any = None,
    ) -> Any:
        node = (parent or self.base.render).attachNewNode(
            _sphere_geometry(name, color)
        )
        node.setPos(*position)
        node.setScale(scale)
        return node

    def _build_world(self) -> None:
        rooms = (
            ("LIVING ROOM", (-2.5, -1.25), (5.0, 5.5), FLOOR_COLORS[0]),
            ("KITCHEN", (2.5, -1.25), (5.0, 5.5), FLOOR_COLORS[1]),
            ("HALLWAY", (0.0, 2.5), (2.0, 2.0), FLOOR_COLORS[4]),
            ("BEDROOM", (-3.0, 5.25), (4.0, 5.5), FLOOR_COLORS[2]),
            ("BATHROOM", (3.0, 5.25), (4.0, 5.5), FLOOR_COLORS[3]),
        )
        for name, (x, y), (width, depth), floor_color in rooms:
            self._box(
                f"{name.lower()} floor",
                (x, y, -0.12),
                (width, depth, 0.24),
                floor_color,
                solid=False,
            )
            self._room_sign(name, x, y + depth / 2 - 0.1)
            ceiling = self._box(
                f"{name.lower()} ceiling",
                (x, y, 3.08),
                (width, depth, 0.16),
                (0.18, 0.22, 0.27, 1),
            )
            ceiling.hide()
            self.ceiling_nodes.append(ceiling)

        self._wall_y(-4.0, -5.0, 5.0)
        self._wall_x(-5.0, -4.0, 8.0, ((-1.7, -0.3), (4.4, 5.8)))
        self._wall_x(5.0, -4.0, 8.0)
        self._wall_y(8.0, -5.0, 5.0, ((1.6, 3.2),))

        self._wall_x(0.0, -4.0, 1.5, ((-0.8, 0.8),))
        self._wall_x(0.0, 3.5, 8.0, ((4.0, 5.4),))
        self._wall_y(1.5, -5.0, 5.0, ((-1.0, 1.0),))
        self._wall_y(3.5, -5.0, 5.0, ((-3.8, -2.2), (-1.0, 1.0), (2.2, 3.8)))
        self._add_windows()
        self._add_furniture()
        self._add_doors()
        self._add_lights()

    def _wall_y(
        self,
        y: float,
        start: float,
        end: float,
        openings: Sequence[tuple[float, float]] = (),
    ) -> None:
        pieces = [(start, end)]
        for gap_start, gap_end in openings:
            updated = []
            for left, right in pieces:
                if gap_end <= left or gap_start >= right:
                    updated.append((left, right))
                else:
                    if gap_start > left:
                        updated.append((left, gap_start))
                    if gap_end < right:
                        updated.append((gap_end, right))
            pieces = updated
        for left, right in pieces:
            if right - left > 0.08:
                self._box(
                    "house wall",
                    ((left + right) / 2, y, 1.5),
                    (right - left, 0.22, 3.0),
                    WALL_COLOR,
                    solid=True,
                )

    def _wall_x(
        self,
        x: float,
        start: float,
        end: float,
        openings: Sequence[tuple[float, float]] = (),
    ) -> None:
        pieces = [(start, end)]
        for gap_start, gap_end in openings:
            updated = []
            for lower, upper in pieces:
                if gap_end <= lower or gap_start >= upper:
                    updated.append((lower, upper))
                else:
                    if gap_start > lower:
                        updated.append((lower, gap_start))
                    if gap_end < upper:
                        updated.append((gap_end, upper))
            pieces = updated
        for lower, upper in pieces:
            if upper - lower > 0.08:
                self._box(
                    "house wall",
                    (x, (lower + upper) / 2, 1.5),
                    (0.22, upper - lower, 3.0),
                    WALL_COLOR,
                    solid=True,
                )

    def _room_sign(self, label: str, x: float, y: float) -> None:
        sign = self.base.render.attachNewNode(TextNode(f"sign-{label}"))
        sign.node().setText(label)
        sign.node().setTextColor(0.58, 0.88, 0.94, 1)
        sign.setScale(0.28)
        sign.setPos(x - len(label) * 0.075, y, 2.45)
        sign.setH(180)

    def _add_windows(self) -> None:
        glass = (0.14, 0.6, 0.72, 0.75)
        for y in (-1.0, 5.1):
            self._box(
                "window glass",
                (-4.87, y, 1.78),
                (0.035, 1.55, 0.9),
                glass,
            ).setTransparency(True)
            self._box("window sill", (-4.8, y, 1.3), (0.2, 1.7, 0.12), TRIM_COLOR)
        self._box(
            "kitchen window",
            (2.4, 7.87, 1.8),
            (1.6, 0.035, 0.85),
            glass,
        ).setTransparency(True)

    def _add_furniture(self) -> None:
        self._box("sofa base", (-3.1, -1.6, 0.42), (1.9, 0.78, 0.55), (0.16, 0.29, 0.55, 1), solid=True)
        self._box("sofa back", (-3.1, -1.17, 0.85), (1.9, 0.2, 0.85), (0.18, 0.35, 0.64, 1), solid=True)
        self._box("coffee table top", (-2.8, 0.0, 0.55), (1.5, 0.85, 0.14), (0.45, 0.28, 0.16, 1), solid=True)
        for dx in (-0.62, 0.62):
            for dy in (-0.32, 0.32):
                self._box("coffee table leg", (-2.8 + dx, dy, 0.28), (0.1, 0.1, 0.48), TRIM_COLOR)
        self._box("television", (-4.35, 0.8, 1.35), (0.16, 1.3, 0.85), (0.035, 0.06, 0.08, 1))
        self._box("tv console", (-4.25, 0.8, 0.42), (0.5, 1.7, 0.55), (0.26, 0.19, 0.13, 1), solid=True)
        self._box("kitchen counter", (2.9, -0.7, 0.92), (3.5, 0.8, 1.8), (0.44, 0.46, 0.42, 1), solid=True)
        self._box("kitchen island", (1.2, 0.0, 0.72), (1.1, 2.0, 1.4), (0.52, 0.48, 0.39, 1), solid=True)
        self._box("fridge", (4.35, 0.45, 1.2), (0.95, 0.95, 2.4), (0.67, 0.73, 0.76, 1), solid=True)
        drawer = self._box(
            "kitchen drawer",
            (0.62, -0.35, 0.78),
            (0.08, 0.88, 0.28),
            (0.33, 0.23, 0.16, 1),
        )
        self._register_object("Kitchen drawer", drawer, 0.82, "drawer", drawer)
        self._box("bed frame", (-3.0, 5.35, 0.38), (2.35, 3.0, 0.55), (0.28, 0.18, 0.14, 1), solid=True)
        self._box("bed mattress", (-3.0, 5.2, 0.68), (2.2, 2.75, 0.22), (0.77, 0.76, 0.68, 1))
        self._box("bed headboard", (-3.0, 6.85, 0.98), (2.4, 0.16, 1.5), (0.25, 0.15, 0.12, 1), solid=True)
        self._box("wardrobe", (-4.45, 4.6, 1.25), (0.9, 1.7, 2.5), (0.38, 0.25, 0.18, 1), solid=True)
        self._box("bath tub", (3.15, 6.45, 0.48), (3.1, 1.1, 0.85), (0.75, 0.82, 0.84, 1), solid=True)
        self._box("bath sink", (4.1, 4.2, 0.82), (1.4, 0.72, 1.4), (0.78, 0.84, 0.85, 1), solid=True)
        self._box("toilet tank", (1.7, 4.5, 0.74), (0.65, 0.45, 0.9), (0.84, 0.86, 0.84, 1), solid=True)
        self._sphere("toilet bowl", (1.7, 4.15, 0.35), 0.38, (0.88, 0.9, 0.88, 1))

        mug = self._sphere("interactive mug", (-2.8, 0.0, 0.77), 0.16, (0.92, 0.45, 0.14, 1))
        self._register_object("Mug", mug, 0.42, "prop")
        tv_switch = self._box("television power button", (-4.22, 0.05, 1.35), (0.12, 0.12, 0.12), (0.25, 0.95, 0.55, 1))
        television = self._register_object(
            "TV",
            tv_switch,
            0.75,
            "tv",
            target=self._find_named("television"),
        )
        television.enabled = False

    def _find_named(self, name: str) -> Any:
        return self.base.render.find(f"**/{name}")

    def _register_object(
        self,
        name: str,
        node: Any,
        radius: float,
        kind: str = "prop",
        target: Any = None,
    ) -> HouseObject:
        item = HouseObject(
            name=name,
            node=node,
            radius=radius,
            kind=kind,
            velocity=Vec3(0, 0, 0),
            target=target,
            origin_position=node.getPos(self.base.render),
        )
        self.objects.append(item)
        return item

    def _add_doors(self) -> None:
        self._door("Living room", (-1.0, 1.5, 0), 2.0)
        self._door("Bedroom", (-3.8, 3.5, 0), 1.6)
        self._door("Bathroom", (2.2, 3.5, 0), 1.6)

    def _door(self, name: str, position: Sequence[float], width: float) -> None:
        hinge = self.base.render.attachNewNode(f"{name} door hinge")
        hinge.setPos(*position)
        door = self._box(
            f"{name} door",
            (width / 2, 0, 1.15),
            (width, 0.12, 2.3),
            (0.42, 0.27, 0.16, 1),
            parent=hinge,
        )
        self.colliders.append(
            Collider(float(position[0]) + width / 2, float(position[1]), width / 2, 0.12, hinge)
        )
        item = self._register_object(name, door, 1.15, "door", hinge)
        self.doors.append(item)

    def _add_lights(self) -> None:
        ambient = AmbientLight("house ambient")
        ambient.setColor((0.42, 0.43, 0.48, 1))
        ambient_node = self.base.render.attachNewNode(ambient)
        self.base.render.setLight(ambient_node)
        directional = DirectionalLight("house sun")
        directional.setColor((0.72, 0.69, 0.62, 1))
        directional_node = self.base.render.attachNewNode(directional)
        directional_node.setHpr(25, -50, 0)
        self.base.render.setLight(directional_node)

        self.room_lights = []
        self.room_light_nodes = []
        for index, (x, y) in enumerate(((-2.5, -1.0), (2.5, -1.0), (-3.0, 5.0), (3.0, 5.0))):
            self._box("ceiling light", (x, y, 2.94), (0.75, 0.75, 0.06), (0.93, 0.83, 0.59, 1))
            light = PointLight(f"room light {index}")
            light.setColor((0.42, 0.38, 0.28, 1))
            light.setAttenuation((1.0, 0.08, 0.02))
            light_node = self.base.render.attachNewNode(light)
            light_node.setPos(x, y, 2.7)
            self.base.render.setLight(light_node)
            self.room_light_nodes.append(light_node)
            self.room_lights.append(True)
            switch = self._box(
                f"light switch {index}",
                (x + (2 if x < 0 else -2), y - 1.8, 1.3),
                (0.1, 0.1, 0.18),
                (0.9, 0.75, 0.25, 1),
            )
            self._register_object(f"Light {index + 1}", switch, 0.72, "light", index)

    def _build_creatures(self) -> None:
        definitions = (
            ("Buddy", (-0.8, 0.8, 0.48), (0.2, 0.78, 0.95, 1)),
            ("Runner", (3.2, 5.8, 0.48), (0.95, 0.72, 0.18, 1)),
            ("Troublemaker", (-3.2, 6.2, 0.48), (0.78, 0.24, 0.72, 1)),
        )
        for name, position, color in definitions:
            body = self._sphere(f"{name.lower()} body", position, 0.48, color)
            left_eye = self._sphere(
                f"{name.lower()} left eye",
                (-0.16, -0.43, 0.12),
                0.055,
                (0.04, 0.04, 0.06, 1),
                parent=body,
            )
            right_eye = self._sphere(
                f"{name.lower()} right eye",
                (0.16, -0.43, 0.12),
                0.055,
                (0.04, 0.04, 0.06, 1),
                parent=body,
            )
            self.creatures.append(
                HouseCreature(name, body, CreatureBrain(name=name))
            )

    def _build_collectibles(self) -> None:
        positions = (
            ("living-star", (-1.2, 1.0, 1.25)),
            ("kitchen-star", (3.8, -2.7, 1.15)),
            ("bedroom-star", (-4.0, 6.5, 1.25)),
            ("bathroom-star", (3.8, 7.2, 1.25)),
            ("hall-star", (0.0, 2.8, 1.2)),
        )
        for star_id, position in positions:
            star = self._sphere(
                star_id,
                position,
                0.18,
                (1.0, 0.85, 0.2, 1),
            )
            self._star_nodes[star_id] = star

    def _build_hands(self) -> None:
        self.hand_color = {"Left": (0.95, 0.36, 0.25, 1), "Right": (0.18, 0.8, 0.95, 1)}
        for side in ("Left", "Right"):
            joints = []
            for index in range(21):
                joint = self._sphere(
                    f"{side.lower()} hand joint {index}",
                    (0, 0, -100),
                    0.045 if index not in (0, 4, 8, 12, 16, 20) else 0.06,
                    self.hand_color[side],
                )
                joint.setTransparency(True)
                joint.setAlphaScale(0)
                joints.append(joint)
            lines = self.base.render.attachNewNode(f"{side.lower()} hand skeleton")
            lines.setTransparency(True)
            lines.setAlphaScale(0)
            self.hand_nodes[side] = joints
            self.hand_lines[side] = lines

    def _build_hud(self) -> None:
        self.hud = OnscreenText(
            text="VIRTUAL HOUSE  |  WASD move  Mouse look  Shift sprint  Space jump\n"
            "E interact  Tab guide  Escape pause  Pinch grab  1-5 modes  C ceilings  Q quit",
            pos=(-1.29, 0.93),
            align=TextNode.ALeft,
            scale=0.042,
            fg=(0.82, 0.94, 0.97, 0.95),
            shadow=(0.02, 0.05, 0.08, 0.85),
            mayChange=True,
        )
        self.status = OnscreenText(
            text="Point at a highlighted object and pinch to interact",
            pos=(0, -0.93),
            align=TextNode.ACenter,
            scale=0.045,
            fg=(0.45, 0.94, 0.84, 1),
            shadow=(0.02, 0.05, 0.08, 0.85),
            mayChange=True,
        )
        self.mission_status = OnscreenText(
            text="",
            pos=(-1.29, -0.82),
            align=TextNode.ALeft,
            scale=0.038,
            fg=(1.0, 0.86, 0.42, 0.98),
            shadow=(0.02, 0.04, 0.08, 0.9),
            mayChange=True,
        )
        self.pause_overlay = OnscreenText(
            text=(
                "PAUSED\n\n"
                "Enter  Resume\n"
                "Backspace  Return to mode selector\n"
                "Q  Quit application\n"
                "I  Toggle invert-Y   - / =  Mouse sensitivity"
            ),
            pos=(0, 0.22),
            align=TextNode.ACenter,
            scale=0.06,
            fg=(0.95, 0.97, 1, 1),
            shadow=(0.02, 0.04, 0.08, 0.95),
            mayChange=True,
        )
        self.pause_overlay.hide()
        self.info_overlay = OnscreenText(
            text=(
                "HOUSE GUIDE\n"
                "WASD move   Shift sprint   Space jump\n"
                "Mouse look   E interact   Tab hide guide\n"
                "Pinch grab/release   Quick forward fist punches\n"
                "Escape pause   Backspace return from pause"
            ),
            pos=(-1.27, 0.58),
            align=TextNode.ALeft,
            scale=0.035,
            fg=(0.9, 0.94, 1, 0.98),
            shadow=(0.02, 0.04, 0.08, 0.85),
            mayChange=True,
        )
        self.info_overlay.hide()
        self._info_visible = False

    def _configure_player(self) -> None:
        self.base.disableMouse()
        self.base.setBackgroundColor(0.055, 0.075, 0.1, 1)
        self.base.camera.setPos(-2.5, -2.0, self.config.eye_height)
        self.base.camera.setHpr(0, 0, 0)
        self.base.camLens.setFov(76)
        self.base.camLens.setNearFar(0.08, 100)
        self.base.render.setShaderAuto()
        self._capture_mouse()

    def _capture_mouse(self) -> None:
        if self.base.win is None:
            return
        properties = WindowProperties()
        properties.setCursorHidden(True)
        properties.setMouseMode(WindowProperties.M_relative)
        self.base.win.requestProperties(properties)
        self._center_mouse()

    def _release_mouse(self) -> None:
        if self.base.win is None:
            return
        properties = WindowProperties()
        properties.setCursorHidden(False)
        properties.setMouseMode(WindowProperties.M_absolute)
        self.base.win.requestProperties(properties)

    def toggle_pause(self) -> None:
        if self.paused:
            self.resume()
            return
        self.paused = True
        self.keys.clear()
        self._release_mouse()
        self.pause_overlay.show()

    def resume(self) -> None:
        if not self.paused:
            return
        self.paused = False
        self.pause_overlay.hide()
        self._capture_mouse()

    def return_to_selector(self) -> None:
        if self.paused:
            self._release_mouse()
            self.request_mode("yolo")

    def toggle_info(self) -> None:
        self._info_visible = not self._info_visible
        if self._info_visible:
            self.info_overlay.show()
        else:
            self.info_overlay.hide()

    def toggle_mouse_invert(self) -> None:
        self.config.invert_mouse_y = not self.config.invert_mouse_y

    def adjust_mouse_sensitivity(self, amount: float) -> None:
        self.config.mouse_sensitivity = min(
            1.0,
            max(0.02, self.config.mouse_sensitivity + amount),
        )

    def _center_mouse(self) -> None:
        if self.base.win is None:
            return
        width, height = self.base.win.getXSize(), self.base.win.getYSize()
        center = (width // 2, height // 2)
        self.base.win.movePointer(0, *center)

    def request_exit(self) -> None:
        self._release_mouse()
        self.exit_requested = True

    def request_quit(self) -> None:
        self._release_mouse()
        self.quit_requested = True
        self.exit_requested = True

    def request_mode(self, mode: str) -> None:
        if mode != "virtual_house":
            self._release_mouse()
            self.requested_mode = mode
            self.exit_requested = True

    def interact(self) -> None:
        if self.paused:
            return
        if self._keyboard_grabbed:
            self._release_grab()
            return
        if self._grabbed is not None:
            return
        target = self._aimed_object()
        if target is None:
            self.status.setText("Nothing in reach")
        elif target.kind == "prop":
            self._grabbed = target
            self._grabbed_side = "Keyboard"
            self._keyboard_grabbed = True
            target.grabbed = True
            target.velocity = Vec3(0, 0, 0)
            self._grab_history = []
            self._record_grab_position(target.node.getPos(self.base.render), 1 / 60)
            if getattr(self, "audio", None) is not None:
                self.audio.play("grab")
            self.status.setText(f"Holding  |  {target.name}  |  E to throw")
        else:
            self._activate(target)

    def _aimed_object(self) -> HouseObject | None:
        camera = self.base.camera
        origin = camera.getPos(self.base.render)
        direction = camera.getQuat(self.base.render).getForward()
        best: tuple[float, HouseObject] | None = None
        for item in self.objects:
            if not item.enabled:
                continue
            offset = item.node.getPos(self.base.render) - origin
            distance = offset.dot(direction)
            if distance <= 0 or distance > 3.2:
                continue
            miss_distance = (offset - direction * distance).length()
            if miss_distance > max(0.35, item.radius * 0.72):
                continue
            if best is None or distance < best[0]:
                best = (distance, item)
        return best[1] if best is not None else None

    def _window_event(self, window: Any) -> None:
        if window is None or window.isClosed():
            self.request_exit()

    def update(
        self,
        hands: Sequence[Any],
        delta_time: float,
    ) -> None:
        if self.closed:
            return
        if self.paused:
            return
        dt = min(max(float(delta_time), 0.0), 0.05)
        self._move_player(dt)
        camera = self.base.camera
        mapped, lost = self.hand_mapper.map_hands(
            hands,
            camera.getPos(self.base.render),
            camera.getH(),
            dt,
        )
        self._update_hand_rigs(mapped, lost, dt)
        self._update_interactions(mapped, lost, dt)
        self._update_props(dt)
        self._update_gameplay(dt)
        self._update_audio(dt)

    def _update_gameplay(self, dt: float) -> None:
        camera_position = self.base.camera.getPos(self.base.render)
        player = (camera_position.x, camera_position.y, camera_position.z)
        nearby: set[str] = set()
        for creature in self.creatures:
            position = creature.node.getPos(self.base.render)
            position_tuple = (position.x, position.y, position.z)
            directive = creature.brain.update(
                position_tuple,
                player,
                dt,
            )
            if (position - camera_position).length() < 3.0:
                nearby.add(creature.name)
            if creature.brain.held:
                continue
            next_position = position + Vec3(*directive.velocity) * dt
            next_position.x = max(-4.2, min(4.2, next_position.x))
            next_position.y = max(-3.2, min(7.2, next_position.y))
            next_position.z = max(0.48, next_position.z)
            creature.node.setPos(self.base.render, next_position)
            creature.node.setScale(
                1.0,
                1.0,
                1.0 + 0.08 * math.sin(self._footstep_timer * 8.0),
            )

        star_position = camera_position
        for star_id, star in tuple(self._star_nodes.items()):
            star.setH(star.getH() + dt * 75.0)
            if (star.getPos(self.base.render) - star_position).length() < 0.75:
                if self.game.collect_star(star_id):
                    star.hide()
                    if self.audio is not None:
                        self.audio.play("pickup")

        completed = self.game.update(dt, nearby)
        if completed is not None:
            self.status.setText(f"Mission complete: {completed}")
            if self.audio is not None:
                self.audio.play("mission")
        self.mission_status.setText(
            f"Mission: {self.game.mission}  [{self.game.mission_progress}]"
            f"  Score: {self.game.score}  Stars: {len(self.game.stars)}/5"
        )

    def _update_audio(self, dt: float) -> None:
        if self.audio is None:
            return
        moving = any(key in self.keys for key in ("w", "a", "s", "d"))
        if not moving:
            self._footstep_timer = 0.0
            return
        self._footstep_timer += dt
        interval = 0.28 if "shift" in self.keys else 0.46
        if self._footstep_timer >= interval:
            self._footstep_timer -= interval
            self.audio.play("footstep")

    def _move_player(self, dt: float) -> None:
        if self.base.win is not None and not self.paused:
            pointer = self.base.win.getPointer(0)
            current = (pointer.getX(), pointer.getY())
            center = (self.base.win.getXSize() // 2, self.base.win.getYSize() // 2)
            dx, dy = current[0] - center[0], current[1] - center[1]
            if dx or dy:
                camera = self.base.camera
                heading, self._pitch = apply_mouse_look(
                    camera.getH(),
                    self._pitch,
                    dx,
                    dy,
                    self.config.mouse_sensitivity,
                    self.config.invert_mouse_y,
                )
                camera.setH(heading)
                camera.setP(self._pitch)
                self.base.win.movePointer(0, *center)

        camera = self.base.camera
        settings = PlayerConfig(
            walk_speed=self.config.walk_speed,
            sprint_multiplier=self.config.sprint_multiplier,
            radius=self.config.player_radius,
        )
        delta_x, delta_y = movement_delta(
            self.keys,
            camera.getH(),
            dt,
            settings,
        )
        active_colliders = [
            PlayerCollider(collider.x, collider.y, collider.half_x, collider.half_y)
            for collider in self.colliders
            if collider.door is None or abs(collider.door.getH()) <= 35
        ]
        position = camera.getPos(self.base.render)
        next_x, next_y = resolve_movement(
            position.x,
            position.y,
            delta_x,
            delta_y,
            active_colliders,
            settings,
        )
        camera.setX(next_x)
        camera.setY(next_y)

        if "space" not in self.keys:
            self._jump_held = False
        elif not self._jump_held:
            self._jump_held = True
            if (
                abs(self._jump_velocity) < 1e-4
                and camera.getZ() <= self._ground_height + 0.02
            ):
                self._jump_velocity = 4.6
                if self.audio is not None:
                    self.audio.play("jump")
        if self._jump_velocity or camera.getZ() > self._ground_height:
            self._jump_velocity -= 11.5 * dt
            next_z = camera.getZ() + self._jump_velocity * dt
            if next_z <= self._ground_height:
                if camera.getZ() > self._ground_height + 0.08:
                    if self.audio is not None:
                        self.audio.play("land")
                next_z = self._ground_height
                self._jump_velocity = 0.0
            camera.setZ(next_z)

    def toggle_ceilings(self) -> None:
        self.ceilings_visible = not self.ceilings_visible
        for ceiling in self.ceiling_nodes:
            if self.ceilings_visible:
                ceiling.show()
            else:
                ceiling.hide()

    def _update_hand_rigs(
        self,
        hands: Sequence[MappedHand],
        lost: Sequence[str],
        dt: float,
    ) -> None:
        by_side = {hand.side: hand for hand in hands}
        for side in ("Left", "Right"):
            hand = by_side.get(side)
            if hand is not None:
                self.hand_visibility[side] = min(1.0, self.hand_visibility[side] + dt * 7.0)
                for node, point in zip(self.hand_nodes[side], hand.points):
                    node.setPos(*point)
                old_lines = self.hand_lines[side]
                old_lines.removeNode()
                lines = LineSegs(f"{side.lower()} hand bones")
                lines.setThickness(3.2)
                lines.setColor(*self.hand_color[side])
                for start, end in HAND_CONNECTIONS:
                    lines.moveTo(*hand.points[start])
                    lines.drawTo(*hand.points[end])
                line_node = self.base.render.attachNewNode(lines.create())
                line_node.setTransparency(True)
                self.hand_lines[side] = line_node
            elif side in lost or self.hand_visibility[side] > 0:
                self.hand_visibility[side] = max(0.0, self.hand_visibility[side] - dt * 2.6)
            alpha = self.hand_visibility[side]
            for node in self.hand_nodes[side]:
                node.setAlphaScale(alpha)
                if alpha <= 0:
                    node.setZ(-100)
            self.hand_lines[side].setAlphaScale(alpha)
            if alpha <= 0:
                self.hand_lines[side].hide()
            else:
                self.hand_lines[side].show()

    def _update_interactions(
        self,
        hands: Sequence[MappedHand],
        lost: Sequence[str],
        dt: float,
    ) -> None:
        keyboard_grabbed = self._keyboard_grabbed and self._grabbed is not None
        hand = None if keyboard_grabbed else next(
            (item for item in hands if item.side == self._grabbed_side),
            None,
        )
        if self._grabbed is not None and not keyboard_grabbed and (
            self._grabbed_side in lost
            or hand is None
            or not hand.pinch.active
        ):
            self._release_grab()
        if keyboard_grabbed and self._grabbed is not None:
            camera = self.base.camera
            forward = camera.getQuat(self.base.render).getForward()
            target = camera.getPos(self.base.render) + forward * 1.35
            target.z = max(0.35, target.z - 0.3)
            self._grabbed.node.setPos(self.base.render, target)
            self._record_grab_position(target, dt)
            self.status.setText(f"Holding  |  {self._grabbed.name}  |  E to throw")
        elif self._grabbed is not None and hand is not None:
            target = Vec3(*hand.index_tip) + self._grab_offset
            target.z = max(0.25, min(2.4, target.z))
            self._grabbed.node.setPos(self.base.render, target)
            self._record_grab_position(target, dt)
            self.status.setText(f"PINCH GRAB  |  {self._grabbed.name}")

        pointer = next(iter(hands), None)
        target = self._nearest_object(pointer.index_tip) if pointer is not None else None
        if target is not self._selected:
            if self._selected is not None:
                self._selected.node.clearColorScale()
            self._selected = target
            if target is not None:
                target.node.setColorScale(1.25, 1.18, 0.72, 1)
        if target is not None and self._grabbed is None:
            self.status.setText(f"POINT  |  {target.name}  |  PINCH to interact")

        for candidate in hands:
            if candidate.punch.triggered:
                nearest_creature = None
                nearest_distance = 1.6
                punch_point = Vec3(*candidate.index_tip)
                for creature in self.creatures:
                    distance = (
                        creature.node.getPos(self.base.render) - punch_point
                    ).length()
                    if distance < nearest_distance:
                        nearest_creature = creature
                        nearest_distance = distance
                if nearest_creature is not None:
                    nearest_creature.brain.hit(
                        candidate.punch.direction,
                        candidate.punch.strength,
                    )
                    self.status.setText(
                        f"PUNCH  |  {nearest_creature.name}  "
                        f"| strength {candidate.punch.strength:.1f}"
                    )
                    if getattr(self, "audio", None) is not None:
                        self.audio.play("creature_hit")
                    if nearest_creature.name == "Runner":
                        self.game.catch_runner()
            if not candidate.pinch.started:
                continue
            selected = self._nearest_object(candidate.index_tip)
            if selected is None:
                continue
            self._activate(selected)
            if selected.kind == "prop":
                self._grabbed = selected
                self._grabbed_side = candidate.side
                selected.grabbed = True
                selected.velocity = Vec3(0, 0, 0)
                self._grab_offset = selected.node.getPos(self.base.render) - Vec3(*candidate.index_tip)
                self._grab_history = []
                self._record_grab_position(selected.node.getPos(self.base.render), max(dt, 1e-3))
                if getattr(self, "audio", None) is not None:
                    self.audio.play("grab")
                self.status.setText(f"PINCH GRAB  |  {selected.name}")

        if pointer is None and self._grabbed is None:
            self.status.setText("No hand tracked  |  Walk with WASD or explore the house")

    def _nearest_object(self, point: Sequence[float]) -> HouseObject | None:
        nearest = None
        nearest_distance = 1.35
        world_point = Vec3(*point)
        for item in self.objects:
            if not item.enabled:
                continue
            distance = (item.node.getPos(self.base.render) - world_point).length()
            if distance <= item.radius and distance < nearest_distance:
                nearest = item
                nearest_distance = distance
        return nearest

    def _activate(self, item: HouseObject) -> None:
        if getattr(self, "audio", None) is not None:
            self.audio.play("ui")
        if item.kind == "door":
            item.door_open = not item.door_open
            self.status.setText(f"Door {'opened' if item.door_open else 'closed'}")
        elif item.kind == "drawer":
            item.door_open = not item.door_open
            self.status.setText(f"Drawer {'opened' if item.door_open else 'closed'}")
        elif item.kind == "light":
            index = int(item.target)
            self.room_lights[index] = not self.room_lights[index]
            if self.room_lights[index]:
                self.base.render.setLight(self.room_light_nodes[index])
            else:
                self.base.render.clearLight(self.room_light_nodes[index])
            item.node.setColorScale(
                (1, 1, 1, 1) if self.room_lights[index] else (0.35, 0.35, 0.35, 1)
            )
            self.status.setText(f"Room light {'on' if self.room_lights[index] else 'off'}")
        elif item.kind == "tv":
            item.enabled = not item.enabled
            item.target.setColorScale(
                (0.3, 0.85, 0.95, 1) if item.enabled else (0.3, 0.3, 0.3, 1)
            )
            self.status.setText(f"TV {'on' if item.enabled else 'off'}")

    def _record_grab_position(self, position: Any, dt: float) -> None:
        self._grab_history.append((dt, Vec3(position)))
        self._grab_history[:] = self._grab_history[-5:]

    def _release_grab(self) -> None:
        item = self._grabbed
        if item is None:
            return
        item.grabbed = False
        thrown = False
        if self._keyboard_grabbed:
            forward = self.base.camera.getQuat(self.base.render).getForward()
            item.velocity = forward * 4.0 + Vec3(0, 0, 0.8)
            thrown = True
        elif len(self._grab_history) >= 2:
            elapsed = sum(sample_dt for sample_dt, _ in self._grab_history[1:])
            if elapsed > 1e-4:
                start = self._grab_history[0][1]
                end = self._grab_history[-1][1]
                item.velocity = (end - start) / elapsed
                if item.velocity.length() > 7.0:
                    item.velocity.normalize()
                    item.velocity *= 7.0
                thrown = item.velocity.length() > 0.8
        if thrown:
            if getattr(self, "game", None) is not None:
                self.game.record_throw()
            if getattr(self, "audio", None) is not None:
                self.audio.play("release")
        self._grabbed = None
        self._grabbed_side = None
        self._grab_offset = None
        self._keyboard_grabbed = False
        self._grab_history.clear()
        self.status.setText(f"Dropped  |  {item.name}")

    def _update_props(self, dt: float) -> None:
        for door in self.doors:
            target_heading = 88.0 if door.door_open else 0.0
            current_heading = door.target.getH()
            delta = target_heading - current_heading
            door.target.setH(current_heading + delta * min(1.0, dt * 8.0))
        for item in self.objects:
            if item.kind == "drawer":
                drawer_offset = Vec3(-0.35 if item.door_open else 0, 0, 0)
                target = item.origin_position + drawer_offset
                current = item.node.getPos(self.base.render)
                item.node.setPos(
                    self.base.render,
                    current + (target - current) * min(1.0, dt * 8.0),
                )
                continue
            if item.kind != "prop" or item.grabbed:
                continue
            if item.velocity.lengthSquared() < 1e-5:
                continue
            item.velocity.z -= 8.0 * dt
            position = item.node.getPos(self.base.render) + item.velocity * dt
            if position.z < 0.25:
                position.z = 0.25
                if abs(item.velocity.z) > 1.2 and self.audio is not None:
                    self.audio.play("impact")
                item.velocity.z = abs(item.velocity.z) * 0.25
                item.velocity.x *= 0.8
                item.velocity.y *= 0.8
            item.node.setPos(self.base.render, position)
            item.velocity *= max(0.0, 1.0 - dt * 2.5)
            if item.velocity.length() < 0.12:
                item.velocity = Vec3(0, 0, 0)

    def step(self) -> None:
        if not self.closed:
            self.base.taskMgr.step()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.hand_mapper.reset()
        if self.audio is not None:
            self.audio.close()
            self.audio = None
        self.base.destroy()
