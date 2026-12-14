import cv2
import numpy as np

from .config import StudioConfig, StudioSettingsStore
from .canvas import AirCanvas
from .piano import AirPiano


def add_camera_background(
    output: np.ndarray,
    camera_image: np.ndarray,
) -> np.ndarray:
    """Place a mirrored webcam behind Canvas/Piano UI elements."""
    if output.ndim != 3 or camera_image.ndim != 3:
        return output
    height, width = output.shape[:2]
    background = cv2.resize(camera_image, (width, height), interpolation=cv2.INTER_LINEAR)
    output_pixels = output.astype(np.int16)
    background_pixels = background.astype(np.int16)

    base_colors = (
        np.asarray((18, 24, 34), dtype=np.int16),
        np.asarray((14, 20, 30), dtype=np.int16),
    )
    distance = np.full((height, width), np.inf, dtype=np.float32)
    for base in base_colors:
        difference = np.sqrt(
            np.sum((output_pixels - base) ** 2, axis=2)
        )
        distance = np.minimum(distance, difference)

    # Canvas/piano UI colors and strokes are retained. The large near-black
    # workspace areas remain transparent to the camera.
    interface_mask = distance > 12
    composed = background_pixels.copy()
    composed[interface_mask] = output_pixels[interface_mask]
    return np.clip(composed, 0, 255).astype(np.uint8)


class CreativeStudio:
    def __init__(
        self,
        config: StudioConfig | None = None,
        settings_store: StudioSettingsStore | None = None,
        instrument: object | None = None,
    ):
        self.store = settings_store or StudioSettingsStore()
        self.config = config or self.store.load()
        self.canvas = AirCanvas(self.config)
        self.piano = AirPiano(self.config, instrument=instrument)
        self.active = "selection"
        self.exit_requested = False
        self.requested_mode = "yolo"
        self.closed = False
        self.settings_visible = False

    def open_canvas(self) -> None:
        self.active = "canvas"

    def open_piano(self) -> None:
        self.active = "piano"

    def return_to_selection(self) -> None:
        self.active = "selection"
        if self.canvas is not None:
            self.canvas.close()
        self.canvas = AirCanvas(self.config)

    def update(
        self,
        hands,
        delta_time: float,
        raw_key: int = -1,
    ) -> np.ndarray:
        if raw_key in (ord("c"), ord("C")) and self.active == "selection":
            self.open_canvas()
            raw_key = -1
        elif raw_key in (ord("p"), ord("P")) and self.active == "selection":
            self.open_piano()
            raw_key = -1
        elif raw_key == 27:
            if self.active in ("canvas", "piano"):
                self.return_to_selection()
            else:
                self.exit_requested = True
                self.requested_mode = "yolo"
            raw_key = -1
        elif raw_key in (ord("q"), ord("Q")):
            self.exit_requested = True
            self.requested_mode = "yolo"
            raw_key = -1
        elif raw_key in (ord("t"), ord("T")):
            self.settings_visible = not self.settings_visible

        if self.active == "canvas":
            output = self.canvas.update(hands, delta_time)
            if raw_key in (ord("b"), ord("B")):
                self.canvas.cycle_brush()
            elif raw_key in (ord("c"), ord("C")):
                self.canvas.cycle_color()
            elif raw_key in (ord("["),):
                self.canvas.brush_size = max(2, self.canvas.brush_size - 2)
            elif raw_key in (ord("]"),):
                self.canvas.brush_size = min(80, self.canvas.brush_size + 2)
            elif raw_key in (ord("e"), ord("E")):
                self.canvas.eraser = not self.canvas.eraser
            elif raw_key in (ord("u"), ord("U")):
                self.canvas.undo()
            elif raw_key in (ord("y"), ord("Y")):
                self.canvas.redo()
            elif raw_key in (ord("x"), ord("X")):
                self.canvas.clear()
            elif raw_key in (ord("g"), ord("G")):
                self.canvas.grid = not self.canvas.grid
            elif raw_key in (ord("h"), ord("H")):
                self.canvas.symmetry = not self.canvas.symmetry
            elif raw_key in (ord("v"), ord("V")):
                self.canvas.style = (
                    "Effects" if self.canvas.style == "Classic" else "Classic"
                )
            elif raw_key in (ord("m"), ord("M")):
                self.canvas.mirrored = not self.canvas.mirrored
            elif raw_key in (ord("s"), ord("S")):
                from pathlib import Path
                destination = Path.home() / "Pictures" / "air_canvas.png"
                destination.parent.mkdir(parents=True, exist_ok=True)
                self.canvas.save(destination)
            return output
        if self.active == "piano":
            return self.piano.update(hands, delta_time, raw_key)
        return self.render_selection()

    def render_selection(self) -> np.ndarray:
        output = np.full((720, 1280, 3), (14, 20, 30), dtype=np.uint8)
        cv2.rectangle(output, (0, 0), (1280, 100), (28, 38, 52), -1)
        cv2.putText(
            output,
            "CREATIVE STUDIO",
            (48, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.25,
            (245, 248, 255),
            3,
            cv2.LINE_AA,
        )
        cards = (
            ("AIR CANVAS", "C", "Draw with your hands", (55, 150, 255)),
            ("AIR PIANO", "P", "Play sampled piano notes", (255, 150, 90)),
            ("SETTINGS", "T", "Hand and instrument settings", (150, 205, 115)),
        )
        for index, (title, key, description, color) in enumerate(cards):
            left = 70 + index * 400
            cv2.rectangle(output, (left, 170), (left + 350, 510), (36, 46, 62), -1)
            cv2.rectangle(output, (left, 170), (left + 350, 510), color, 3)
            cv2.circle(output, (left + 175, 270), 62, color, -1, cv2.LINE_AA)
            cv2.putText(
                output,
                key,
                (left + 155, 292),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (25, 30, 38),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                output,
                title,
                (left + 32, 390),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.82,
                (245, 248, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                output,
                description,
                (left + 32, 430),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (190, 210, 225),
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            output,
            "C Canvas  P Piano  T settings  Esc Vision Playground",
            (48, 650),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (220, 235, 245),
            1,
            cv2.LINE_AA,
        )
        if self.settings_visible:
            cv2.rectangle(output, (430, 540), (850, 630), (48, 58, 74), -1)
            cv2.rectangle(output, (430, 540), (850, 630), (150, 205, 115), 2)
            cv2.putText(
                output,
                (
                    f"Hand smoothing {self.config.landmark_smoothing:.2f}"
                    f"  Confidence {self.config.gesture_confidence:.2f}"
                ),
                (450, 575),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (235, 245, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                output,
                (
                    f"Piano volume {int(self.config.piano_volume * 100)}%"
                    f"  Tempo {self.config.metronome_tempo}"
                    f"  Visualizer {'on' if self.config.visualizer else 'off'}"
                ),
                (450, 610),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (235, 245, 255),
                1,
                cv2.LINE_AA,
            )
        return output

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.canvas.close()
        self.piano.close()
        self.store.save(self.config)
