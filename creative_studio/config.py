import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(slots=True)
class StudioConfig:
    hand_sensitivity: float = 1.0
    landmark_smoothing: float = 0.55
    gesture_confidence: float = 0.62
    pinch_threshold: float = 0.34
    pinch_release_threshold: float = 0.52
    left_right_preference: str = "Right"
    mirrored_drawing: bool = False
    brush_size: int = 14
    brush_name: str = "Standard"
    canvas_style: str = "Classic"
    default_color: tuple[int, int, int] = (255, 200, 80)
    effects_intensity: float = 0.6
    piano_volume: float = 0.75
    octave_start: int = 3
    octave_count: int = 3
    sustain: bool = False
    metronome_tempo: int = 100
    metronome_volume: float = 0.35
    visualizer: bool = True


class StudioSettingsStore:
    def __init__(self, path: Path | None = None):
        self.path = path or (
            Path.home() / ".vision_playground" / "creative_studio.json"
        )

    def load(self) -> StudioConfig:
        if not self.path.is_file():
            return StudioConfig()
        try:
            values = json.loads(self.path.read_text(encoding="utf-8"))
            config = StudioConfig(**{
                key: value
                for key, value in values.items()
                if key in StudioConfig.__dataclass_fields__
            })
            config.default_color = tuple(config.default_color)
            return config
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return StudioConfig()

    def save(self, config: StudioConfig) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            data = asdict(config)
            data["default_color"] = list(data["default_color"])
            self.path.write_text(
                json.dumps(data, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass
