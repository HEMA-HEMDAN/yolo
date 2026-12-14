from dataclasses import dataclass
import math
from pathlib import Path
import struct
import tempfile
import time
import wave
from typing import Any


@dataclass(slots=True)
class AudioSettings:
    master: float = 0.7
    effects: float = 0.7
    ambient: float = 0.12
    music: float = 0.06
    muted: bool = False


_SOUND_SPECS = {
    "ambient": (74.0, 78.0, 2.0, "ambient", "ambient", 0.0),
    "music": (220.0, 294.0, 1.2, "music", "music", 0.0),
    "footstep": (115.0, 72.0, 0.075, "noise", "effects", 0.11),
    "jump": (260.0, 620.0, 0.18, "tone", "effects", 0.18),
    "land": (95.0, 48.0, 0.14, "noise", "effects", 0.14),
    "grab": (420.0, 680.0, 0.12, "tone", "effects", 0.1),
    "release": (520.0, 240.0, 0.16, "tone", "effects", 0.12),
    "impact": (150.0, 56.0, 0.2, "noise", "effects", 0.1),
    "pickup": (560.0, 920.0, 0.24, "tone", "effects", 0.2),
    "creature_idle": (290.0, 360.0, 0.22, "tone", "effects", 0.8),
    "creature_hit": (220.0, 90.0, 0.28, "tone", "effects", 0.35),
    "mission": (440.0, 880.0, 0.42, "tone", "effects", 0.6),
    "ui": (680.0, 540.0, 0.07, "tone", "effects", 0.08),
}


class AudioManager:
    """Generates small WAV cues and centralizes playback and volume control."""

    def __init__(self, base: Any, settings: AudioSettings | None = None):
        self.settings = settings or AudioSettings()
        self._base = base
        self._temporary_directory = tempfile.TemporaryDirectory(
            prefix="virtual-house-audio-"
        )
        self._sounds: dict[str, Any] = {}
        self._last_played: dict[str, float] = {}
        self._play_counts: dict[str, int] = {}
        self.unavailable: list[str] = []
        directory = Path(self._temporary_directory.name)
        for name, (start, end, duration, waveform, _, _) in _SOUND_SPECS.items():
            path = directory / f"{name}.wav"
            self._write_wave(path, start, end, duration, waveform)
            sound = base.loader.loadSfx(str(path))
            if sound is None:
                self.unavailable.append(name)
            else:
                self._sounds[name] = sound
        for name in ("ambient", "music"):
            sound = self._sounds.get(name)
            if sound is not None:
                sound.setLoop(True)
                self._set_volume(name)
                sound.play()

    def play(self, event: str, now: float | None = None) -> bool:
        sound = self._sounds.get(event)
        spec = _SOUND_SPECS.get(event)
        if sound is None or spec is None or self.settings.muted:
            return False
        timestamp = time.monotonic() if now is None else now
        cooldown = spec[5]
        if timestamp - self._last_played.get(event, -math.inf) < cooldown:
            return False
        self._last_played[event] = timestamp
        count = self._play_counts.get(event, 0)
        self._play_counts[event] = count + 1
        sound.stop()
        sound.setPlayRate(0.94 + (count % 4) * 0.04)
        self._set_volume(event)
        sound.play()
        return True

    def set_master_volume(self, value: float) -> None:
        self.settings.master = min(1.0, max(0.0, value))
        self._refresh_volumes()

    def set_effects_volume(self, value: float) -> None:
        self.settings.effects = min(1.0, max(0.0, value))
        self._refresh_volumes()

    def set_ambient_volume(self, value: float) -> None:
        self.settings.ambient = min(1.0, max(0.0, value))
        self._refresh_volumes()

    def set_music_volume(self, value: float) -> None:
        self.settings.music = min(1.0, max(0.0, value))
        self._refresh_volumes()

    def toggle_mute(self) -> bool:
        self.settings.muted = not self.settings.muted
        self._refresh_volumes()
        return self.settings.muted

    def close(self) -> None:
        for sound in self._sounds.values():
            sound.stop()
        self._sounds.clear()
        self._temporary_directory.cleanup()

    def _refresh_volumes(self) -> None:
        for event in self._sounds:
            self._set_volume(event)

    def _set_volume(self, event: str) -> None:
        sound = self._sounds.get(event)
        if sound is None:
            return
        category = _SOUND_SPECS[event][4]
        category_volume = getattr(self.settings, category)
        volume = 0.0 if self.settings.muted else self.settings.master * category_volume
        sound.setVolume(volume)

    @staticmethod
    def _write_wave(
        path: Path,
        start_frequency: float,
        end_frequency: float,
        duration: float,
        waveform: str,
    ) -> None:
        sample_rate = 22050
        sample_count = int(sample_rate * duration)
        frames = bytearray()
        phase = 0.0
        for index in range(sample_count):
            progress = index / max(1, sample_count - 1)
            frequency = start_frequency + (end_frequency - start_frequency) * progress
            phase += math.tau * frequency / sample_rate
            envelope = min(1.0, index / (sample_rate * 0.015))
            envelope *= max(0.0, 1.0 - progress) ** 1.4
            if waveform == "noise":
                signal = math.sin(phase) * (0.65 + 0.35 * math.sin(index * 1.71))
            elif waveform == "ambient":
                signal = math.sin(phase) * 0.28 + math.sin(phase * 1.47) * 0.12
                envelope = 0.35
            elif waveform == "music":
                signal = math.sin(phase) * 0.25 + math.sin(phase * 1.5) * 0.08
                envelope = 0.32
            else:
                signal = math.sin(phase)
            sample = int(max(-1.0, min(1.0, signal * envelope * 0.35)) * 32767)
            frames.extend(struct.pack("<h", sample))
        with wave.open(str(path), "wb") as audio_file:
            audio_file.setnchannels(1)
            audio_file.setsampwidth(2)
            audio_file.setframerate(sample_rate)
            audio_file.writeframes(frames)
