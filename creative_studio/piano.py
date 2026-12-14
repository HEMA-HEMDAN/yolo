import ctypes
import ctypes.util
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

try:
    import sounddevice as sd
except (ImportError, OSError):
    sd = None

from .config import StudioConfig
from .hand_interaction import SharedHandInteraction


WHITE_NOTES = ("C", "D", "E", "F", "G", "A", "B")
BLACK_AFTER = {"C": 1, "D": 3, "F": 6, "G": 8, "A": 10}


@dataclass(frozen=True, slots=True)
class PianoKey:
    note: int
    name: str
    is_black: bool
    left: int
    right: int
    top: int
    bottom: int


@dataclass(frozen=True, slots=True)
class RecordedNote:
    start_seconds: float
    duration_seconds: float
    note: int


class PianoSynth:
    """FluidSynth wrapper using a bundled or system SoundFont."""

    def __init__(
        self,
        soundfont_path: str | Path = "/usr/share/sounds/sf2/TimGM6mb.sf2",
        volume: float = 0.75,
    ):
        self.volume = min(1.0, max(0.0, volume))
        self.available = False
        self.error = ""
        self._library = None
        self._settings = None
        self._synth = None
        self._stream = None
        self._active_notes: set[int] = set()
        self.sustain = False
        self.sustained_notes: set[int] = set()

        library_name = ctypes.util.find_library("fluidsynth")
        if library_name is None:
            self.error = "FluidSynth library unavailable"
            return
        try:
            library = ctypes.CDLL(library_name)
            library.new_fluid_settings.restype = ctypes.c_void_p
            library.fluid_settings_setnum.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_double,
            ]
            library.new_fluid_synth.restype = ctypes.c_void_p
            library.new_fluid_synth.argtypes = [ctypes.c_void_p]
            library.delete_fluid_synth.argtypes = [ctypes.c_void_p]
            library.delete_fluid_settings.argtypes = [ctypes.c_void_p]
            library.fluid_synth_sfload.restype = ctypes.c_int
            library.fluid_synth_sfload.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_int,
            ]
            library.fluid_synth_noteon.restype = ctypes.c_int
            library.fluid_synth_noteon.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            library.fluid_synth_noteoff.restype = ctypes.c_int
            library.fluid_synth_noteoff.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
            ]
            library.fluid_synth_cc.restype = ctypes.c_int
            library.fluid_synth_cc.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            library.fluid_synth_all_sounds_off.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
            ]
            library.fluid_synth_write_float.restype = ctypes.c_int
            library.fluid_synth_write_float.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
            ]

            settings = library.new_fluid_settings()
            synth = library.new_fluid_synth(settings)
            if not settings or not synth:
                raise RuntimeError("Could not initialize FluidSynth")
            library.fluid_settings_setnum(
                settings,
                b"synth.sample-rate",
                ctypes.c_double(44100),
            )
            font_id = library.fluid_synth_sfload(
                synth,
                str(soundfont_path).encode("utf-8"),
                1,
            )
            if font_id < 0:
                library.delete_fluid_synth(synth)
                library.delete_fluid_settings(settings)
                raise RuntimeError(
                    f"Could not load SoundFont: {soundfont_path}"
                )
            self._library = library
            self._settings = settings
            self._synth = synth
            self.available = True
            self._start_output()
        except (OSError, RuntimeError, AttributeError) as error:
            self.error = str(error)
            self.available = False

    def _start_output(self) -> None:
        if sd is None:
            self.error = "sounddevice unavailable"
            self.available = False
            return
        try:
            self._stream = sd.OutputStream(
                samplerate=44100,
                channels=2,
                dtype="float32",
                blocksize=512,
                callback=self._callback,
                latency="low",
            )
            self._stream.start()
        except (OSError, RuntimeError, sd.PortAudioError if hasattr(sd, "PortAudioError") else OSError) as error:
            self.error = f"Audio output unavailable: {error}"
            self.available = False

    def _callback(
        self,
        outdata,
        frames,
        _time,
        _status,
    ) -> None:
        left = np.zeros(frames, dtype=np.float32)
        right = np.zeros(frames, dtype=np.float32)
        left_pointer = left.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        right_pointer = right.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        if self._library is not None and self._synth is not None:
            self._library.fluid_synth_write_float(
                self._synth,
                frames,
                left_pointer,
                0,
                1,
                right_pointer,
                0,
                1,
            )
        outdata[:, 0] = left * self.volume
        outdata[:, 1] = right * self.volume

    def set_volume(self, volume: float) -> None:
        self.volume = min(1.0, max(0.0, volume))

    def set_sustain(self, active: bool) -> None:
        self.sustain = active
        if self._library is not None and self._synth is not None:
            self._library.fluid_synth_cc(
                self._synth,
                0,
                64,
                127 if active else 0,
            )
        if not active:
            for note in tuple(self.sustained_notes):
                self.note_off(note)

    def note_on(self, note: int, velocity: int = 100) -> bool:
        if note < 0 or note > 127:
            return False
        if note in self._active_notes:
            return False
        self._active_notes.add(note)
        if self._library is not None and self._synth is not None:
            self._library.fluid_synth_noteon(
                self._synth,
                0,
                note,
                max(1, min(127, velocity)),
            )
        return True

    def note_off(self, note: int) -> bool:
        if note not in self._active_notes:
            return False
        self._active_notes.discard(note)
        if self.sustain:
            self.sustained_notes.add(note)
            return True
        self.sustained_notes.discard(note)
        if self._library is not None and self._synth is not None:
            self._library.fluid_synth_noteoff(self._synth, 0, note)
        return True

    def release_all(self) -> None:
        for note in tuple(self._active_notes):
            if self._library is not None and self._synth is not None:
                self._library.fluid_synth_noteoff(self._synth, 0, note)
        self._active_notes.clear()
        self.sustained_notes.clear()

    def close(self) -> None:
        self.release_all()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except (OSError, RuntimeError):
                pass
            self._stream = None
        if self._library is not None:
            if self._synth is not None:
                self._library.delete_fluid_synth(self._synth)
            if self._settings is not None:
                self._library.delete_fluid_settings(self._settings)
        self._library = None
        self._synth = None
        self._settings = None
        self.available = False


class PianoFallback:
    def __init__(self, *args, **kwargs) -> None:
        self.available = False
        self.error = "Piano unavailable: SoundFont unavailable"
        self.volume = kwargs.get("volume", 0.75)
        self.sustain = False

    def set_volume(self, volume: float) -> None:
        self.volume = volume

    def set_sustain(self, active: bool) -> None:
        self.sustain = active

    def note_on(self, note: int, velocity: int = 100) -> bool:
        return False

    def note_off(self, note: int) -> bool:
        return False

    def release_all(self) -> None:
        pass

    def close(self) -> None:
        pass


class AirPiano:
    def __init__(
        self,
        config: StudioConfig | None = None,
        instrument: object | None = None,
    ):
        self.config = config or StudioConfig()
        self.width = 1280
        self.height = 720
        self.keyboard_top = 250
        self.keyboard_bottom = 620
        self.octave_start = max(1, int(self.config.octave_start))
        self.octave_count = max(2, min(4, int(self.config.octave_count)))
        self.sustain = bool(self.config.sustain)
        self.volume = float(self.config.piano_volume)
        self.metronome_tempo = int(self.config.metronome_tempo)
        self.metronome_volume = float(self.config.metronome_volume)
        self.visualizer = bool(self.config.visualizer)
        self.recording = False
        self.playing = False
        self.record_started = 0.0
        self.playback_started = 0.0
        self.recorded: list[RecordedNote] = []
        self._held_key_starts: dict[int, float] = {}
        self._held_finger_notes: dict[tuple[str, int], int] = {}
        self._pressed_keys: set[int] = set()
        self._mouse_keys: set[int] = set()
        self._keyboard_pressed: set[int] = set()
        self._mouse_position: tuple[int, int] | None = None
        self._mouse_down = False
        self._next_metronome = 0.0
        self.visual_events: list[tuple[float, int]] = []
        self.tracking_status = "Waiting"
        self.gesture_status = "No hand"
        self.interaction = SharedHandInteraction(
            smoothing=self.config.landmark_smoothing,
            pinch_threshold=self.config.pinch_threshold,
            pinch_release_threshold=self.config.pinch_release_threshold,
            confidence_threshold=self.config.gesture_confidence,
            preferred_hand=self.config.left_right_preference,
        )
        self.instrument = instrument or PianoSynth(volume=self.volume)
        if hasattr(self.instrument, "set_volume"):
            self.instrument.set_volume(self.volume)
        if hasattr(self.instrument, "set_sustain"):
            self.instrument.set_sustain(self.sustain)
        self.exit_requested = False

    def set_mouse_position(self, position: tuple[int, int] | None) -> None:
        self._mouse_position = position

    def set_mouse_down(self, active: bool) -> None:
        self._mouse_down = active

    def build_keys(self) -> tuple[PianoKey, ...]:
        keys: list[PianoKey] = []
        white_count = 7 * self.octave_count
        white_width = self.width // white_count
        white_index = 0
        for octave in range(self.octave_start, self.octave_start + self.octave_count):
            for name in WHITE_NOTES:
                midi = 12 * (octave + 1) + {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[name]
                left = white_index * white_width
                right = self.width if white_index == white_count - 1 else (white_index + 1) * white_width
                keys.append(
                    PianoKey(
                        midi,
                        f"{name}{octave}",
                        False,
                        left,
                        right,
                        self.keyboard_top,
                        self.keyboard_bottom,
                    )
                )
                white_index += 1
        white_keys = tuple(keys)
        black_names = (("C#", 1), ("D#", 3), ("F#", 6), ("G#", 8), ("A#", 10))
        for octave in range(self.octave_start, self.octave_start + self.octave_count):
            for black_name, semitone in black_names:
                previous_white_index = (
                    (octave - self.octave_start) * 7
                    + {"C": 0, "D": 1, "F": 3, "G": 4, "A": 5}[black_name[0]]
                )
                left = previous_white_index * white_width + int(white_width * 0.78)
                right = left + int(white_width * 0.44)
                midi = 12 * (octave + 1) + semitone
                keys.append(
                    PianoKey(
                        midi,
                        f"{black_name}{octave}",
                        True,
                        int(left),
                        int(right),
                        self.keyboard_top,
                        int(self.keyboard_top + (self.keyboard_bottom - self.keyboard_top) * 0.58),
                    )
                )
        return tuple(keys)

    def key_at(self, x: int, y: int) -> PianoKey | None:
        keys = self.build_keys()
        for key in sorted(keys, key=lambda item: item.is_black, reverse=True):
            if key.left <= x <= key.right and key.top <= y <= key.bottom:
                return key
        return None

    def note_on(self, key: PianoKey, source: str) -> None:
        if key.note in self._pressed_keys:
            return
        started = time.monotonic()
        self._pressed_keys.add(key.note)
        self._held_key_starts[key.note] = started
        self.instrument.note_on(key.note)
        self.visual_events.append((started, key.note))
        if self.recording:
            pass

    def note_off(self, key: PianoKey, source: str) -> None:
        if key.note not in self._pressed_keys:
            return
        started = self._held_key_starts.pop(key.note, time.monotonic())
        self._pressed_keys.discard(key.note)
        self.instrument.note_off(key.note)
        if self.recording:
            duration = max(0.01, time.monotonic() - started)
            self.recorded.append(
                RecordedNote(
                    start_seconds=max(0.0, started - self.record_started),
                    duration_seconds=duration,
                    note=key.note,
                )
            )

    def update(
        self,
        hands: Sequence[object],
        delta_time: float,
        raw_key: int = -1,
    ) -> np.ndarray:
        now = time.monotonic()
        states, events = self.interaction.update(
            hands,
            self.width,
            self.height,
            delta_time,
            now,
        )
        if not states:
            self.tracking_status = "Lost"
            self.gesture_status = "No hand"
            self._release_hand_notes()
        else:
            self.tracking_status = f"{len(states)} hand(s)"
            self.gesture_status = " / ".join(
                f"{state.side}: {state.gesture}" for state in states
            )
            active_finger_notes: set[tuple[str, int]] = set()
            for state in states:
                for finger_index, (x, y) in enumerate(state.fingertip_positions):
                    key = self.key_at(int(x), int(y))
                    source_key = (state.side, finger_index)
                    if key is None:
                        old_note = self._held_finger_notes.pop(source_key, None)
                        if old_note is not None:
                            old_key = next(
                                (item for item in self.build_keys() if item.note == old_note),
                                None,
                            )
                            if old_key is not None:
                                self.note_off(old_key, f"{state.side}-{finger_index}")
                        continue
                    active_finger_notes.add(source_key)
                    old_note = self._held_finger_notes.get(source_key)
                    if old_note != key.note:
                        if old_note is not None:
                            old_key = next(
                                (item for item in self.build_keys() if item.note == old_note),
                                None,
                            )
                            if old_key is not None:
                                self.note_off(old_key, f"{state.side}-{finger_index}")
                        self._held_finger_notes[source_key] = key.note
                        self.note_on(key, f"{state.side}-{finger_index}")
            for source_key in tuple(self._held_finger_notes):
                if source_key not in active_finger_notes:
                    old_note = self._held_finger_notes.pop(source_key)
                    old_key = next(
                        (item for item in self.build_keys() if item.note == old_note),
                        None,
                    )
                    if old_key is not None:
                        self.note_off(old_key, "tracking")

        if self._mouse_down and self._mouse_position is not None:
            key = self.key_at(*self._mouse_position)
            if key is not None:
                if key.note not in self._mouse_keys:
                    self._mouse_keys.add(key.note)
                    self.note_on(key, "mouse")
        else:
            for note in tuple(self._mouse_keys):
                key = next((item for item in self.build_keys() if item.note == note), None)
                if key is not None:
                    self.note_off(key, "mouse")
                self._mouse_keys.discard(note)

        keyboard_notes = {
            ord("a"): 60,
            ord("w"): 61,
            ord("s"): 62,
            ord("e"): 63,
            ord("d"): 64,
            ord("f"): 65,
            ord("t"): 66,
            ord("g"): 67,
            ord("y"): 68,
            ord("h"): 69,
            ord("u"): 70,
            ord("j"): 71,
            ord("k"): 72,
            ord("o"): 73,
            ord("l"): 74,
        }
        if raw_key in keyboard_notes:
            key_note = keyboard_notes[raw_key]
            if key_note not in self._pressed_keys:
                key = next((item for item in self.build_keys() if item.note == key_note), None)
                if key is not None:
                    self.note_on(key, "keyboard")
                    self._keyboard_pressed.add(key_note)
        elif raw_key == -1:
            for key_note in tuple(self._keyboard_pressed):
                key = next((item for item in self.build_keys() if item.note == key_note), None)
                if key is not None:
                    self.note_off(key, "keyboard")
                self._keyboard_pressed.discard(key_note)

        if raw_key in (ord("["),):
            self.octave_start = max(1, self.octave_start - 1)
        if raw_key in (ord("]"),):
            self.octave_start = min(7 - self.octave_count, self.octave_start + 1)
        if raw_key in (ord("r"), ord("R")):
            self.toggle_recording(now)
        if raw_key in (ord("p"), ord("P")):
            self.start_playback(now)
        if raw_key in (ord("x"), ord("X")):
            self.clear_recording()
        if raw_key in (ord("s"), ord("S")):
            self.toggle_sustain()

        self._update_metronome(now)
        self._update_playback(now)
        self.visual_events = [
            event for event in self.visual_events if now - event[0] < 1.2
        ]
        return self.render()

    def _release_hand_notes(self) -> None:
        for source_key in tuple(self._held_finger_notes):
            note = self._held_finger_notes.pop(source_key)
            key = next((item for item in self.build_keys() if item.note == note), None)
            if key is not None:
                self.note_off(key, "tracking-loss")

    def toggle_recording(self, now: float | None = None) -> None:
        if not self.recording:
            self.recorded.clear()
            self.record_started = time.monotonic() if now is None else now
            self.recording = True
        else:
            self.recording = False

    def clear_recording(self) -> None:
        self.recorded.clear()
        self.playing = False
        self._pressed_keys.clear()
        self.instrument.release_all()

    def start_playback(self, now: float | None = None) -> None:
        if not self.recorded:
            return
        self.playback_started = time.monotonic() if now is None else now
        self.playing = True
        self._playback_index = 0
        self._playback_on: set[int] = set()

    def _update_playback(self, now: float) -> None:
        if not self.playing:
            return
        elapsed = now - self.playback_started
        if not hasattr(self, "_playback_index"):
            self._playback_index = 0
        while self._playback_index < len(self.recorded):
            event = self.recorded[self._playback_index]
            if event.start_seconds > elapsed:
                break
            key = next((item for item in self.build_keys() if item.note == event.note), None)
            if key is not None:
                self.note_on(key, "playback")
                self._playback_on.add(event.note)
            self._playback_index += 1
        for note in tuple(getattr(self, "_playback_on", ())):
            started = next(
                (
                    event
                    for event in self.recorded
                    if event.note == note
                    and event.start_seconds <= elapsed
                ),
                None,
            )
            if started is not None and elapsed >= started.start_seconds + started.duration_seconds:
                key = next((item for item in self.build_keys() if item.note == note), None)
                if key is not None:
                    self.note_off(key, "playback")
                self._playback_on.discard(note)
        if elapsed > (
            max(event.start_seconds + event.duration_seconds for event in self.recorded)
            + 0.2
        ):
            self.playing = False

    def toggle_sustain(self) -> bool:
        self.sustain = not self.sustain
        self.instrument.set_sustain(self.sustain)
        return self.sustain

    def set_volume(self, volume: float) -> None:
        self.volume = min(1.0, max(0.0, volume))
        self.instrument.set_volume(self.volume)

    def _update_metronome(self, now: float) -> None:
        if self._next_metronome == 0:
            self._next_metronome = now + 60 / max(30, self.metronome_tempo)
        if now >= self._next_metronome:
            self._next_metronome = now + 60 / max(30, self.metronome_tempo)

    def render(self) -> np.ndarray:
        output = np.full((self.height, self.width, 3), (18, 24, 34), dtype=np.uint8)
        cv2.rectangle(output, (0, 0), (self.width, 110), (32, 42, 54), -1)
        cv2.putText(
            output,
            "AIR PIANO",
            (24, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (245, 248, 255),
            2,
            cv2.LINE_AA,
        )
        instrument_status = (
            "SoundFont piano"
            if getattr(self.instrument, "available", False)
            else getattr(self.instrument, "error", "Piano unavailable")
        )
        cv2.putText(
            output,
            (
                f"{instrument_status}  |  Hands: {self.tracking_status}"
                f"  |  Gesture: {self.gesture_status}"
            ),
            (24, 82),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (170, 220, 245),
            1,
            cv2.LINE_AA,
        )

        keys = self.build_keys()
        for key in sorted(keys, key=lambda item: item.is_black):
            pressed = key.note in self._pressed_keys
            if key.is_black:
                color = (80, 235, 255) if pressed else (26, 28, 32)
                cv2.rectangle(output, (key.left, key.top), (key.right, key.bottom), color, -1)
                cv2.rectangle(output, (key.left, key.top), (key.right, key.bottom), (100, 105, 110), 2)
            else:
                color = (120, 220, 255) if pressed else (238, 236, 226)
                cv2.rectangle(output, (key.left, key.top), (key.right, key.bottom), color, -1)
                cv2.rectangle(output, (key.left, key.top), (key.right, key.bottom), (74, 78, 82), 2)
                name = key.name
                cv2.putText(
                    output,
                    name,
                    (key.left + 8, key.bottom - 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (45, 45, 45),
                    1,
                    cv2.LINE_AA,
                )

        if self.visualizer:
            now = time.monotonic()
            active = [
                note for stamp, note in self.visual_events if now - stamp < 1.2
            ]
            bar_width = max(4, self.width // 72)
            for index in range(72):
                note = 48 + index
                magnitude = 0.12
                if note in active:
                    magnitude = 0.8
                height = int(80 * magnitude)
                cv2.rectangle(
                    output,
                    (index * bar_width, 245 - height),
                    ((index + 1) * bar_width - 2, 245),
                    (80, 120 + (index * 2) % 135, 255),
                    -1,
                )
        cv2.putText(
            output,
            (
                f"Octave {self.octave_start}-{self.octave_start + self.octave_count - 1}"
                f"  Sustain {'ON' if self.sustain else 'OFF'}"
                f"  Volume {int(self.volume * 100)}%"
                f"  Recording {'ON' if self.recording else 'OFF'}"
                f"  Playback {'ON' if self.playing else 'OFF'}"
            ),
            (24, 680),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (230, 240, 250),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            output,
            "[ ] octave  S sustain  R record  P playback  X clear  M mute  Esc studio",
            (24, 706),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (190, 220, 235),
            1,
            cv2.LINE_AA,
        )
        return output

    def close(self) -> None:
        self.interaction.reset()
        self.instrument.release_all()
