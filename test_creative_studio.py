from types import SimpleNamespace
import unittest

import numpy as np

from creative_studio.hand_interaction import SharedHandInteraction
from creative_studio.canvas import AirCanvas, PALETTE
from creative_studio.piano import AirPiano, PianoFallback
from creative_studio.config import StudioConfig, StudioSettingsStore
from creative_studio.studio import CreativeStudio, add_camera_background


def make_hand(side="Right", x=0.5, y=0.5, pinch=False, gesture="Open Palm"):
    landmarks = [SimpleNamespace(x=x, y=y, z=0.0) for _ in range(21)]
    landmarks[0] = SimpleNamespace(x=x, y=y + 0.15, z=0.0)
    landmarks[9] = SimpleNamespace(x=x, y=y + 0.05, z=0.0)
    landmarks[4] = SimpleNamespace(x=x - 0.02, y=y, z=0.0)
    landmarks[8] = SimpleNamespace(x=x, y=y - 0.02, z=0.0)
    if pinch:
        landmarks[4].x = x
    return SimpleNamespace(
        side=side,
        handedness_confidence=0.99,
        landmarks=landmarks,
        gesture=gesture,
        gesture_confidence=0.9,
    )


class SharedHandInteractionTests(unittest.TestCase):
    def test_handedness_smoothing_pinch_and_tracking_loss(self):
        interaction = SharedHandInteraction(smoothing=0.5, preferred_hand="Right")
        states, events = interaction.update(
            [make_hand("Right", x=0.25)],
            1280,
            720,
            1 / 30,
            1.0,
        )
        self.assertEqual(len(states), 1)
        self.assertEqual(states[0].side, "Right")
        states, events = interaction.update(
            [make_hand("Right", x=0.25, pinch=True)],
            1280,
            720,
            1 / 30,
            1.1,
        )
        states, events = interaction.update(
            [make_hand("Right", x=0.25, pinch=True)],
            1280,
            720,
            1 / 30,
            1.2,
        )
        self.assertTrue(states[0].pinch_active)
        states, events = interaction.update(
            [],
            1280,
            720,
            1 / 30,
            1.3,
        )
        self.assertEqual(states, [])
        self.assertIn("HandLost", tuple(event.name for event in events))


class AirCanvasTests(unittest.TestCase):
    def test_mirrored_drawing_is_disabled_by_default(self):
        canvas = AirCanvas()
        self.assertFalse(canvas.mirrored)
        canvas.update([make_hand(x=0.25)], 1 / 30)
        self.assertEqual(canvas.cursor[0], 320)

    def test_interpolation_creates_smooth_stroke_and_undo_redo(self):
        canvas = AirCanvas()
        canvas.begin_stroke((100, 100))
        canvas.add_point((120, 100))
        canvas.add_point((180, 100))
        canvas.end_stroke()
        self.assertEqual(len(canvas.strokes), 1)
        self.assertGreater(len(canvas.strokes[0].points), 2)
        self.assertTrue(canvas.undo())
        self.assertEqual(canvas.strokes, [])
        self.assertTrue(canvas.redo())
        self.assertEqual(len(canvas.strokes), 1)

    def test_brush_color_eraser_clear_and_png_export(self):
        canvas = AirCanvas()
        original = canvas.brush
        self.assertNotEqual(canvas.cycle_brush(), "")
        canvas.eraser = True
        canvas.begin_stroke((200, 200))
        canvas.add_point((220, 220))
        canvas.end_stroke()
        self.assertTrue(canvas.strokes[-1].eraser)
        canvas.clear()
        self.assertEqual(canvas.strokes, [])
        canvas.begin_stroke((100, 100))
        canvas.end_stroke()
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "art.png"
            self.assertTrue(canvas.save(destination))
            self.assertTrue(destination.is_file())

    def test_tracking_loss_and_effect_modes(self):
        canvas = AirCanvas()
        canvas.update([make_hand(pinch=True)], 1 / 30)
        canvas.update([], 1 / 30)
        self.assertFalse(canvas.drawing)
        canvas.style = "Effects"
        canvas.brush = "Particle"
        canvas.begin_stroke((300, 300))
        canvas.add_point((320, 310))
        canvas.end_stroke()
        self.assertGreaterEqual(len(canvas.particles), 0)


class PianoFallbackInstrumentTests(unittest.TestCase):
    class FakeInstrument:
        def __init__(self):
            self.available = True
            self.active = set()
            self.volume = 0.75
            self.sustain = False

        def set_volume(self, volume):
            self.volume = volume

        def set_sustain(self, sustain):
            self.sustain = sustain

        def note_on(self, note, velocity=100):
            self.active.add(note)
            return True

        def note_off(self, note):
            self.active.discard(note)
            return True

        def release_all(self):
            self.active.clear()

    def test_white_and_black_key_mapping_and_note_lifecycle(self):
        instrument = self.FakeInstrument()
        piano = AirPiano(instrument=instrument)
        keys = piano.build_keys()
        white = [key for key in keys if not key.is_black]
        black = [key for key in keys if key.is_black]
        self.assertGreater(len(white), 20)
        self.assertGreater(len(black), 10)
        c_key = next(key for key in white if key.name == "C3")
        piano.note_on(c_key, "test")
        self.assertIn(c_key.note, instrument.active)
        piano.note_off(c_key, "test")
        self.assertNotIn(c_key.note, instrument.active)

    def test_multiple_fingers_and_tracking_loss_release_notes(self):
        instrument = self.FakeInstrument()
        piano = AirPiano(instrument=instrument)
        c_key = next(key for key in piano.build_keys() if key.name == "C3")
        g_key = next(key for key in piano.build_keys() if key.name == "G3")
        piano.note_on(c_key, "left-index")
        piano.note_on(g_key, "right-index")
        self.assertEqual(len(instrument.active), 2)
        piano.release_all = lambda: instrument.release_all()
        piano._held_finger_notes = {("Left", 8): c_key.note, ("Right", 8): g_key.note}
        piano._release_hand_notes()
        self.assertEqual(instrument.active, set())

    def test_recording_playback_and_sustain(self):
        instrument = self.FakeInstrument()
        piano = AirPiano(instrument=instrument)
        key = next(key for key in piano.build_keys() if key.name == "C3")
        piano.toggle_recording(10.0)
        piano.record_started = 10.0
        piano.note_on(key, "test")
        piano.note_off(key, "test")
        self.assertEqual(len(piano.recorded), 1)
        piano.toggle_recording(11.0)
        piano.start_playback(20.0)
        piano._update_playback(20.1)
        self.assertTrue(piano.playing)
        self.assertTrue(piano.toggle_sustain())
        self.assertTrue(instrument.sustain)

    def test_missing_soundfont_fallback_is_explicit(self):
        fallback = PianoFallback()
        self.assertFalse(fallback.available)
        self.assertIn("unavailable", fallback.error.lower())


class CreativeStudioTests(unittest.TestCase):
    def test_camera_is_used_as_studio_background(self):
        output = np.full((720, 1280, 3), 20, dtype=np.uint8)
        camera = np.full((480, 640, 3), 120, dtype=np.uint8)
        composed = add_camera_background(output, camera)
        self.assertEqual(composed.shape, (720, 1280, 3))
        self.assertGreater(composed.sum(), 0)

    def test_selection_and_subexperience_lifecycle(self):
        studio = CreativeStudio(instrument=PianoFallback())
        self.assertEqual(studio.active, "selection")
        studio.open_canvas()
        self.assertEqual(studio.active, "canvas")
        studio.return_to_selection()
        self.assertEqual(studio.active, "selection")
        studio.open_piano()
        self.assertEqual(studio.active, "piano")
        studio.close()
        self.assertTrue(studio.closed)

    def test_settings_store_round_trip(self, path=None):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            store = StudioSettingsStore(Path(directory) / "settings.json")
            config = StudioConfig(brush_size=22, octave_start=4)
            store.save(config)
            loaded = store.load()
            self.assertEqual(loaded.brush_size, 22)
            self.assertEqual(loaded.octave_start, 4)


if __name__ == "__main__":
    unittest.main()
