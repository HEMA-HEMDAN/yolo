from threading import Event
from types import SimpleNamespace
import time
import unittest
import os
from unittest.mock import MagicMock

import numpy as np
from panda3d.core import Vec3

from hand_tracking import HandTrackingFrame
from virtual_house.house import HouseObject, VirtualHouse
from virtual_house.interaction import (
    HandMapper,
    MappedHand,
    PinchDebouncer,
    PinchEvent,
    PunchEvent,
)
from virtual_house.creatures import CreatureBrain, CreatureState
from virtual_house.gameplay import HouseGameState
from virtual_house.player import (
    PlayerCollider,
    PlayerConfig,
    apply_mouse_look,
    movement_delta,
    resolve_movement,
)
from virtual_house.tracking import AsyncHandTracker


def make_hand(side: str, x: float = 0.5, pinch: bool = True):
    landmarks = [SimpleNamespace(x=x, y=0.5, z=0.0) for _ in range(21)]
    landmarks[0] = SimpleNamespace(x=x, y=0.7, z=0.0)
    landmarks[9] = SimpleNamespace(x=x, y=0.55, z=0.0)
    offset = 0.01 if pinch else 0.1
    landmarks[4] = SimpleNamespace(x=x - offset, y=0.5, z=0.0)
    landmarks[8] = SimpleNamespace(x=x + offset, y=0.5, z=0.0)
    return SimpleNamespace(side=side, landmarks=landmarks)


class HandMappingTests(unittest.TestCase):
    def test_punch_requires_forward_velocity_and_cooldown(self):
        mapper = HandMapper(smoothing=1.0)
        history = []
        for x in (0.5, 0.55, 0.62, 0.72, 0.84, 0.98):
            landmarks = [SimpleNamespace(x=x, y=0.5, z=0.0) for _ in range(21)]
            landmarks[0] = SimpleNamespace(x=x, y=0.7, z=0.0)
            landmarks[9] = SimpleNamespace(x=x, y=0.55, z=0.0)
            landmarks[4] = SimpleNamespace(x=x - 0.1, y=0.5, z=0.0)
            landmarks[8] = SimpleNamespace(x=x + 0.1, y=0.5, z=0.0)
            hand = SimpleNamespace(side="Right", landmarks=landmarks)
            mapped, _ = mapper.map_hands(
                [hand],
                (0.0, 0.0, 1.65),
                0.0,
                1 / 30,
            )
            history.append(mapped[0].punch.triggered)
        self.assertIn(True, history)

    def test_pinch_debounce_requires_confirmed_transition(self):
        pinch = PinchDebouncer(confirm_frames=2)
        self.assertFalse(pinch.update(0.2).started)
        self.assertTrue(pinch.update(0.2).started)
        self.assertTrue(pinch.update(0.7).active)
        self.assertTrue(pinch.update(0.7).released)

    def test_mapping_preserves_handedness_and_mirrored_screen_direction(self):
        mapper = HandMapper(smoothing=1.0)
        mapped, lost = mapper.map_hands(
            [make_hand("Left", 0.25), make_hand("Right", 0.75)],
            (1.0, 2.0, 1.65),
            0.0,
            1 / 30,
        )
        self.assertEqual(lost, ())
        by_side = {hand.side: hand for hand in mapped}
        self.assertEqual(set(by_side), {"Left", "Right"})
        self.assertLess(by_side["Left"].index_tip[0], by_side["Right"].index_tip[0])

    def test_tracking_loss_resets_pinch_and_reports_missing_side(self):
        mapper = HandMapper(smoothing=1.0)
        mapper.map_hands([make_hand("Right")], (0, 0, 1.65), 0, 1 / 30)
        mapped, lost = mapper.map_hands([], (0, 0, 1.65), 0, 1 / 30)
        self.assertEqual(mapped, [])
        self.assertEqual(lost, ("Right",))
        recovered, lost = mapper.map_hands(
            [make_hand("Right", pinch=False)],
            (0, 0, 1.65),
            0,
            1 / 30,
        )
        self.assertFalse(recovered[0].pinch.active)
        self.assertEqual(lost, ())


class CreatureAndGameTests(unittest.TestCase):
    def test_creature_hit_reacts_and_recovers(self):
        brain = CreatureBrain(name="Buddy")
        brain.hit((1.0, 0.0), 6.0)
        self.assertEqual(brain.state, CreatureState.HIT)
        directive = brain.update((0.0, 0.0, 0.48), (1.0, 0.0, 1.65), 0.1)
        self.assertEqual(directive.state, CreatureState.HIT)
        self.assertGreater(directive.velocity[0], 0)

    def test_creature_brain_runner_escapes_close_player(self):
        brain = CreatureBrain(name="Runner")
        directive = brain.update((3.0, 3.0, 0.48), (2.0, 3.0, 1.65), 0.1)
        self.assertEqual(directive.state, CreatureState.ESCAPE)
        self.assertGreater(directive.velocity[0], 0)

    def test_house_mission_collectibles_and_completion(self):
        game = HouseGameState(mission_index=1)
        for index in range(5):
            self.assertTrue(game.collect_star(f"star-{index}"))
        self.assertFalse(game.collect_star("star-0"))
        self.assertEqual(game.score, 500)
        self.assertEqual(game.mission_index, 2)
        self.assertEqual(game.mission, "Catch the Runner")

        self.assertTrue(game.catch_runner())
        self.assertFalse(game.catch_runner())

    def test_throw_and_free_roam_progress(self):
        game = HouseGameState(mission_index=3)
        game.record_throw()
        game.record_throw()
        game.record_throw()
        self.assertGreaterEqual(game.throws, 3)
        self.assertEqual(game.mission_index, 4)


class PlayerMovementTests(unittest.TestCase):
    def test_mouse_look_uses_sensitivity_in_both_axes_and_inverts_y(self):
        heading, pitch = apply_mouse_look(0.0, 0.0, 10.0, 10.0, 0.2)
        self.assertAlmostEqual(heading, -2.0)
        self.assertAlmostEqual(pitch, -2.0)
        _, inverted_pitch = apply_mouse_look(
            0.0,
            0.0,
            10.0,
            10.0,
            0.2,
            invert_y=True,
        )
        self.assertAlmostEqual(inverted_pitch, 2.0)
        _, clamped_pitch = apply_mouse_look(0.0, 77.0, 0.0, -20.0, 1.0)
        self.assertEqual(clamped_pitch, 78.0)

    def test_wasd_diagonal_movement_is_normalized_and_sprint_scales_speed(self):
        normal = movement_delta(("w", "d"), 0, 1.0)
        sprint = movement_delta(("w", "d", "shift"), 0, 1.0)
        self.assertAlmostEqual(np.hypot(*normal), 3.2)
        self.assertAlmostEqual(np.hypot(*sprint), 3.2 * 1.7)

    def test_player_cannot_cross_wall_or_world_bounds(self):
        config = PlayerConfig(radius=0.3)
        colliders = [PlayerCollider(1.0, 0.0, 0.15, 2.0)]
        x, _ = resolve_movement(0.0, 0.0, 2.0, 0.0, colliders, config)
        self.assertLessEqual(x, 0.56)
        x, _ = resolve_movement(4.5, 0.0, 3.0, 0.0, (), config)
        self.assertEqual(x, config.maximum_x)


class FakeNode:
    def __init__(self, position):
        self.position = Vec3(*position)
        self.highlighted = False

    def getPos(self, relative):
        if relative is None:
            raise ValueError("A coordinate space is required.")
        return Vec3(self.position)

    def setPos(self, *args):
        self.position = Vec3(args[-1])

    def setColorScale(self, *color):
        self.highlighted = bool(color)

    def clearColorScale(self):
        self.highlighted = False


class HouseInteractionTests(unittest.TestCase):
    def make_house(self):
        house = VirtualHouse.__new__(VirtualHouse)
        house.base = SimpleNamespace(render=object())
        house.objects = [
            HouseObject(
                "Mug",
                FakeNode((0.0, 0.0, 1.0)),
                0.8,
                "prop",
                velocity=Vec3(0, 0, 0),
            )
        ]
        house._selected = None
        house._grabbed = None
        house._grabbed_side = None
        house._grab_offset = None
        house._grab_history = []
        house._keyboard_grabbed = False
        house.status = SimpleNamespace(setText=MagicMock())
        return house

    @staticmethod
    def mapped_hand(
        x: float,
        pinch: PinchEvent,
        side: str = "Right",
    ) -> MappedHand:
        points = tuple((x, 0.0, 1.0) for _ in range(21))
        return MappedHand(side, points, pinch)

    def test_pinched_object_moves_and_release_estimates_throw(self):
        house = self.make_house()
        item = house.objects[0]
        house._update_interactions(
            [self.mapped_hand(0.0, PinchEvent(active=True, started=True))],
            (),
            1 / 30,
        )
        self.assertIs(house._grabbed, item)
        house._update_interactions(
            [self.mapped_hand(0.2, PinchEvent(active=True))],
            (),
            1 / 30,
        )
        self.assertGreater(item.node.position.x, 0.1)
        house._update_interactions(
            [self.mapped_hand(0.2, PinchEvent(active=False, released=True))],
            (),
            1 / 30,
        )
        self.assertIsNone(house._grabbed)
        self.assertGreater(item.velocity.x, 0)

    def test_tracking_loss_releases_held_object(self):
        house = self.make_house()
        item = house.objects[0]
        house._update_interactions(
            [self.mapped_hand(0.0, PinchEvent(active=True, started=True))],
            (),
            1 / 30,
        )
        house._update_interactions([], ("Right",), 1 / 30)
        self.assertIsNone(house._grabbed)
        self.assertFalse(item.grabbed)

    def test_pinch_toggles_a_door(self):
        house = VirtualHouse.__new__(VirtualHouse)
        house.status = SimpleNamespace(setText=MagicMock())
        hinge = SimpleNamespace(
            angle=0.0,
            getH=lambda: hinge.angle,
            setH=lambda value: setattr(hinge, "angle", value),
        )
        door = HouseObject("Bedroom", FakeNode((0, 0, 1)), 1.0, "door", target=hinge)
        house._activate(door)
        self.assertTrue(door.door_open)
        house._activate(door)
        self.assertFalse(door.door_open)
        drawer = HouseObject("Kitchen drawer", FakeNode((0, 0, 1)), 1.0, "drawer")
        house._activate(drawer)
        self.assertTrue(drawer.door_open)

    def test_drawer_animation_and_light_switch(self):
        house = VirtualHouse.__new__(VirtualHouse)
        house.base = SimpleNamespace(render=object())
        house.status = SimpleNamespace(setText=MagicMock())
        drawer = HouseObject(
            "Kitchen drawer",
            FakeNode((0, 0, 1)),
            1.0,
            "drawer",
            origin_position=Vec3(0, 0, 1),
            door_open=True,
        )
        house.objects = [drawer]
        house.doors = []
        house._update_props(1 / 8)
        self.assertAlmostEqual(drawer.node.position.x, -0.35)

        class FakeRender:
            def setLight(self, light):
                self.active_light = light
                self.light_enabled = True

            def clearLight(self, light):
                self.active_light = light
                self.light_enabled = False

        house.base.render = FakeRender()
        house.room_lights = [True]
        house.room_light_nodes = [object()]
        switch = HouseObject("Light", FakeNode((0, 0, 1)), 1.0, "light", target=0)
        house._activate(switch)
        self.assertFalse(house.room_lights[0])
        self.assertFalse(house.base.render.light_enabled)

    def test_virtual_house_mode_requests_return_or_quit(self):
        house = VirtualHouse.__new__(VirtualHouse)
        house.base = SimpleNamespace(win=None)
        house.exit_requested = False
        house.requested_mode = None
        house.quit_requested = False
        house.request_mode("air_mouse")
        self.assertTrue(house.exit_requested)
        self.assertEqual(house.requested_mode, "air_mouse")

        house.exit_requested = False
        house.base = SimpleNamespace(win=None)
        house.request_quit()
        self.assertTrue(house.exit_requested)
        self.assertTrue(house.quit_requested)

    def test_pause_releases_mouse_and_resume_restores_capture(self):
        house = VirtualHouse.__new__(VirtualHouse)
        window = MagicMock()
        window.getXSize.return_value = 800
        window.getYSize.return_value = 600
        house.base = SimpleNamespace(win=window)
        house.paused = False
        house.keys = {"w"}
        house.pause_overlay = SimpleNamespace(show=MagicMock(), hide=MagicMock())

        house.toggle_pause()
        self.assertTrue(house.paused)
        self.assertEqual(house.keys, set())
        house.pause_overlay.show.assert_called_once()
        house.resume()
        self.assertFalse(house.paused)
        house.pause_overlay.hide.assert_called_once()
        window.movePointer.assert_called_with(0, 400, 300)


class AsyncTrackerTests(unittest.TestCase):
    def test_tracker_processes_latest_frame_and_closes_cleanly(self):
        completed = Event()
        recognizer = MagicMock()
        recognizer.detect.side_effect = lambda frame: (
            completed.set(),
            HandTrackingFrame(frame, ["tracked"]),
        )[1]
        tracker = AsyncHandTracker(recognizer)
        tracker.start()
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        tracker.submit(frame)
        self.assertTrue(completed.wait(2))
        deadline = time.monotonic() + 2
        while tracker.hands != ["tracked"] and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertEqual(tracker.hands, ["tracked"])
        tracker.close()
        with self.assertRaisesRegex(RuntimeError, "closed hand tracker"):
            tracker.start()

    def test_tracker_surfaces_inference_errors(self):
        recognizer = MagicMock()
        recognizer.detect.side_effect = ValueError("synthetic tracking failure")
        tracker = AsyncHandTracker(recognizer)
        tracker.start()
        tracker.submit(np.zeros((2, 2), dtype=np.uint8))
        with self.assertRaisesRegex(RuntimeError, "hand tracking failed"):
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                try:
                    tracker.check_error()
                except RuntimeError:
                    raise
                time.sleep(0.005)
            self.fail("tracking worker did not report its inference failure")
        with self.assertRaisesRegex(RuntimeError, "hand tracking failed"):
            tracker.close()

    def test_tracker_drops_stale_pending_frames(self):
        entered = Event()
        continue_inference = Event()
        seen = []

        def detect(frame):
            value = int(frame[0, 0])
            seen.append(value)
            if value == 1:
                entered.set()
                continue_inference.wait(2)
            return HandTrackingFrame(frame, [value])

        tracker = AsyncHandTracker(SimpleNamespace(detect=detect))
        tracker.start()
        tracker.submit(np.full((1, 1), 1, dtype=np.uint8))
        self.assertTrue(entered.wait(2))
        tracker.submit(np.full((1, 1), 2, dtype=np.uint8))
        tracker.submit(np.full((1, 1), 3, dtype=np.uint8))
        continue_inference.set()
        deadline = time.monotonic() + 2
        while tracker.hands != [3] and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertEqual(seen, [1, 3])
        self.assertEqual(tracker.hands, [3])
        tracker.close()


@unittest.skipUnless(os.environ.get("DISPLAY"), "Panda3D window needs an X display")
class PandaLifecycleTests(unittest.TestCase):
    def test_house_initializes_renders_and_closes(self):
        house = VirtualHouse()
        try:
            self.assertEqual(len(house.hand_nodes["Left"]), 21)
            self.assertGreater(len(house.colliders), 0)
            self.assertEqual(len(house.objects), 10)
            house.update([make_hand("Left", pinch=False)], 1 / 30)
            house.step()
            self.assertGreater(house.hand_visibility["Left"], 0)
            self.assertEqual(house.hand_visibility["Right"], 0)
        finally:
            house.close()
        self.assertTrue(house.closed)


if __name__ == "__main__":
    unittest.main()
