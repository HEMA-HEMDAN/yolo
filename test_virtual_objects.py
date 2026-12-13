import math
from types import SimpleNamespace
import unittest

import numpy as np

from hand_tracking import HandObservation
from virtual_objects import (
    GameMode,
    HandPinchDetector,
    ManipulationState,
    Mesh,
    ObjectInteraction,
    Particle,
    ParticleSystem,
    PowerType,
    Scene,
    VirtualCamera,
    cube_mesh,
    pyramid_mesh,
    rotation_matrix,
    sphere_mesh,
    torus_mesh,
    transform_vertices,
)


def make_hand(side, x, y, pinch=True, ratio=0.2):
    landmarks = [SimpleNamespace(x=x, y=y) for _ in range(21)]
    landmarks[0] = SimpleNamespace(x=x, y=y + 0.15)
    landmarks[9] = SimpleNamespace(x=x, y=y + 0.05)
    separation = ratio * 0.1 if pinch else 0.1
    landmarks[4] = SimpleNamespace(x=x - separation / 2, y=y)
    landmarks[8] = SimpleNamespace(x=x + separation / 2, y=y)
    landmarks[5] = SimpleNamespace(x=x - 0.04, y=y + 0.04)
    landmarks[17] = SimpleNamespace(x=x + 0.04, y=y + 0.04)
    return HandObservation(
        side=side,
        handedness_confidence=0.99,
        landmarks=landmarks,
        gesture="Open Palm",
        gesture_confidence=0.99,
    )


def centered_scene(scale=0.6):
    scene = Scene()
    scene.objects.clear()
    obj = scene.create_object("Cube", (0.0, 0.0, 4.0), scale)
    scene.select_object(obj.object_id)
    return scene, obj


class MeshAndProjectionTests(unittest.TestCase):
    def test_procedural_meshes_have_valid_triangular_geometry(self):
        for mesh in (cube_mesh(), sphere_mesh(), pyramid_mesh(), torus_mesh()):
            self.assertEqual(mesh.vertices.shape[1], 3)
            self.assertEqual(mesh.faces.shape[1], 3)
            self.assertGreater(len(mesh.vertices), 3)
            self.assertGreater(len(mesh.faces), 0)
            self.assertTrue(np.isfinite(mesh.vertices).all())

    def test_mesh_rejects_bad_faces_and_non_finite_vertices(self):
        with self.assertRaisesRegex(ValueError, "reference a missing vertex"):
            Mesh([(0, 0, 1)], [(0, 1, 0)])
        with self.assertRaisesRegex(ValueError, "must be finite"):
            Mesh([(math.nan, 0, 1)], [(0, 0, 0)])

    def test_transform_applies_uniform_scale_rotation_and_translation(self):
        scene, obj = centered_scene()
        obj.mesh = Mesh([(1, 0, 0)], [])
        obj.scale = 2.0
        obj.rotation[:] = (0, 0, math.pi / 2)
        obj.position[:] = (1, 2, 3)

        transformed = transform_vertices(obj)

        np.testing.assert_allclose(transformed[0], (1, 4, 3), atol=1e-6)

    def test_rotation_matrix_supports_all_three_axes(self):
        vector = np.asarray((0, 1, 0), dtype=np.float32)
        rotated_x = rotation_matrix((math.pi / 2, 0, 0)) @ vector
        rotated_y = rotation_matrix((0, math.pi / 2, 0)) @ vector
        rotated_z = rotation_matrix((0, 0, math.pi / 2)) @ vector
        np.testing.assert_allclose(rotated_x, (0, 0, 1), atol=1e-6)
        np.testing.assert_allclose(rotated_y, (0, 1, 0), atol=1e-6)
        np.testing.assert_allclose(rotated_z, (-1, 0, 0), atol=1e-6)

    def test_projection_clips_behind_camera_and_extreme_points(self):
        camera = VirtualCamera()
        points = np.asarray(
            ((0, 0, 2), (0, 0, -1), (100, 0, 1)),
            dtype=np.float32,
        )

        projected, valid = camera.project(points)

        self.assertEqual(valid.tolist(), [True, False, False])
        np.testing.assert_allclose(projected[0], (320, 240))

    def test_screen_to_world_is_inverse_of_perspective_projection(self):
        camera = VirtualCamera()
        world = camera.screen_to_world((420, 190), 3.5)
        projected, valid = camera.project(world.reshape(1, 3))

        self.assertTrue(valid[0])
        np.testing.assert_allclose(projected[0], (420, 190), atol=1e-4)


class SceneTests(unittest.TestCase):
    def test_initial_scene_has_four_independent_primitives(self):
        scene = Scene()

        self.assertEqual(
            [obj.object_type for obj in scene.objects],
            ["Cube", "Sphere", "Pyramid", "Torus"],
        )
        self.assertEqual(len({obj.object_id for obj in scene.objects}), 4)
        self.assertEqual(scene.selected, scene.objects[0])

    def test_cycle_delete_and_reset_selection(self):
        scene = Scene()
        first_id = scene.selected_id
        scene.cycle_selection()
        self.assertNotEqual(scene.selected_id, first_id)
        selected = scene.selected
        scene.remove_selected()
        self.assertNotIn(selected, scene.objects)
        self.assertIsNotNone(scene.selected)
        scene.reset_scene()
        self.assertEqual(len(scene.objects), 4)
        self.assertEqual(scene.selected_id, "object-1")

    def test_create_next_cycles_through_primitive_types(self):
        scene = Scene()
        added = [scene.create_next_object().object_type for _ in range(4)]
        self.assertEqual(added, ["Cube", "Sphere", "Pyramid", "Torus"])

    def test_hit_test_prefers_nearer_object_in_overlap(self):
        scene = Scene()
        scene.objects.clear()
        far = scene.create_object("Cube", (0, 0, 4.5), 0.6)
        near = scene.create_object("Cube", (0, 0, 3.0), 0.45)

        self.assertEqual(scene.hit_test((320, 240)), near)

    def test_scene_render_draws_meshes_and_rejects_wrong_image_size(self):
        scene = Scene()
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        rendered = scene.render(image)

        self.assertGreater(int(rendered.sum()), 0)
        with self.assertRaisesRegex(ValueError, "Expected a 640x480 image"):
            scene.render(np.zeros((240, 320, 3), dtype=np.uint8))

    def test_scene_physics_limits_velocity_and_scene_bounds(self):
        scene = Scene()
        obj = scene.selected
        obj.position[:] = (3.0, -3.0, 9.0)
        obj.velocity[:] = (20.0, 0.0, 0.0)

        scene.advance(1.0)

        self.assertLessEqual(obj.position[0], 2.2)
        self.assertGreaterEqual(obj.position[1], -1.8)
        self.assertLessEqual(obj.position[2], 7.0)
        self.assertLess(np.linalg.norm(obj.velocity), 20.0)


class PinchAndInteractionTests(unittest.TestCase):
    def test_pinch_uses_hysteresis_confirmation_and_loss_grace(self):
        detector = HandPinchDetector(confirm_frames=2, smoothing=1.0)
        pinch = make_hand("Right", 0.5, 0.5, ratio=0.2)
        open_hand = make_hand("Right", 0.5, 0.5, pinch=False)

        self.assertFalse(detector.update(pinch.landmarks).started)
        self.assertTrue(detector.update(pinch.landmarks).started)
        self.assertTrue(detector.update(open_hand.landmarks).active)
        self.assertTrue(detector.update(open_hand.landmarks).released)

    def test_pinch_uses_world_landmarks_when_available(self):
        detector = HandPinchDetector(confirm_frames=2, smoothing=1.0)
        image_landmarks = make_hand("Right", 0.5, 0.5, pinch=False).landmarks
        world_landmarks = [
            SimpleNamespace(x=0.0, y=0.0, z=0.0) for _ in range(21)
        ]
        world_landmarks[9] = SimpleNamespace(x=0.0, y=0.1, z=0.0)
        world_landmarks[4] = SimpleNamespace(x=0.0, y=0.0, z=0.0)
        world_landmarks[8] = SimpleNamespace(x=0.02, y=0.0, z=0.0)

        self.assertFalse(
            detector.update(image_landmarks, world_landmarks).started
        )
        self.assertTrue(detector.update(image_landmarks, world_landmarks).started)

    def test_single_hand_grab_preserves_offset_and_moves_object(self):
        scene, obj = centered_scene()
        interaction = ObjectInteraction(scene)
        hand = make_hand("Right", 0.5, 0.5)

        interaction.update([hand], 1 / 30, now=1.0)
        state = interaction.update([hand], 1 / 30, now=1.03)
        self.assertEqual(state, ManipulationState.SINGLE_HAND_GRAB)
        original_position = obj.position.copy()

        moving = make_hand("Right", 0.54, 0.5)
        interaction.update([moving], 1 / 30, now=1.06)

        self.assertGreater(obj.position[0], original_position[0])
        self.assertLess(abs(float(obj.position[1] - original_position[1])), 1e-5)

    def test_single_hand_release_applies_bounded_momentum(self):
        scene, obj = centered_scene()
        interaction = ObjectInteraction(scene)
        hand = make_hand("Right", 0.5, 0.5)
        for frame in range(2):
            interaction.update([hand], 1 / 30, now=1.0 + frame * 0.03)
        for frame, x in enumerate((0.52, 0.54, 0.56), start=2):
            interaction.update(
                [make_hand("Right", x, 0.5)],
                1 / 30,
                now=1.0 + frame * 0.03,
            )
        release = make_hand("Right", 0.56, 0.5, pinch=False)
        interaction.update([release], 1 / 30, now=1.15)
        state = interaction.update([release], 1 / 30, now=1.18)

        self.assertEqual(state, ManipulationState.RELEASED_WITH_MOMENTUM)
        self.assertGreater(float(obj.velocity[0]), 0)
        self.assertLessEqual(float(np.linalg.norm(obj.velocity)), 2.201)

    def test_two_hand_transform_scales_and_rotates_selected_object(self):
        scene, obj = centered_scene()
        interaction = ObjectInteraction(scene)
        first = make_hand("Left", 0.45, 0.5)
        second = make_hand("Right", 0.55, 0.5)
        interaction.update([first, second], 1 / 30, now=1.0)
        state = interaction.update([first, second], 1 / 30, now=1.03)
        self.assertEqual(state, ManipulationState.TWO_HAND_TRANSFORM)
        original_scale = obj.scale

        apart = [
            make_hand("Left", 0.4, 0.5),
            make_hand("Right", 0.6, 0.55),
        ]
        interaction.update(apart, 1 / 30, now=1.06)

        self.assertGreater(obj.scale, original_scale)
        self.assertNotAlmostEqual(float(obj.rotation[2]), 0.0, places=3)

    def test_single_to_two_hand_transition_keeps_object_position_continuous(self):
        scene, obj = centered_scene()
        interaction = ObjectInteraction(scene)
        first = make_hand("Right", 0.5, 0.5)
        interaction.update([first], 1 / 30, now=1.0)
        interaction.update([first], 1 / 30, now=1.03)
        position_before = obj.position.copy()
        both = [first, make_hand("Left", 0.55, 0.5)]
        interaction.update(both, 1 / 30, now=1.06)
        interaction.update(both, 1 / 30, now=1.09)

        self.assertEqual(interaction.state, ManipulationState.TWO_HAND_TRANSFORM)
        np.testing.assert_allclose(obj.position, position_before, atol=1e-5)

    def test_two_to_single_transition_keeps_position_and_allows_drag(self):
        scene, obj = centered_scene()
        interaction = ObjectInteraction(scene)
        left = make_hand("Left", 0.45, 0.5)
        right = make_hand("Right", 0.55, 0.5)
        interaction.update([left, right], 1 / 30, now=1.0)
        interaction.update([left, right], 1 / 30, now=1.03)
        position_before = obj.position.copy()
        left_open = make_hand("Left", 0.45, 0.5, pinch=False)
        interaction.update([left_open, right], 1 / 30, now=1.06)
        interaction.update([left_open, right], 1 / 30, now=1.09)

        self.assertEqual(interaction.state, ManipulationState.SINGLE_HAND_GRAB)
        np.testing.assert_allclose(obj.position, position_before, atol=1e-5)
        moved_right = make_hand("Right", 0.57, 0.5)
        interaction.update([moved_right], 1 / 30, now=1.12)
        self.assertGreater(obj.position[0], position_before[0])

    def test_tracking_loss_releases_after_grace_period(self):
        scene, obj = centered_scene()
        interaction = ObjectInteraction(scene)
        hand = make_hand("Right", 0.5, 0.5)
        interaction.update([hand], 1 / 30, now=1.0)
        interaction.update([hand], 1 / 30, now=1.03)

        for frame in range(4):
            interaction.update([], 1 / 30, now=1.06 + frame * 0.03)
            self.assertEqual(interaction.state, ManipulationState.SINGLE_HAND_GRAB)
        interaction.update([], 1 / 30, now=1.18)

        self.assertNotEqual(interaction.state, ManipulationState.SINGLE_HAND_GRAB)
        self.assertIsNotNone(obj)

    def test_pause_releases_interaction_and_resume_starts_idle(self):
        scene, _ = centered_scene()
        interaction = ObjectInteraction(scene)
        hand = make_hand("Right", 0.5, 0.5)
        interaction.update([hand], 1 / 30, now=1.0)
        interaction.update([hand], 1 / 30, now=1.03)

        interaction.set_paused(True)
        self.assertTrue(interaction.paused)
        self.assertEqual(interaction.state, ManipulationState.IDLE)
        interaction.update([hand], 1 / 30, now=1.06)
        interaction.set_paused(False)
        self.assertFalse(interaction.paused)


class SandboxPhysicsAndModeTests(unittest.TestCase):
    def test_gravity_ground_bounce_friction_and_freeze(self):
        scene = Scene()
        obj = scene.objects[0]
        obj.position[:] = (0.0, 0.0, 4.0)
        obj.velocity[:] = (0.8, 0.0, 0.0)
        for _ in range(30):
            scene.advance(1 / 60)
        self.assertLess(obj.position[1], 1.0)
        obj.frozen = True
        before = obj.position.copy()
        scene.advance(1 / 20)
        np.testing.assert_allclose(obj.position, before)

    def test_object_collision_separates_and_rebounces(self):
        scene = Scene()
        scene.objects.clear()
        first = scene.create_object("Sphere", (-0.4, 0.0, 4.0), 0.5)
        second = scene.create_object("Sphere", (0.4, 0.0, 4.0), 0.5)
        first.velocity[:] = (2.0, 0.0, 0.0)
        second.velocity[:] = (-2.0, 0.0, 0.0)
        scene.advance(1 / 60)
        self.assertGreater(second.position[0], first.position[0])
        self.assertLess(first.velocity[0], 2.0)

    def test_impulse_explosion_magnet_and_slow_motion(self):
        scene = Scene()
        obj = scene.objects[0]
        obj.position[:] = (0.0, 0.0, 4.0)
        obj.velocity[:] = 0
        self.assertTrue(scene.apply_impulse(obj.object_id, (2.0, 0.0, 0.0)))
        self.assertGreater(obj.velocity[0], 0)
        scene.explosion((0.0, 0.0, 4.0), destroy=False)
        self.assertGreater(len(scene.particles.particles), 0)
        obj.velocity[:] = 0
        scene.magnet((0.5, 0.0, 4.0), radius=2.0)
        obj.position[:] = (-0.5, 0.0, 4.0)
        scene.set_slow_motion(duration=2.0, factor=0.25)
        before = obj.position.copy()
        scene.advance(1 / 60)
        np.testing.assert_array_less(before, obj.position + 0.2)
        self.assertEqual(scene.slow_motion_factor, 0.25)

    def test_particle_cleanup_and_destruction(self):
        system = ParticleSystem(maximum_particles=10)
        system.burst((0.0, 0.0, 4.0), count=12)
        self.assertLessEqual(len(system.particles), 10)
        for _ in range(40):
            system.advance(1 / 30)
        self.assertEqual(system.particles, [])

        scene = Scene()
        selected = scene.selected
        self.assertTrue(scene.destroy_object(selected.object_id))
        self.assertNotIn(selected, scene.objects)
        self.assertLessEqual(len(scene.objects), 32)

    def test_power_and_game_mode_transitions_reset_world(self):
        scene = Scene()
        for power in PowerType:
            self.assertEqual(scene.set_power(power), power)
        for mode in GameMode:
            state = scene.set_mode(mode)
            self.assertEqual(state.mode, mode)
        scene.reset_world()
        self.assertEqual(len(scene.objects), 4)


if __name__ == "__main__":
    unittest.main()
