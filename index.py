from pathlib import Path
import time

import cv2
import numpy as np
from ultralytics import YOLO

from air_mouse import AirMouse, AirMouseConfig
from hand_tracking import HandGestureRecognizer
from virtual_objects import (
    GameMode,
    ManipulationState,
    ObjectInteraction,
    PowerType,
    Scene,
    VirtualCamera,
)


AIR_MOUSE_CONFIG = AirMouseConfig(preferred_hand="Right")


def main() -> int:
    project_dir = Path(__file__).resolve().parent
    yolo_model_path = project_dir / "yolo11n.pt"
    if not yolo_model_path.is_file():
        raise FileNotFoundError(f"YOLO model asset not found: {yolo_model_path}")

    model = YOLO(str(yolo_model_path))
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Could not open webcam 0.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    hand_recognizer = None
    hand_error = None
    air_mouse = None
    air_mouse_error = None
    object_scene = None
    object_interaction = None
    show_object_help = True
    mode = "yolo"
    fps = 0.0
    fps_frames = 0
    fps_started = time.perf_counter()
    last_frame_time = fps_started

    def initialize_hand_recognizer() -> None:
        nonlocal hand_recognizer, hand_error
        if hand_recognizer is not None or hand_error is not None:
            return
        try:
            hand_recognizer = HandGestureRecognizer(
                project_dir / "models" / "gesture_recognizer.task"
            )
        except (
            ImportError,
            FileNotFoundError,
            RuntimeError,
            ValueError,
            OSError,
        ) as error:
            hand_error = error
            print(f"Could not initialize hand tracking: {error}")

    try:
        while True:
            success, frame = cap.read()
            if not success:
                print("Webcam stopped delivering frames; exiting.")
                break

            fps_frames += 1
            elapsed = time.perf_counter() - fps_started
            if elapsed >= 0.5:
                fps = fps_frames / elapsed
                fps_frames = 0
                fps_started = time.perf_counter()
            delta_time = time.perf_counter() - last_frame_time
            last_frame_time = time.perf_counter()

            if mode == "yolo":
                results = model.track(
                    frame,
                    persist=True,
                    verbose=False,
                    device="cpu",
                )
                output = results[0].plot()
                cv2.putText(
                    output,
                    f"YOLO  |  FPS {fps:.1f}  |  1: YOLO  2: Hands  3: Air Mouse  4: Objects  Q: Exit",
                    (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            elif (
                mode in ("hands", "air_mouse", "virtual_objects")
                and hand_recognizer is not None
            ):
                tracking_frame = hand_recognizer.detect(frame)
                if mode == "hands":
                    output = hand_recognizer.render(tracking_frame, fps)
                elif mode == "virtual_objects" and object_scene and object_interaction:
                    object_interaction.update(
                        tracking_frame.hands,
                        delta_time,
                        now=time.perf_counter(),
                    )
                    object_scene.render(tracking_frame.image)
                    selected = object_scene.selected
                    if selected is None:
                        selected_text = "Selected: none"
                    else:
                        selected_text = (
                            f"Selected: {selected.object_type}"
                            f" ({selected.object_id})"
                            f"  scale {selected.scale:.2f}"
                            f"  rot {np.degrees(selected.rotation).round().astype(int).tolist()}"
                        )
                    status_lines = [
                        f"MODE 4: {object_scene.game.mode.value}"
                        f"  |  {object_interaction.state.value}"
                        f"  |  {'PAUSED' if object_interaction.paused else 'LIVE'}",
                        selected_text,
                        (
                            f"Power: {object_scene.game.power.value}"
                            f"  |  Score: {object_scene.game.score}"
                            f"  |  Missed: {object_scene.game.missed}"
                            f"  |  Objects: {len(object_scene.objects)}"
                        ),
                        (
                            f"Hands: {len(tracking_frame.hands)}"
                            f"  |  {object_scene.game.feedback}"
                        ),
                    ]
                    output = hand_recognizer.render(
                        tracking_frame,
                        fps,
                        status_lines,
                    )
                    if show_object_help:
                        cv2.putText(
                            output,
                            "PINCH grab/throw  |  PALM push  |  FIST destroy",
                            (12, output.shape[0] - 38),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.48,
                            (220, 245, 255),
                            1,
                            cv2.LINE_AA,
                        )
                        cv2.putText(
                            output,
                            "N cube  M sphere  B pyramid  T torus  [ ] power  F mode  X reset",
                            (12, output.shape[0] - 18),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.43,
                            (180, 225, 245),
                            1,
                            cv2.LINE_AA,
                        )
                elif air_mouse is not None:
                    status = air_mouse.update(tracking_frame.hands)
                    cursor = (
                        f"{status.cursor_position[0]}, {status.cursor_position[1]}"
                        if status.cursor_position is not None
                        else "-"
                    )
                    status_lines = [
                        f"AIR MOUSE: {'ACTIVE' if status.enabled else 'INACTIVE'}"
                        "  (Space toggles)",
                        f"Hand: {status.selected_hand or '-'}"
                        f"  |  Preferred: {air_mouse.config.preferred_hand}"
                        f"  |  Cursor: {cursor}",
                        f"Gesture: {status.gesture}"
                        f"  |  Click: {status.feedback or '-'}",
                    ]
                    output = hand_recognizer.render(
                        tracking_frame,
                        fps,
                        status_lines,
                    )
                else:
                    output = tracking_frame.image
                    cv2.putText(
                        output,
                        "Air Mouse unavailable; check terminal",
                        (12, 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 0, 255),
                        2,
                        cv2.LINE_AA,
                    )
            else:
                output = frame
                cv2.putText(
                    output,
                    "Hand tracking unavailable; check terminal",
                    (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow("AI Vision Playground", output)
            raw_key = cv2.waitKeyEx(1)
            key = raw_key & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("1"), ord("2"), ord("3"), ord("4")):
                target_mode = {
                    ord("1"): "yolo",
                    ord("2"): "hands",
                    ord("3"): "air_mouse",
                    ord("4"): "virtual_objects",
                }[key]
                if mode == "air_mouse" and target_mode != "air_mouse" and air_mouse:
                    air_mouse.set_enabled(False)
                if (
                    mode == "virtual_objects"
                    and target_mode != "virtual_objects"
                    and object_interaction is not None
                ):
                    object_interaction.cancel()
                mode = target_mode
                if mode in ("hands", "air_mouse"):
                    initialize_hand_recognizer()
                elif mode == "virtual_objects":
                    initialize_hand_recognizer()
                    if hand_recognizer is not None and object_scene is None:
                        object_scene = Scene(VirtualCamera())
                        object_interaction = ObjectInteraction(object_scene)
                if mode == "air_mouse" and air_mouse is None and air_mouse_error is None:
                    try:
                        air_mouse = AirMouse.create_for_x11(AIR_MOUSE_CONFIG)
                    except (ImportError, RuntimeError, ValueError, OSError) as error:
                        air_mouse_error = error
                        print(f"Could not initialize Air Mouse: {error}")
            elif key == ord(" ") and mode == "air_mouse" and air_mouse is not None:
                air_mouse.set_enabled(not air_mouse.enabled)
            elif key == ord(" ") and mode == "virtual_objects" and object_interaction:
                object_interaction.set_paused(not object_interaction.paused)
            elif mode == "virtual_objects" and object_scene and object_interaction:
                if key in (ord("n"), ord("N")):
                    object_interaction.cancel()
                    obj = object_scene.create_next_object()
                    object_scene.select_object(obj.object_id)
                elif key in (ord("m"), ord("M")):
                    object_interaction.cancel()
                    obj = object_scene.create_object(
                        "Sphere",
                        (0.0, 0.2, 4.2),
                        0.45,
                    )
                    object_scene.select_object(obj.object_id)
                elif key in (ord("b"), ord("B")):
                    object_interaction.cancel()
                    obj = object_scene.create_object(
                        "Pyramid",
                        (0.0, 0.2, 4.2),
                        0.45,
                    )
                    object_scene.select_object(obj.object_id)
                elif key in (ord("t"), ord("T")):
                    object_interaction.cancel()
                    obj = object_scene.create_object(
                        "Torus",
                        (0.0, 0.2, 4.2),
                        0.45,
                    )
                    object_scene.select_object(obj.object_id)
                elif key in (ord("["), ord("{")):
                    object_interaction.cancel()
                    object_scene.cycle_power(-1)
                elif key in (ord("]"), ord("}")):
                    object_interaction.cancel()
                    object_scene.cycle_power(1)
                elif key in (ord("f"), ord("F")):
                    object_interaction.cancel()
                    object_scene.cycle_mode()
                elif key in (ord("x"), ord("X")):
                    object_interaction.cancel()
                    object_scene.reset_challenge()
                elif key in (ord("e"), ord("E")):
                    position = (
                        object_scene.selected.position
                        if object_scene.selected is not None
                        else (0.0, 0.0, 4.0)
                    )
                    if object_scene.game.power == PowerType.SHOCKWAVE:
                        object_scene.shockwave(position)
                    elif object_scene.game.power == PowerType.EXPLOSION:
                        object_scene.explosion(position)
                    elif object_scene.game.power == PowerType.FREEZE:
                        object_scene.freeze_selected()
                    elif object_scene.game.power == PowerType.MAGNET:
                        object_scene.magnet(position)
                    elif object_scene.game.power == PowerType.SLOW_MOTION:
                        object_scene.set_slow_motion()
                elif key == 9:
                    object_interaction.cancel()
                    object_scene.cycle_selection()
                elif key in (ord("r"), ord("R")):
                    object_interaction.cancel()
                    object_scene.reset_selected()
                elif key in (ord("c"), ord("C")):
                    object_interaction.cancel()
                    object_scene.reset_scene()
                elif raw_key >= 0 and (
                    key == 127 or raw_key in (65535, 3014656)
                ):
                    object_interaction.cancel()
                    object_scene.remove_selected()
                elif key in (ord("h"), ord("H")):
                    show_object_help = not show_object_help
    finally:
        try:
            if object_interaction is not None:
                object_interaction.cancel()
        finally:
            try:
                if air_mouse is not None:
                    air_mouse.close()
            finally:
                try:
                    if hand_recognizer is not None:
                        hand_recognizer.close()
                finally:
                    try:
                        cap.release()
                    finally:
                        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())