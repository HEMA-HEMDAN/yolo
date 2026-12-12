from pathlib import Path
import time

import cv2
from ultralytics import YOLO

from air_mouse import AirMouse, AirMouseConfig
from hand_tracking import HandGestureRecognizer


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
    mode = "yolo"
    fps = 0.0
    fps_frames = 0
    fps_started = time.perf_counter()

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
                    f"YOLO  |  FPS {fps:.1f}  |  1: YOLO  2: Hands  3: Air Mouse  Q: Exit",
                    (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            elif mode in ("hands", "air_mouse") and hand_recognizer is not None:
                tracking_frame = hand_recognizer.detect(frame)
                if mode == "hands":
                    output = hand_recognizer.render(tracking_frame, fps)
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
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("1"), ord("2"), ord("3")):
                target_mode = {
                    ord("1"): "yolo",
                    ord("2"): "hands",
                    ord("3"): "air_mouse",
                }[key]
                if mode == "air_mouse" and target_mode != "air_mouse" and air_mouse:
                    air_mouse.set_enabled(False)
                mode = target_mode
                if mode in ("hands", "air_mouse"):
                    initialize_hand_recognizer()
                if mode == "air_mouse" and air_mouse is None and air_mouse_error is None:
                    try:
                        air_mouse = AirMouse.create_for_x11(AIR_MOUSE_CONFIG)
                    except (ImportError, RuntimeError, ValueError, OSError) as error:
                        air_mouse_error = error
                        print(f"Could not initialize Air Mouse: {error}")
            elif key == ord(" ") and mode == "air_mouse" and air_mouse is not None:
                air_mouse.set_enabled(not air_mouse.enabled)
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