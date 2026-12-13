from threading import Condition, Thread
from typing import Any


class AsyncHandTracker:
    """Runs the shared recognizer off the Panda3D render/update thread."""

    def __init__(self, recognizer: Any):
        self.recognizer = recognizer
        self._condition = Condition()
        self._pending_frame = None
        self._hands: list[Any] = []
        self._error: Exception | None = None
        self._closed = False
        self._thread: Thread | None = None

    def start(self) -> None:
        with self._condition:
            if self._closed:
                raise RuntimeError("Cannot restart a closed hand tracker.")
            if self._thread is not None:
                return
            self._thread = Thread(
                target=self._run,
                name="virtual-house-hand-tracker",
                daemon=True,
            )
            self._thread.start()

    def submit(self, frame: Any) -> None:
        self.check_error()
        with self._condition:
            if self._closed:
                raise RuntimeError("Cannot submit frames to a closed hand tracker.")
            self._pending_frame = frame.copy()
            self._condition.notify()

    @property
    def hands(self) -> list[Any]:
        self.check_error()
        with self._condition:
            return list(self._hands)

    def check_error(self) -> None:
        with self._condition:
            error = self._error
        if error is not None:
            raise RuntimeError("Virtual House hand tracking failed.") from error

    def close(self) -> None:
        with self._condition:
            if not self._closed:
                self._closed = True
                self._pending_frame = None
                self._condition.notify_all()
            thread = self._thread
        if thread is not None:
            thread.join()
        self.check_error()

    def _run(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._pending_frame is not None or self._closed
                )
                if self._closed:
                    return
                frame = self._pending_frame
                self._pending_frame = None
            try:
                tracking_frame = self.recognizer.detect(frame)
            except Exception as error:
                with self._condition:
                    self._error = error
                    self._closed = True
                    self._condition.notify_all()
                return
            with self._condition:
                self._hands = list(tracking_frame.hands)
