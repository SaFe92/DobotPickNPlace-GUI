import threading
import time
import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from config_manager import get_bool
from vision import clear_frame_provider, set_frame_provider

TIMEOUT_MS = 200
TIMELIMIT_WITHOUT_FRAMES = 5.0
AUTO_ADJUST_TIMEOUT_S = 5.0
AUTO_ADJUST_NODES = ("ExposureAuto", "GainAuto", "BalanceWhiteAuto")


def _node_is_writable(pylon_mod, node):
    if hasattr(pylon_mod, "IsWritable"):
        return bool(pylon_mod.IsWritable(node))
    if hasattr(node, "IsWritable"):
        return bool(node.IsWritable())
    return True


def _set_node_value(node, value):
    if hasattr(node, "SetValue"):
        node.SetValue(value)
    else:
        node.Value = value


def _get_node_value(node):
    if hasattr(node, "GetValue"):
        return node.GetValue()
    return node.Value


class CameraFeed(QThread):
    frame_ready = Signal(QImage, int)
    failed = Signal(str)
    auto_adjust_status = Signal(bool, int)

    def __init__(self, max_fps=15, parent=None, generation=0, preview_size=None):
        super().__init__(parent)
        self._frame_interval = 1.0 / max_fps
        self._running = True
        self._generation = generation
        self._preview_size = preview_size
        #snabb förklaring på vad det är jag försöker göra här. Vi sätter upp en "generation" för kameran och GUIn, en äldre generations bild ska inte läggas på Feeden.
        #När vi klickar stopp på GUIt så uppdaterar vi dens generation medans de äldre bilderna är kvar i ganla generationen.
        #i teorin så ska detta stoppa bilder från att visas efter vi tryckt på stopp, men det återstår att checkas.

        self._capture_lock = threading.Lock()
        self._capture_cond = threading.Condition(self._capture_lock)
        self._capture_requested = False
        self._captured_bgr = None
        self._closed = False
        self._error = None
        self._auto_adjust_requested = False

    def start(self, *args, **kwargs):
        with self._capture_cond:
            self._closed = False
            self._error = None
            self._captured_bgr = None
            self._capture_requested = False
            self._auto_adjust_requested = False
        self._running = True
        # Register before starting the thread so picks don't race camera startup.
        set_frame_provider(self.capture_frame)
        super().start(*args, **kwargs)

    def stop(self):
        self._running = False

    def trigger_auto_adjust(self):
        """Queue a one-shot Basler auto exposure/gain/white-balance adjustment."""
        with self._capture_lock:
            if not self._closed:
                self._auto_adjust_requested = True

    def capture_frame(self, timeout=5.0):
        """Request and wait for the next full-resolution BGR frame from the live feed."""
        deadline = time.monotonic() + timeout
        with self._capture_cond:
            if self._closed:
                return None
            self._captured_bgr = None
            self._capture_requested = True

            while self._captured_bgr is None and not self._closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._capture_requested = False
                    raise RuntimeError("Timed out waiting for frame from live camera feed")
                self._capture_cond.wait(timeout=remaining)

            if self._captured_bgr is not None:
                frame = self._captured_bgr
                self._captured_bgr = None
                return frame
            if self._error is not None:
                raise RuntimeError(self._error)
            return None

    def _make_preview_qimage(self, bgr):
        """Convert a BGR frame to a downscaled QImage for GUI preview."""
        preview_bgr = bgr
        if self._preview_size is not None:
            max_w, max_h = self._preview_size
            h, w = bgr.shape[:2]
            if max_w > 0 and max_h > 0 and (w > max_w or h > max_h):
                scale = min(max_w / w, max_h / h)
                new_w = max(1, int(round(w * scale)))
                new_h = max(1, int(round(h * scale)))
                preview_bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

        rgb = np.ascontiguousarray(cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB))
        height, width = rgb.shape[:2]
        return QImage(rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888).copy()

    def _handle_bgr_frame(self, bgr, now, next_frame_time):
        """Deliver full-res frames to waiting capture callers and emit throttled previews."""
        with self._capture_cond:
            if self._capture_requested:
                self._captured_bgr = bgr.copy()
                self._capture_requested = False
                self._capture_cond.notify_all()

        if now >= next_frame_time:
            next_frame_time = now + self._frame_interval
            image = self._make_preview_qimage(bgr)
            self.frame_ready.emit(image, self._generation)

        return next_frame_time

    def run(self):
        set_frame_provider(self.capture_frame)
        use_webcam = get_bool("Camera", "USE_WEBCAM", fallback=False)

        camera = None
        cap = None
        active_auto_nodes = []
        auto_adjust_deadline = 0.0
        try:
            if use_webcam:
                cap = cv2.VideoCapture(0)
                if not cap.isOpened():
                    raise RuntimeError("Cannot open webcam")

                latest_frame_time = time.monotonic()
                next_frame_time = 0.0
                while self._running:
                    with self._capture_lock:
                        auto_requested = self._auto_adjust_requested
                        self._auto_adjust_requested = False
                    if auto_requested:
                        print("WARNING: Auto Adjust is only supported on Basler cameras.")
                        self.auto_adjust_status.emit(False, self._generation)

                    ret, frame = cap.read()
                    now = time.monotonic()
                    if ret and frame is not None:
                        latest_frame_time = now
                        with self._capture_lock:
                            need_capture = self._capture_requested
                        if need_capture or now >= next_frame_time:
                            next_frame_time = self._handle_bgr_frame(frame, now, next_frame_time)
                    else:
                        if now - latest_frame_time > TIMELIMIT_WITHOUT_FRAMES:
                            raise RuntimeError("Camera timed out")
                        time.sleep(0.01)
            else:
                try:
                    from pypylon import pylon
                except ImportError:
                    raise RuntimeError("pypylon is not installed")

                factory = pylon.TlFactory.GetInstance()
                devices = factory.EnumerateDevices()
                if not devices:
                    raise RuntimeError("No camera found")
                camera = pylon.InstantCamera(factory.CreateDevice(devices[0]))
                camera.Open()

                converter = pylon.ImageFormatConverter()
                converter.OutputPixelFormat = pylon.PixelType_BGR8packed
                camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)

                latest_frame_time = time.monotonic() # we run this monotonic to count - since a counter doesn't account for FPS variations and a clock could be changed mid-program. Was suggested in documentation.
                next_frame_time = 0.0
                while self._running:
                    with self._capture_lock:
                        auto_requested = self._auto_adjust_requested
                        self._auto_adjust_requested = False

                    if auto_requested:
                        triggered = []
                        for node_name in AUTO_ADJUST_NODES:
                            node = getattr(camera, node_name, None)
                            if node is None:
                                continue
                            try:
                                if _node_is_writable(pylon, node):
                                    _set_node_value(node, "Once")
                                    triggered.append(node_name)
                            except Exception as exc:
                                print(f"WARNING: Could not trigger {node_name}: {exc}")

                        if triggered:
                            active_auto_nodes = triggered
                            auto_adjust_deadline = time.monotonic() + AUTO_ADJUST_TIMEOUT_S
                            print(f"Auto Adjust started: {', '.join(triggered)}")
                            self.auto_adjust_status.emit(True, self._generation)
                        else:
                            print("WARNING: No writable Basler auto-adjust features found.")
                            self.auto_adjust_status.emit(False, self._generation)

                    res = camera.RetrieveResult(TIMEOUT_MS, pylon.TimeoutHandling_Return)
                    try:
                        if res is not None and res.IsValid() and res.GrabSucceeded():
                            now = time.monotonic()
                            latest_frame_time = now
                            if active_auto_nodes:
                                still_running = []
                                for node_name in active_auto_nodes:
                                    node = getattr(camera, node_name, None)
                                    try:
                                        if node is not None and _get_node_value(node) == "Once":
                                            still_running.append(node_name)
                                    except Exception:
                                        pass
                                if not still_running or now >= auto_adjust_deadline:
                                    if still_running:
                                        print(f"WARNING: Auto Adjust timed out waiting for: {', '.join(still_running)}")
                                    else:
                                        print("Auto Adjust complete.")
                                    active_auto_nodes = []
                                    self.auto_adjust_status.emit(False, self._generation)
                                else:
                                    active_auto_nodes = still_running

                            with self._capture_lock:
                                need_capture = self._capture_requested
                            if need_capture or now >= next_frame_time:
                                bgr = converter.Convert(res).GetArray()
                                next_frame_time = self._handle_bgr_frame(bgr, now, next_frame_time)
                        else:
                            now = time.monotonic()
                            if active_auto_nodes and now >= auto_adjust_deadline:
                                print(f"WARNING: Auto Adjust timed out waiting for: {', '.join(active_auto_nodes)}")
                                active_auto_nodes = []
                                self.auto_adjust_status.emit(False, self._generation)
                            if now - latest_frame_time > TIMELIMIT_WITHOUT_FRAMES:
                                raise RuntimeError("Camera timed out")
                    finally:
                        if res is not None:
                            res.Release()   # buffer needs to be released
        except Exception as exc:
            msg = str(exc) if isinstance(exc, RuntimeError) and str(exc) == "pypylon is not installed" else f"Camera error: {exc}"
            with self._capture_cond:
                self._error = msg
            self.failed.emit(msg)
        finally:
            if active_auto_nodes:
                active_auto_nodes = []
                self.auto_adjust_status.emit(False, self._generation)
            if cap is not None:
                try:
                    cap.release()
                except Exception as exc:
                    print(f"WARNING: Error releasing webcam: {exc}")
            if camera is not None:
                try:
                    if camera.IsGrabbing():
                        camera.StopGrabbing()
                except Exception as exc:
                    print(f"WARNING: Error stopping camera grabbing: {exc}")
                try:
                    if camera.IsOpen():
                        camera.Close()
                except Exception as exc:
                    print(f"WARNING: Error closing camera: {exc}")
            clear_frame_provider(self.capture_frame)
            with self._capture_cond:
                self._closed = True
                self._capture_requested = False
                self._capture_cond.notify_all()
