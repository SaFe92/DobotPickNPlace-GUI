import configparser
import gc
import socket
import sys
import threading
from datetime import datetime
import numpy as np
import cv2

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Qt, QSize, QThread, QTimer
from PySide6.QtGui import QColor, QPainter, QPen, QTextCharFormat, QTextCursor, QImage, QPixmap, QActionGroup, QAction
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QDialog, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QPlainTextEdit, QProgressBar, QPushButton, QVBoxLayout, QWidget, QTabWidget, QGridLayout, QComboBox,
    QSizePolicy, QScrollArea, QStackedWidget, QToolBar, QStyle, QStyleOptionButton, QMessageBox
)

from config_manager import get_float, get_int, get_str, set_value
from log_handler import open_session_log
from functions import ( connect_robot, disconnect_robot as disconnect_robot_fn,
    move_to_home, save_current_orientation_as_home, 
    save_reference_c0, save_reference_c1, calibrate_system, run_pick, run_pick_all,
    pack_mode, unpack_mode)
from vision import load_model
from themes import get_theme


HARDWARE_SETUP_STEPS_HTML = """
<ol>
    <li>Turn on the Dobot and release the red <b>Emergency Stop</b> button.</li>
    <li>Make sure the workspace is clear and the camera is firmly mounted.</li>
    <li>Connect your computer to the same network as the robot (default IP: <code>192.168.5.1</code>).</li>
    <li>Open <b>Dobot Studio</b>, connect to the robot, and switch it to <b>TCP mode</b> before connecting here.</li>
</ol>
"""


def format_connection_error(exc, ip, port, stage="robot"):
    """Translate connection/model exceptions into a clear human-readable message."""
    if stage == "model":
        if isinstance(exc, FileNotFoundError):
            return (
                "Connected to the robot, but the local AI model file could not be found. "
                "Check LOCAL_WEIGHTS in Settings."
            )
        return f"Connected to the robot, but failed to load the AI model: {exc}"

    msg = str(exc)
    if isinstance(exc, RuntimeError) and msg.startswith("ROBOT_MODE_ERROR:"):
        try:
            mode = int(msg.split(":", 1)[1])
        except ValueError:
            mode = msg.split(":", 1)[1]
        if mode == 9:
            return (
                "The robot is in an Error state (mode 9). Release the Emergency Stop button "
                "and clear any alarms in DobotStudio Pro, then try again."
            )
        if mode == 4:
            return (
                "The robot could not be enabled (mode 4). Make sure the Emergency Stop is "
                "released and the robot is switched to TCP mode in DobotStudio Pro."
            )
        if mode == -1:
            return (
                f"Received an unexpected response from the robot at {ip}:{port}. "
                "Verify that the port is 29999 and the robot is in TCP mode."
            )
        return (
            f"The robot connected but is not ready (mode {mode}, expected 5 = Idle/Enabled). "
            "Check DobotStudio Pro and try again."
        )

    if isinstance(exc, (socket.timeout, TimeoutError)):
        return (
            f"Connection timed out while trying to reach {ip}:{port}. "
            "Check that the robot controller is powered on, your network cable or Wi-Fi is "
            "connected, and the IP address is correct."
        )
    if isinstance(exc, ConnectionRefusedError):
        return (
            f"Connection refused by {ip}:{port}. Check that the robot controller is powered on, "
            "TCP mode is enabled in DobotStudio Pro, and the port number is correct."
        )
    if isinstance(exc, socket.gaierror):
        return (
            f"Could not resolve the robot address '{ip}'. "
            "Check that the IP address is typed correctly."
        )
    if isinstance(exc, OSError):
        return (
            f"Network error while connecting to {ip}:{port}: {exc}. "
            "Check your network connection and IP address."
        )
    return f"Connection failed: {exc}"


class _ConnectSignals(QObject):
    progress = Signal(int, str)
    succeeded = Signal(object, object)
    failed = Signal(str)
    cancelled = Signal()


class ConnectDialog(QDialog):
    """Modal popup window guiding the user through connecting to the robot."""

    _BAR_CONNECTING_STYLE = """
        QProgressBar {
            background-color: #07111f;
            color: #ffffff;
            border: 2px solid #38bdf8;
            border-radius: 10px;
            text-align: center;
            font-size: 14px;
            font-weight: bold;
        }
        QProgressBar::chunk {
            background-color: #1d4ed8;
            border-radius: 8px;
        }
    """

    _BAR_SUCCESS_STYLE = """
        QProgressBar {
            background-color: #1b7f46;
            color: #ffffff;
            border: 2px solid #2ecc71;
            border-radius: 10px;
            text-align: center;
            font-size: 14px;
            font-weight: bold;
        }
        QProgressBar::chunk {
            background-color: #1b7f46;
            border-radius: 8px;
        }
    """

    _BAR_ERROR_STYLE = """
        QProgressBar {
            background-color: #b71c1c;
            color: #ffffff;
            border: 2px solid #ff5252;
            border-radius: 10px;
            text-align: center;
            font-size: 14px;
            font-weight: bold;
        }
        QProgressBar::chunk {
            background-color: #b71c1c;
            border-radius: 8px;
        }
    """

    def __init__(self, main_window, auto_close_ms=5000):
        super().__init__(main_window)
        self._main_window = main_window
        self._auto_close_seconds = max(1, round(auto_close_ms / 1000))
        self._remaining_seconds = 0
        self._connecting = False
        self._closed = False
        self._signals = None
        self._task = None
        self._cancel_event = threading.Event()
        self._delete_when_done = False

        self._close_timer = QTimer(self)
        self._close_timer.setInterval(1000)
        self._close_timer.timeout.connect(self._on_close_tick)

        self.setModal(True)
        self.setWindowTitle("Connect to Robot")
        self.setMinimumWidth(540)
        self.setStyleSheet(main_window.theme.stylesheet)

        theme = main_window.theme
        text_color = theme.guide_text_color
        border_color = theme.guide_accent_color
        bg_color = theme.guide_must_do_bg

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(14)

        # 1. Step-by-step guide (reuses exact User Guide hardware/network steps)
        guide_box = QGroupBox("Before Connecting — Step-by-Step")
        guide_box.setStyleSheet(f"""
            QGroupBox {{
                background-color: {bg_color};
                border: 2px solid {border_color};
                border-radius: 10px;
                margin-top: 12px;
                padding-top: 14px;
                font-size: 14px;
                font-weight: bold;
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 6px;
                color: {border_color};
            }}
        """)
        guide_layout = QVBoxLayout(guide_box)
        guide_layout.setContentsMargins(14, 14, 14, 14)

        guide_html = """
            <style>
                ol { margin-top: 2px; margin-bottom: 2px; padding-left: 20px; }
                li { margin-bottom: 8px; line-height: 1.5; }
            </style>
        """ + HARDWARE_SETUP_STEPS_HTML
        self.guide_label = QLabel(guide_html)
        self.guide_label.setWordWrap(True)
        self.guide_label.setTextFormat(Qt.RichText)
        self.guide_label.setStyleSheet(
            f"QLabel {{ color: {text_color}; font-size: 13px; background-color: transparent; }}"
        )
        guide_layout.addWidget(self.guide_label)
        layout.addWidget(guide_box)

        # 2. IP & Port inputs
        addr_box = QGroupBox("Robot Address")
        addr_row = QHBoxLayout(addr_box)
        addr_row.setContentsMargins(14, 12, 14, 12)
        addr_row.setSpacing(10)

        self.ip_edit = QLineEdit(get_str("Robot Connection", "ROBOT_IP", "192.168.5.1"))
        try:
            saved_port = get_int("Robot Connection", "ROBOT_PORT", 29999)
        except (ValueError, configparser.Error):
            saved_port = 29999
        self.port_edit = QLineEdit(str(saved_port))
        self.port_edit.setFixedWidth(80)

        addr_row.addWidget(QLabel("IP:"))
        addr_row.addWidget(self.ip_edit, stretch=1)
        addr_row.addWidget(QLabel("Port:"))
        addr_row.addWidget(self.port_edit)
        layout.addWidget(addr_box)

        # 3. Transforming Connect button / Progress bar
        self.action_stack = QStackedWidget()
        self.action_stack.setFixedHeight(52)

        self.connect_btn = QPushButton("Connect")
        self.connect_btn.setCursor(Qt.PointingHandCursor)
        self.connect_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.connect_btn.setStyleSheet(
            "QPushButton { font-size: 16px; font-weight: bold; border-radius: 10px; }"
        )
        self.connect_btn.clicked.connect(self.start_connection)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setAlignment(Qt.AlignCenter)
        self.progress_bar.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.progress_bar.setStyleSheet(self._BAR_CONNECTING_STYLE)

        self.action_stack.addWidget(self.connect_btn)
        self.action_stack.addWidget(self.progress_bar)
        layout.addWidget(self.action_stack)

        # 4. Human-readable error panel & Retry button (hidden initially)
        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet(
            "QLabel {"
            "  background-color: rgba(183, 28, 28, 45);"
            "  color: #ffb3b3;"
            "  border: 1px solid #ff5252;"
            "  border-radius: 8px;"
            "  padding: 10px 12px;"
            "  font-size: 13px;"
            "}"
        )
        self.error_label.hide()
        layout.addWidget(self.error_label)

        self.retry_btn = QPushButton("Try Again")
        self.retry_btn.setCursor(Qt.PointingHandCursor)
        self.retry_btn.setMinimumHeight(38)
        self.retry_btn.clicked.connect(self.start_connection)
        self.retry_btn.hide()
        layout.addWidget(self.retry_btn)

    def start_connection(self):
        if self._connecting:
            return
        self._close_timer.stop()
        self.error_label.hide()
        self.retry_btn.hide()

        ip = self.ip_edit.text().strip()
        port_text = self.port_edit.text().strip()

        if not ip:
            self._show_error("Please enter the robot's IP address (for example 192.168.5.1).")
            return

        try:
            port = int(port_text)
        except ValueError:
            self._show_error(
                f"'{port_text}' is not a valid port number. Enter a whole number (default: 29999)."
            )
            return

        if not (1 <= port <= 65535):
            self._show_error(
                f"Port {port} is out of range. Enter a port number between 1 and 65535 (default: 29999)."
            )
            return

        self.ip_edit.setEnabled(False)
        self.port_edit.setEnabled(False)
        self._connecting = True

        self.action_stack.setCurrentIndex(1)
        self.progress_bar.setStyleSheet(self._BAR_CONNECTING_STYLE)
        self.progress_bar.setValue(5)
        self.progress_bar.setFormat(f"Connecting to {ip}:{port}...")

        self._cleanup_signals()
        self._cancel_event = threading.Event()
        cancel_event = self._cancel_event
        existing_model = self._main_window.model

        signals = _ConnectSignals(self)
        signals.progress.connect(self._on_progress)
        signals.succeeded.connect(self._on_success)
        signals.failed.connect(self._on_failure)
        signals.cancelled.connect(self._on_cancelled)
        self._signals = signals

        def task():
            def _safe_emit(sig, *args):
                try:
                    sig.emit(*args)
                except RuntimeError:
                    pass

            def on_progress(pct, text):
                if not cancel_event.is_set():
                    _safe_emit(signals.progress, pct, text)

            robot = None
            stage = "robot"
            try:
                try:
                    robot = connect_robot(
                        ip,
                        port,
                        progress_callback=on_progress,
                        raise_on_error=True,
                    )
                except Exception as exc:
                    if cancel_event.is_set():
                        _safe_emit(signals.cancelled)
                    else:
                        _safe_emit(signals.failed, format_connection_error(exc, ip, port, stage="robot"))
                    return

                if cancel_event.is_set():
                    disconnect_robot_fn(robot)
                    _safe_emit(signals.cancelled)
                    return

                if existing_model is not None:
                    model = existing_model
                    on_progress(95, "AI model already loaded...")
                else:
                    stage = "model"
                    on_progress(90, "Loading AI model...")
                    try:
                        model = load_model()
                    except Exception as exc:
                        disconnect_robot_fn(robot)
                        if cancel_event.is_set():
                            _safe_emit(signals.cancelled)
                        else:
                            _safe_emit(signals.failed, format_connection_error(exc, ip, port, stage="model"))
                        return
                    if cancel_event.is_set():
                        disconnect_robot_fn(robot)
                        model = None
                        _safe_emit(signals.cancelled)
                        return
                    if model is not None:
                        print("Model load successfully!")

                if cancel_event.is_set():
                    disconnect_robot_fn(robot)
                    model = None
                    _safe_emit(signals.cancelled)
                    return

                _safe_emit(signals.succeeded, robot, model)
            except Exception as exc:
                if robot is not None:
                    disconnect_robot_fn(robot)
                if cancel_event.is_set():
                    _safe_emit(signals.cancelled)
                else:
                    _safe_emit(signals.failed, format_connection_error(exc, ip, port, stage=stage))

        runnable = Task(task)
        self._task = runnable
        self._main_window.pool.start(runnable)

    def _cleanup_signals(self):
        signals = self._signals
        self._signals = None
        if signals is not None:
            for sig in (signals.progress, signals.succeeded, signals.failed, signals.cancelled):
                try:
                    sig.disconnect()
                except RuntimeError:
                    pass
            signals.deleteLater()

    def _finish_lifecycle(self):
        self._task = None
        self._cleanup_signals()
        if self._delete_when_done:
            self._delete_when_done = False
            self._main_window._on_connect_dialog_finished(self)
            self.deleteLater()

    def _on_progress(self, pct, text):
        if self._closed:
            return
        self.progress_bar.setValue(pct)
        self.progress_bar.setFormat(text)

    def _on_success(self, robot, model):
        self._connecting = False
        if self._closed or self._cancel_event.is_set():
            if robot is not None:
                self._main_window._start_tracked_task(lambda r=robot: disconnect_robot_fn(r))
            if model is not None and model is not self._main_window.model:
                del model
                gc.collect()
            self._finish_lifecycle()
            return

        self._main_window.robot = robot
        self._main_window.model = model
        self._main_window._update_connection_ui()

        self.progress_bar.setStyleSheet(self._BAR_SUCCESS_STYLE)
        self.progress_bar.setValue(100)
        self._remaining_seconds = self._auto_close_seconds
        self.progress_bar.setFormat(f"Connected! Closing in {self._remaining_seconds}s...")
        self._close_timer.start()
        self._finish_lifecycle()

    def _on_cancelled(self):
        self._connecting = False
        self._finish_lifecycle()

    def _on_close_tick(self):
        self._remaining_seconds -= 1
        if self._remaining_seconds <= 0:
            self._close_timer.stop()
            self.accept()
        else:
            self.progress_bar.setFormat(f"Connected! Closing in {self._remaining_seconds}s...")

    def _show_error(self, message):
        self.action_stack.setCurrentIndex(1)
        self.progress_bar.setStyleSheet(self._BAR_ERROR_STYLE)
        self.progress_bar.setValue(100)
        self.progress_bar.setFormat("Connection Failed")
        self.error_label.setText(message)
        self.error_label.show()
        self.retry_btn.show()

    def _on_failure(self, message):
        self._connecting = False
        if not self._closed:
            self.ip_edit.setEnabled(True)
            self.port_edit.setEnabled(True)
            self._show_error(message)
        self._finish_lifecycle()

    def accept(self):
        self._close_timer.stop()
        super().accept()

    def reject(self):
        self._closed = True
        self._cancel_event.set()
        self._close_timer.stop()
        super().reject()

    def closeEvent(self, event):
        self._closed = True
        self._cancel_event.set()
        self._close_timer.stop()
        super().closeEvent(event)


class CrossCheckBox(QCheckBox):
    """QCheckBox that paints a crisp black X inside the checked indicator."""

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self.isChecked():
            return
        opt = QStyleOptionButton()
        self.initStyleOption(opt)
        rect = self.style().subElementRect(QStyle.SubElement.SE_CheckBoxIndicator, opt, self)
        inset = min(5, max(1, (min(rect.width(), rect.height()) - 2) // 2))
        x1 = rect.left() + inset
        y1 = rect.top() + inset
        x2 = rect.right() - inset
        y2 = rect.bottom() - inset
        if x1 >= x2 or y1 >= y2:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor("#000000"))
        pen.setWidthF(2.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawLine(x1, y1, x2, y2)
        painter.drawLine(x1, y2, x2, y1)
        painter.end()


class LogStream(QObject):
    line_written = Signal(str, str)  # (formatted line, level)

    def __init__(self, original_stream, level, lock, log_file):
        super().__init__()
        self._original = original_stream
        self._level = level          # "info" for stdout, "error" for stderr
        self._lock = lock            # shared by both streams, so lines don't mix
        self._log_file = log_file
        self._buffer = ""
        self.encoding = getattr(original_stream, "encoding", None) or "utf-8"

    def isatty(self):
        return False

    def detach_log_file(self):
        """Stop writing to the session log file before it is closed."""
        with self._lock:
            self._log_file = None

    def write(self, text):
        if not text:
            return 0
        if self._original is not None:
            self._original.write(text)
        with self._lock:
            self._buffer += text
            while "\n" in self._buffer:
                line, self._buffer = self._buffer.split("\n", 1)
                if line.strip():
                    self._emit_line(line)
        return len(text)

    def _emit_line(self, line):
        stamp = datetime.now().strftime("%H:%M:%S")
        formatted = f"[{stamp}] {line}"

        level = self._level
        if level == "info" and line.upper().startswith("WARN"):
            level = "warning"

        if self._log_file is not None:
            try:
                self._log_file.write(formatted + "\n")
                self._log_file.flush()
            except (OSError, ValueError):
                pass  # a full disk or closed file shouldn't stop the GUI

        try:
            self.line_written.emit(formatted, level)
        except RuntimeError:
            pass

    def flush(self):
        if self._original is not None:
            self._original.flush()

class TaskSignals(QObject):
    finished = Signal(object)
    error = Signal(str)
class Task(QRunnable):

    def __init__(self, fn):
        super().__init__()
        self.setAutoDelete(False)
        self.fn = fn
        self.signals = TaskSignals()

    def run(self):
        fn = self.fn
        try:
            result = fn() if fn is not None else None
            try:
                self.signals.finished.emit(result)
            except RuntimeError:
                pass
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            try:
                self.signals.error.emit(str(exc))
            except RuntimeError:
                pass
        finally:
            self.fn = None
class MainWindow(QMainWindow):
    _display_image_requested = Signal(object, object)

    def __init__(self):
        super().__init__()
        self._display_image_requested.connect(self._display_in_pyside_main)

        self.high_contrast = False
        self.theme = get_theme(False)
        self._settings_bindings = []
        self._category_dividers = []
        self._guide_settings_sections = {}
        self._guide_card_boxes = []
        self._guide_card_labels = []
        self._guide_sub_headers = []
        self._guide_sub_labels = []

        self.setWindowTitle("Dobot Pick-and-Place")
        self.showNormal()

        # 1. Initialize variables and existing components FIRST
        self.robot = None
        self.model = None
        self.marker_corners = None
        self._disconnecting = False
        self._pending_tasks = set()
        self._active_connect_dialog = None

        self.pool = QThreadPool()
        self.pool.setMaxThreadCount(1)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(1000)

        self.tab_widget = self._build_tabs()

        self._orig_stdout = sys.stdout
        self._orig_stderr = sys.stderr
        self.log_file = open_session_log()
        lock = threading.Lock()

        self.out_stream = LogStream(self._orig_stdout, "info", lock, self.log_file)
        self.err_stream = LogStream(self._orig_stderr, "error", lock, self.log_file)
        self.out_stream.line_written.connect(self.append_log)
        self.err_stream.line_written.connect(self.append_log)
        sys.stdout = self.out_stream
        sys.stderr = self.err_stream

        # 2. Build the Home page (large Connect button / Connected bar, Disconnect button, and Appearance toggle)
        home_page = QWidget()
        home_layout = QVBoxLayout(home_page)
        connect_section = QVBoxLayout()
        connect_section.setSpacing(10)

        self.home_connect_stack = QStackedWidget()
        self.home_connect_stack.setFixedHeight(64)

        self.home_connect_btn = QPushButton("Connect")
        self.home_connect_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.home_connect_btn.setStyleSheet(
            "QPushButton { font-size: 18px; font-weight: bold; }"
        )
        self.home_connect_btn.clicked.connect(self.open_connect_dialog)

        self.home_connected_bar = QLabel("Connected!")
        self.home_connected_bar.setAlignment(Qt.AlignCenter)
        self.home_connected_bar.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.home_connected_bar.setStyleSheet(self.theme.connected_bar)

        self.home_connect_stack.addWidget(self.home_connect_btn)
        self.home_connect_stack.addWidget(self.home_connected_bar)

        self.home_disconnect_btn = QPushButton("Disconnect")
        self.home_disconnect_btn.setFixedHeight(36)
        self.home_disconnect_btn.setFixedWidth(160)
        self.home_disconnect_btn.setCursor(Qt.PointingHandCursor)
        self.home_disconnect_btn.setStyleSheet(self.theme.disconnect_btn)
        self.home_disconnect_btn.clicked.connect(self.disconnect_robot)
        self.home_disconnect_btn.hide()

        connect_section.addWidget(self.home_connect_stack)
        connect_section.addWidget(self.home_disconnect_btn, alignment=Qt.AlignHCenter)
        home_layout.addLayout(connect_section)
        home_layout.addWidget(self._build_appearance_group())
        home_layout.addStretch(1)

        # 3. Create QStackedWidget for the pages
        self.pages = QStackedWidget(self)
        self.pages.addWidget(home_page)                                                    
        self.pages.addWidget(self._build_run_page())                                     
        self.pages.addWidget(self._build_settings_page())                                 
        self.pages.addWidget(self._build_user_guide_page())
        self.pages.currentChanged.connect(lambda idx: (
            self.log.setVisible(idx in (0, 1)),
            self.refresh_settings() if idx == 2 else None,
        ))

        # Put pages (stretch=7) above the log (stretch=1) so log stays compact at the bottom
        central_container = QWidget(self)
        main_vbox = QVBoxLayout(central_container)
        main_vbox.setContentsMargins(10, 10, 10, 10)
        main_vbox.setSpacing(8)
        main_vbox.addWidget(self.pages, stretch=7)
        main_vbox.addWidget(self.log, stretch=1)
        self.log.setMaximumHeight(160)  # Keeps the log compact and not too tall
        self.setCentralWidget(central_container)

        # 4. Create the toolbar (the top bar)
        toolbar = QToolBar("Main Menu", self)
        self.toolbar = toolbar
        toolbar.setIconSize(QSize(32, 32))
        toolbar.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        toolbar.setMovable(False)
        self.addToolBar(Qt.TopToolBarArea, toolbar)

        # 5. Create ActionGroup and connect the icons
        action_group = QActionGroup(self)
        action_group.setExclusive(True)

        home_icon = self.style().standardIcon(QStyle.SP_DirHomeIcon)
        run_icon = self.style().standardIcon(QStyle.SP_MediaPlay)
        settings_icon = self.style().standardIcon(QStyle.SP_FileDialogDetailedView)
        guide_icon = self.style().standardIcon(QStyle.StandardPixmap.SP_FileDialogContentsView)

        # Make sure the index matches the order in self.pages above
        self.add_tab(toolbar, action_group, home_icon, "Home", 0, selected=True)
        self.add_tab(toolbar, action_group, run_icon, "Run", 1)
        self.add_tab(toolbar, action_group, settings_icon, "Settings", 2)
        self.guide_action = self.add_tab(toolbar, action_group, guide_icon, "User guide", 3)

        for btn in self.findChildren(QPushButton):
            btn.setCursor(Qt.PointingHandCursor)

        self.apply_theme(False)


        if self.log_file is not None:
            print(f"Session log: {self.log_file.name}")
        print("Ready. Press Connect to connect to the robot.")

        try:
            c0_x = get_float("Calibration", "C0_PX_X", 0.0)
            c0_y = get_float("Calibration", "C0_PX_Y", 0.0)
            c1_x = get_float("Calibration", "C1_PX_X", 0.0)
            c1_y = get_float("Calibration", "C1_PX_Y", 0.0)
            if c0_x != 0.0 or c0_y != 0.0 or c1_x != 0.0 or c1_y != 0.0:
                self.marker_corners = np.array([[c0_x, c0_y], [c1_x, c1_y]], dtype=float)
                print("Loaded saved calibration from config.ini.")
        except (ValueError, configparser.Error) as exc:
            print(f"WARNING: Could not load saved calibration from config.ini: {exc}")

    def append_log(self, line, level):
        """Add one coloured line at the end of the log and scroll to it."""
        fmt = QTextCharFormat()
        if level == "error":
            fmt.setForeground(QColor(self.theme.error_color))
        elif level == "warning":
            fmt.setForeground(QColor(self.theme.warning_color))

        cursor = self.log.textCursor()
        cursor.movePosition(QTextCursor.End)
        cursor.insertText(line + "\n", fmt)
        self.log.setTextCursor(cursor)
        self.log.ensureCursorVisible()

    def closeEvent(self, event):
        self._disconnecting = True
        dialog = self._active_connect_dialog
        if dialog is not None:
            dialog._closed = True
            dialog._cancel_event.set()
            dialog._close_timer.stop()
        self.pool.waitForDone(5000)
        if self.robot is not None:
            robot = self.robot
            self.robot = None
            disconnect_robot_fn(robot)
        self._release_model_memory()
        print("Session ended.")
        self.out_stream.detach_log_file()
        self.err_stream.detach_log_file()
        sys.stdout = self._orig_stdout
        sys.stderr = self._orig_stderr
        if self.log_file is not None:
            self.log_file.close()
            self.log_file = None
        super().closeEvent(event)

    def add_tab(self, toolbar, group, icon, text, page_index, selected=False):
        action = QAction(icon, text, self)
        action.setCheckable(True)
        action.setChecked(selected)
        
        # Safely switch page when triggered
        action.triggered.connect(lambda checked=False, idx=page_index: self.pages.setCurrentIndex(idx))
        
        group.addAction(action)
        toolbar.addAction(action)
        return action

    def _build_run_page(self):
        """Build the Run page with compact 5-column buttons on top and tabs below."""
        page = QWidget()
        main_layout = QVBoxLayout(page)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(12)

        # Top section: compact 5-column button grid
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)

        buttons = [
            ("Home", self.go_home),
            ("Pack", self.pack),
            ("Unpack", self.unpack),
            ("Save Home", self.confirm_save_home),
            ("Calibrate", self.calibrate),
            ("Save C0", self.confirm_save_c0),
            ("Save C1", self.confirm_save_c1),
            ("Pick One", lambda: (
                self.tab_widget.setCurrentIndex(0),
                self.run_robot(
                    lambda: run_pick(
                        self.robot,
                        self.model,
                        self.marker_corners,
                        image_callback=lambda img: self.display_in_pyside(img, self.result_image_label)
                    )
                )
            )),
            ("Pick All", lambda: (
                self.tab_widget.setCurrentIndex(0),
                self.run_robot(
                    lambda: run_pick_all(
                        self.robot,
                        self.model,
                        self.marker_corners,
                        image_callback=lambda img: self.display_in_pyside(img, self.result_image_label)
                    )
                )
            ))
        ]

        columns = 5
        self.run_buttons = {}

        for index, (label, callback) in enumerate(buttons):
            row = index // columns
            col = index % columns

            btn = QPushButton(label)
            btn.setMinimumHeight(34) 
            if callback:
                btn.clicked.connect(callback)

            grid.addWidget(btn, row, col)
            self.run_buttons[label] = btn

        main_layout.addLayout(grid)

        # Bottom section: Segmentation and Calibration tabs
        main_layout.addWidget(self.tab_widget, stretch=1)

        return page

    def _confirm_action(self, title, text, action):
        """Show a confirmation dialog before overwriting a saved position."""
        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Warning)
        msg.setWindowTitle(title)
        msg.setText(text)
        msg.setStandardButtons(QMessageBox.Ok | QMessageBox.Cancel)
        msg.setDefaultButton(QMessageBox.Cancel)

        for btn in msg.buttons():
            btn.setCursor(Qt.PointingHandCursor)

        if msg.exec() == QMessageBox.Ok:
            action()

    def confirm_save_home(self):
        self._confirm_action(
            "Confirm Save Home",
            "Are you sure you want to overwrite the current Home position?",
            self.save_home
        )

    def confirm_save_c0(self):
        self._confirm_action(
            "Confirm Save C0",
            "Are you sure you want to overwrite the current C0 reference position?",
            lambda: self.run_robot(lambda: save_reference_c0(self.robot))
        )

    def confirm_save_c1(self):
        self._confirm_action(
            "Confirm Save C1",
            "Are you sure you want to overwrite the current C1 reference position?",
            lambda: self.run_robot(lambda: save_reference_c1(self.robot))
        )

    def _build_settings_page(self):
        """Build the Settings page containing the scrollable Config panel."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(15)

        schema = {
            "Camera": [
                {"key": "USE_WEBCAM", "options": ["0", "1"], "desc": "Camera source: 0 = Basler camera, 1 = standard webcam."},
                {"key": "OUTPUT_DIR", "max_len": 100, "desc": "Folder where session logs are saved (relative to config.ini)."},
                {"key": "MAX_LOG_FILES", "max_len": 10, "type": "int", "min": 1, "desc": "Maximum number of session log files to keep. Oldest files are deleted when exceeded."},
                {"key": "PREVIEW_WIDTH", "max_len": 10, "type": "int", "min": 2, "desc": "Preview width in pixels (displayed at half size in Live Feed). Restart needed."},
                {"key": "PREVIEW_HEIGHT", "max_len": 10, "type": "int", "min": 2, "desc": "Preview height in pixels (displayed at half size in Live Feed). Restart needed."},
            ],
            "Model": [
                {"key": "USE_LOCAL_MODEL", "options": ["0", "1"], "desc": "AI mode: 1 = local YOLO weights file, 0 = Roboflow cloud API."},
                {"key": "LOCAL_WEIGHTS", "max_len": 100, "desc": "Filename or path to the local YOLO .pt file (when USE_LOCAL_MODEL = 1)."},
                {"key": "ROBOFLOW_API_KEY", "max_len": 50, "desc": "Roboflow API key (used when USE_LOCAL_MODEL = 0)."},
                {"key": "ROBOFLOW_PROJECT", "max_len": 50, "desc": "Roboflow project name/slug (used when USE_LOCAL_MODEL = 0)."},
                {"key": "ROBOFLOW_MODEL_VERSION", "max_len": 10, "type": "int", "min": 1, "desc": "Roboflow model version number (used when USE_LOCAL_MODEL = 0)."},
                {"key": "CONFIDENCE_THRESHOLD", "max_len": 10, "type": "float", "min": 0.0, "max": 1.0, "desc": "Minimum AI confidence (0.0–1.0). Higher = fewer false detections."},
            ],
            "Calibration": [
                {"key": "ARUCO_DICT", "options": ["DICT_4X4_50", "DICT_5X5_50", "DICT_6X6_50", "DICT_ARUCO_ORIGINAL"], "desc": "ArUco marker dictionary used for calibration (must match printed marker)."},
            ],
            "Pick": [
                {"key": "PICK_Z", "max_len": 15, "type": "float", "desc": "Pick height in mm above Z_OFFSET where the suction cup grabs the object."},
                {"key": "SUCTION_DELAY", "max_len": 15, "type": "float", "min": 0.0, "desc": "Wait time in seconds after turning suction ON or OFF."},
                {"key": "X_OFFSET", "max_len": 15, "type": "float", "desc": "Robot X position (mm) of ArUco corner C0 (set by Save C0)."},
                {"key": "Y_OFFSET", "max_len": 15, "type": "float", "desc": "Robot Y position (mm) of ArUco corner C0 (set by Save C0)."},
                {"key": "Z_OFFSET", "max_len": 15, "type": "float", "desc": "Robot Z height (mm) at table surface reference (set by Save C0)."},
                {"key": "X1_REF", "max_len": 15, "type": "float", "desc": "Robot X position (mm) of ArUco corner C1 (set by Save C1)."},
                {"key": "Y1_REF", "max_len": 15, "type": "float", "desc": "Robot Y position (mm) of ArUco corner C1 (set by Save C1)."},
            ],
            "Robot Connection": [
                {"key": "ROBOT_SPEED", "max_len": 10, "type": "int", "min": 1, "max": 100, "desc": "Global robot speed percentage (1–100%)."},
                # {"key": "USER_COORD_INDEX", "max_len": 10, "type": "int", "min": 0, "max": 9},
                # {"key": "TOOL_INDEX", "max_len": 10, "type": "int", "min": 0, "max": 9},
            ],
            "Robot Position": [
                {"key": "SAFE_Z", "max_len": 15, "type": "float", "desc": "Safe travel height in mm. Robot lifts here before moving sideways."},
                {"key": "HOME_X", "max_len": 15, "type": "float", "desc": "Home X coordinate in mm (camera capture pose)."},
                {"key": "HOME_Y", "max_len": 15, "type": "float", "desc": "Home Y coordinate in mm (camera capture pose)."},
                {"key": "HOME_Z", "max_len": 15, "type": "float", "desc": "Home Z height in mm (camera capture pose)."},
                {"key": "HOME_RX", "max_len": 15, "type": "float", "desc": "Home tool orientation Rx in degrees."},
                {"key": "HOME_RY", "max_len": 15, "type": "float", "desc": "Home tool orientation Ry in degrees."},
                {"key": "HOME_RZ", "max_len": 15, "type": "float", "desc": "Home tool orientation Rz in degrees."},
                {"key": "DROP_X", "max_len": 15, "type": "float", "desc": "Drop zone X coordinate in mm where objects are released."},
                {"key": "DROP_Y", "max_len": 15, "type": "float", "desc": "Drop zone Y coordinate in mm where objects are released."},
                {"key": "DROP_Z", "max_len": 15, "type": "float", "desc": "Drop zone Z height in mm where objects are released."},
            ],
        }

        for section, fields in schema.items():
            self._add_category(layout, section, fields, cols=5)

        layout.addStretch(1)
        scroll.setWidget(content)
        return scroll


    def _build_user_guide_page(self):
        scroll = QScrollArea()
        self.guide_scroll = scroll
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(32, 28, 32, 28)
        layout.setSpacing(24)

        # Page header
        title = QLabel("User Guide — Dobot Pick-and-Place")
        subtitle = QLabel("How to install the required software, set up the hardware, and run the robot.")
        self._guide_title = title
        self._guide_subtitle = subtitle

        layout.addWidget(title)
        layout.addWidget(subtitle)

        # Highlighted mandatory first step banner
        must_do_box = QGroupBox("IMPORTANT — DO THIS FIRST")
        self._guide_must_do_box = must_do_box
        must_do_layout = QVBoxLayout(must_do_box)
        must_do_layout.setContentsMargins(22, 22, 22, 22)

        must_do_lbl = QLabel()
        must_do_lbl.setWordWrap(True)
        must_do_lbl.setTextFormat(Qt.RichText)
        must_do_lbl.setOpenExternalLinks(True)
        self._guide_must_do_lbl = must_do_lbl
        must_do_layout.addWidget(must_do_lbl)
        layout.addWidget(must_do_box)

        # Guide sections
        sections = [
            ("Connection", """
                <p>1. Open the <b>Home</b> tab and click the large <b>Connect</b> button to open the connection window.</p>
                <p>2. Follow the step-by-step checklist, verify the robot's <b>IP address</b> and <b>Port</b>, and click <b>Connect</b>.</p>
                <p>3. Watch the progress bar until it turns green (the window closes automatically after 5 seconds), or read the error message if something fails.</p>
            """),
            ("Calibration", """
                <p>1. Go to the <b>Run</b> tab and click <b>Home</b> to move the robot to its starting position.</p>
                <p>2. Place the ArUco marker in view of the camera.</p>
                <p>3. Click <b>Calibrate</b> and check the <i>Calibration</i> tab to confirm that the marker is inside the camera frame.</p>
                <p>4. Jog the robot to the reference corners and click <b>Save C0</b> and <b>Save C1</b>.</p>
            """),
            ("Pick and Place", """
                <p>• <b>Pick One:</b> Takes a photo, finds the object with the AI model, and runs one pick-and-place cycle. The result shows up under the <i>Segmentation</i> tab.</p>
                <p>• <b>Pick All:</b> Keeps detecting and picking objects in the workspace until none are left. Results appear under the <i>Segmentation</i> tab.</p>
                <p>• <b>Save Home:</b> Saves the robot's current position as the new Home position. <b>Important:</b> Saving a new Home position resets the calibration — you <b>must run the Calibration steps again</b> (<b>Calibrate</b>, <b>Save C0</b>, and <b>Save C1</b>) before picking.</p>
                <p><i>Note: Control buttons are disabled while the robot is moving.</i></p>
            """),
            ("Configuration", """
                <p>• Use the <b>Settings</b> tab to change pick offsets, robot speed, and camera/model settings.</p>
                <p>• Click <b>Edit</b> on a section to unlock its fields, update the values, and click <b>Save</b> to write them to <code>config.ini</code>.</p>
            """),
        ]

        # Build a group box card for each guide section
        for heading, body_html in sections:
            box = QGroupBox(heading)
            box_layout = QVBoxLayout(box)
            box_layout.setContentsMargins(22, 22, 22, 22)

            styled_html = """
                <style>
                    p { margin-top: 0px; margin-bottom: 14px; line-height: 1.65; }
                </style>
            """ + body_html

            lbl = QLabel(styled_html)
            lbl.setWordWrap(True)
            lbl.setTextFormat(Qt.RichText)
            self._guide_card_boxes.append(box)
            self._guide_card_labels.append(lbl)
            box_layout.addWidget(lbl)
            layout.addWidget(box)

        # Big unified Settings Reference box with jumpable subsections
        settings_guide = [
            ("Camera", """
                <ul>
                    <li><b>USE_WEBCAM:</b> Select camera source. <code>0</code> uses the industrial Basler camera via pylon (close pylon Viewer first). <code>1</code> uses a standard USB or laptop webcam via OpenCV.</li>
                    <li><b>OUTPUT_DIR:</b> Folder path (relative to <code>config.ini</code>) where session log files are stored.</li>
                    <li><b>MAX_LOG_FILES:</b> Maximum number of session log files kept in <code>OUTPUT_DIR</code> (default: <code>30</code>). When more exist, the oldest log files are deleted automatically.</li>
                    <li><b>PREVIEW_WIDTH / PREVIEW_HEIGHT:</b> Capture and preview size in pixels (minimum <code>2</code>). The Live Feed panel displays the stream at half this size. <i>Restart required after changing.</i></li>
                </ul>
            """),
            ("Model", """
                <ul>
                    <li><b>USE_LOCAL_MODEL:</b> Choose AI backend. <code>1</code> runs the local YOLO <code>.pt</code> weights file directly on your computer (works offline). <code>0</code> uses the Roboflow cloud API (requires internet). Takes effect next time you press <b>Connect</b>.</li>
                    <li><b>LOCAL_WEIGHTS:</b> Filename or path to the local YOLO <code>.pt</code> file used when <code>USE_LOCAL_MODEL = 1</code> (default: <code>weights.pt</code>).</li>
                    <li><b>ROBOFLOW_API_KEY / ROBOFLOW_PROJECT / ROBOFLOW_MODEL_VERSION:</b> Credentials and version number for your Roboflow cloud model (only used when <code>USE_LOCAL_MODEL = 0</code>).</li>
                    <li><b>CONFIDENCE_THRESHOLD:</b> Minimum AI confidence (<code>0.0</code>–<code>1.0</code>). Lower values detect more objects but may cause false detections; higher values are stricter.</li>
                </ul>
            """),
            ("Calibration", """
                <ul>
                    <li><b>ARUCO_DICT:</b> The ArUco marker dictionary used during calibration (for example <code>DICT_5X5_50</code>). Must match the physical printed marker placed in the workspace.</li>
                    <li><i>Note:</i> Pixel coordinates (<code>C0_PX_X/Y</code>, <code>C1_PX_X/Y</code>) are saved automatically in <code>config.ini</code> when you run <b>Calibrate</b>, and cleared if you save a new Home position.</li>
                </ul>
            """),
            ("Pick", """
                <ul>
                    <li><b>PICK_Z:</b> Height offset in mm added to <code>Z_OFFSET</code> when picking (<code>PICK_Z + Z_OFFSET</code>). Adjusts how far down the suction cup moves to reach the top of an object.</li>
                    <li><b>SUCTION_DELAY:</b> Wait time in seconds after switching the suction cup ON or OFF before the robot moves again.</li>
                    <li><b>X_OFFSET / Y_OFFSET / Z_OFFSET:</b> Robot coordinates (mm) at ArUco corner <b>C0</b>. Updated automatically when you jog to C0 and press <b>Save C0</b>.</li>
                    <li><b>X1_REF / Y1_REF:</b> Robot coordinates (mm) at ArUco corner <b>C1</b>. Updated automatically when you jog to C1 and press <b>Save C1</b>. Together with C0, these calculate scale and camera rotation.</li>
                </ul>
            """),
            ("Robot Connection", """
                <ul>
                    <li><b>ROBOT_SPEED:</b> Global robot movement speed percentage (<code>1</code>–<code>100</code>%). Takes effect immediately on <b>Save</b> if the robot is connected, and is also applied when connecting.</li>
                    <li><i>Note:</i> Robot IP address and Port are edited on the <b>Home</b> tab. User and Tool coordinate frames are fixed to index <code>0</code> to match the calibration math.</li>
                </ul>
            """),
            ("Robot Position", """
                <ul>
                    <li><b>SAFE_Z:</b> Safe travel height in mm. The robot always lifts to <code>SAFE_Z</code> before moving sideways between pick and drop points to avoid collisions.</li>
                    <li><b>HOME_X / Y / Z / RX / RY / RZ:</b> Camera capture and idle pose (mm and degrees). Updated automatically by <b>Save Home</b> (which also clears calibration so you must calibrate again).</li>
                    <li><b>DROP_X / DROP_Y / DROP_Z:</b> Base robot coordinates (mm) where picked objects are moved and released.</li>
                </ul>
            """),
        ]

        ref_box = QGroupBox("Settings Reference")
        self._guide_card_boxes.append(ref_box)
        ref_layout = QVBoxLayout(ref_box)
        ref_layout.setContentsMargins(22, 22, 22, 22)
        ref_layout.setSpacing(14)

        for idx, (sub_title, sub_html) in enumerate(settings_guide):
            if idx > 0:
                sep = QWidget()
                sep.setFixedHeight(1)
                sep.setStyleSheet(self.theme.divider)
                self._category_dividers.append(sep)
                ref_layout.addWidget(sep)

            sub_widget = QWidget()
            sub_widget.setStyleSheet("background-color: transparent;")
            sub_layout = QVBoxLayout(sub_widget)
            sub_layout.setContentsMargins(0, 4, 0, 4)
            sub_layout.setSpacing(6)

            sub_hdr = QLabel(sub_title)
            self._guide_sub_headers.append(sub_hdr)

            styled_sub_html = """
                <style>
                    ul { margin-top: 4px; margin-bottom: 4px; }
                    li { margin-bottom: 8px; line-height: 1.65; }
                </style>
            """ + sub_html

            sub_lbl = QLabel(styled_sub_html)
            sub_lbl.setWordWrap(True)
            sub_lbl.setTextFormat(Qt.RichText)
            self._guide_sub_labels.append(sub_lbl)

            sub_layout.addWidget(sub_hdr)
            sub_layout.addWidget(sub_lbl)
            ref_layout.addWidget(sub_widget)

            self._guide_settings_sections[sub_title] = sub_widget

        layout.addWidget(ref_box)

        layout.addStretch(1)
        scroll.setWidget(content)
        self._apply_user_guide_theme()
        return scroll

    def _apply_user_guide_theme(self):
        """Apply active Theme palette colors to all User Guide widgets."""
        if not hasattr(self, "_guide_must_do_box"):
            return
        t = self.theme
        self._guide_title.setStyleSheet(
            f"font-size: 26px; font-weight: bold; color: {t.guide_title_color}; margin-bottom: 4px;"
        )
        self._guide_subtitle.setStyleSheet(
            f"font-size: 16px; color: {t.guide_subtitle_color}; margin-bottom: 10px;"
        )
        self._guide_must_do_box.setStyleSheet(f"""
            QGroupBox {{
                background-color: {t.guide_must_do_bg};
                border: 2px solid {t.guide_accent_color};
                border-radius: 10px;
                margin-top: 16px;
                padding-top: 18px;
                font-size: 18px;
                font-weight: bold;
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 16px;
                padding: 0 8px;
                color: {t.guide_accent_color};
            }}
        """)
        self._guide_must_do_lbl.setText(f"""
            <style>
                p {{ margin-top: 0px; margin-bottom: 14px; line-height: 1.65; }}
                ul, ol {{ margin-top: 6px; margin-bottom: 16px; }}
                li {{ margin-bottom: 10px; line-height: 1.65; }}
            </style>

            <p style="font-size: 19px; color: {t.guide_accent_color};"><b>Install Required Software</b></p>

            <p style="font-size: 17px; color: {t.guide_title_color}; margin-top: 18px;"><b>DobotStudio Pro (Needed to put the robot in TCP mode)</b></p>
            <ul>
                <li><b>Windows:</b>
                    <ul>
                        <li>Go to the <a href="https://portal.dobot-robots.com/home" style="color: {t.guide_accent_color};">Dobot Download Center</a>, select <b>Educational Products &gt; Magician E6</b>, select <b>Software</b> under file types and download <b>DobotStudio Pro</b> for Windows (<code>.exe</code>).</li>
                        <li>Run the installer from your <b>Downloads</b> folder and accept any driver prompts during setup.</li>
                    </ul>
                </li>
                <li><b>macOS (Apple Silicon M1/M2/M3/M4):</b>
                    <ul>
                        <li>Open the <b>App Store</b> on your Mac and search for <b>Dobot Studio</b>, or open <a href="https://apps.apple.com/us/app/dobot-studio/id6740601641" style="color: {t.guide_accent_color};">Dobot Studio on the App Store</a>.</li>
                        <li>Install the <b>iPad version of Dobot Studio</b>.</li>
                    </ul>
                </li>
            </ul>

            <p style="font-size: 17px; color: {t.guide_title_color}; margin-top: 18px;"><b>Basler pylon Viewer (Needed for camera drivers and testing)</b></p>
            <ul>
                <li>Go to <a href="https://baslerweb.com" style="color: {t.guide_accent_color};">baslerweb.com</a> and search for <b>pylon camera software suite</b>, or open <a href="https://www.baslerweb.com/en/search/?q=pylon+camera+software+suite&amp;page=1&amp;type=software" style="color: {t.guide_accent_color};">Basler Software Downloads</a></li>
                <li><b>Windows:</b> Download the Windows installer (<code>.exe</code>), run it, and select the <b>Camera User</b> (or <b>Developer</b>) profile so the camera drivers are installed.</li>
                <li><b>macOS:</b> Download the macOS disk image (<code>.dmg</code>), open it, and run the <code>.pkg</code> installer inside.</li>
            </ul>

            <hr style="border: 1px solid {t.guide_hr_color}; margin: 22px 0;">

            <p style="font-size: 19px; color: {t.guide_accent_color};"><b>Hardware &amp; Network Setup</b></p>
        """ + HARDWARE_SETUP_STEPS_HTML)
        self._guide_must_do_lbl.setStyleSheet(f"""
            QLabel {{
                color: {t.guide_must_do_text};
                font-size: 16px;
                background-color: transparent;
            }}
        """)
        card_style = f"""
            QGroupBox {{
                border: 1px solid {t.guide_card_border};
                border-radius: 10px;
                margin-top: 16px;
                padding-top: 18px;
                font-size: 18px;
                font-weight: bold;
                color: {t.guide_title_color};
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 16px;
                padding: 0 8px;
                color: {t.guide_card_title_color};
            }}
        """
        lbl_style = f"""
            QLabel {{
                color: {t.guide_text_color};
                font-size: 16px;
                background-color: transparent;
            }}
        """
        sub_hdr_style = (
            f"font-size: 18px; font-weight: bold; color: {t.guide_accent_color}; background-color: transparent;"
        )
        for box in self._guide_card_boxes:
            box.setStyleSheet(card_style)
        for lbl in self._guide_card_labels:
            lbl.setStyleSheet(lbl_style)
        for sub_hdr in self._guide_sub_headers:
            sub_hdr.setStyleSheet(sub_hdr_style)
        for sub_lbl in self._guide_sub_labels:
            sub_lbl.setStyleSheet(lbl_style)




    def open_connect_dialog(self):
        if self.robot is not None or self._disconnecting or self._active_connect_dialog is not None:
            return
        dialog = ConnectDialog(self)
        self._active_connect_dialog = dialog
        dialog.exec()
        if dialog._connecting:
            dialog._delete_when_done = True
        else:
            dialog._cleanup_signals()
            if self._active_connect_dialog is dialog:
                self._active_connect_dialog = None
            dialog.deleteLater()

    def _on_connect_dialog_finished(self, dialog):
        if self._active_connect_dialog is dialog:
            self._active_connect_dialog = None

    def _update_connection_ui(self):
        if self.robot is not None:
            self.home_connect_stack.setCurrentWidget(self.home_connected_bar)
            self.home_disconnect_btn.setText("Disconnecting..." if self._disconnecting else "Disconnect")
            self.home_disconnect_btn.setEnabled(not self._disconnecting)
            self.home_disconnect_btn.show()
        else:
            self.home_connect_stack.setCurrentWidget(self.home_connect_btn)
            self.home_disconnect_btn.setText("Disconnect")
            self.home_disconnect_btn.setEnabled(True)
            self.home_disconnect_btn.hide()

    def _release_model_memory(self):
        self.model = None
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None:
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    if hasattr(torch.cuda, "ipc_collect"):
                        torch.cuda.ipc_collect()
            except Exception:
                pass
            try:
                mps_backend = getattr(torch.backends, "mps", None)
                if (
                    mps_backend is not None
                    and mps_backend.is_available()
                    and hasattr(torch, "mps")
                    and hasattr(torch.mps, "empty_cache")
                ):
                    torch.mps.empty_cache()
            except Exception:
                pass

    def _build_appearance_group(self):
        box = QGroupBox("Appearance")
        row = QHBoxLayout(box)

        self.high_contrast_toggle = CrossCheckBox("High-contrast black theme")
        self.high_contrast_toggle.setCursor(Qt.PointingHandCursor)
        self.high_contrast_toggle.toggled.connect(self.apply_theme)

        row.addWidget(self.high_contrast_toggle)
        row.addStretch(1)
        return box

    def apply_theme(self, high_contrast):
        """Switch between the default dark-blue theme and high-contrast black."""
        self.high_contrast = bool(high_contrast)
        self.theme = get_theme(self.high_contrast)
        self.setStyleSheet(self.theme.stylesheet)

        self.result_image_label.setStyleSheet(self.theme.image_box)
        self.aruco_image_label.setStyleSheet(self.theme.image_box)
        self.home_connected_bar.setStyleSheet(self.theme.connected_bar)
        self.home_disconnect_btn.setStyleSheet(self.theme.disconnect_btn)

        for _, _, w in self._settings_bindings:
            locked = w.isReadOnly() if isinstance(w, QLineEdit) else not w.isEnabled()
            w.setStyleSheet(self.theme.field_locked if locked else self.theme.field_edit)

        for line in self._category_dividers:
            line.setStyleSheet(self.theme.divider)

        self._apply_user_guide_theme()

    def _build_tabs(self):
        """Build the Segmentation and Calibration tabs for the Run page."""
        tabs = QTabWidget()

        # Tab 1: Segmentation
        seg_tab = QWidget()
        seg_layout = QVBoxLayout(seg_tab)
        seg_layout.setContentsMargins(12, 12, 12, 12)

        self.result_image_label = QLabel("Segmentation results will appear here")
        self.result_image_label.setAlignment(Qt.AlignCenter)
        self.result_image_label.setMinimumSize(1, 1)
        self.result_image_label.setStyleSheet(self.theme.image_box)
        seg_layout.addWidget(self.result_image_label)

        # Tab 2: Calibration
        cal_tab = QWidget()
        cal_layout = QVBoxLayout(cal_tab)
        cal_layout.setContentsMargins(12, 12, 12, 12)

        self.aruco_image_label = QLabel("ArUco marker detection will appear here")
        self.aruco_image_label.setAlignment(Qt.AlignCenter)
        self.aruco_image_label.setMinimumSize(1, 1)
        self.aruco_image_label.setStyleSheet(self.theme.image_box)
        cal_layout.addWidget(self.aruco_image_label)

        tabs.addTab(seg_tab, "Segmentation")
        tabs.addTab(cal_tab, "Calibration")
        return tabs

    @staticmethod
    def _set_combo_value(combo, val):
        items = [combo.itemText(i) for i in range(combo.count())]
        normalized = val
        if items[:2] == ["0", "1"] and len(items) == 2:
            low = val.strip().lower()
            if low in ("true", "yes", "on"):
                normalized = "1"
            elif low in ("false", "no", "off"):
                normalized = "0"
        if normalized and combo.findText(normalized) == -1:
            combo.addItem(normalized)
        combo.setCurrentText(normalized)

    def _add_category(self, layout, section, fields, cols=5):
        cat_box = QVBoxLayout()
        cat_box.setSpacing(8)

        header_row = QHBoxLayout()
        header = QLabel(section)
        header.setStyleSheet("font-weight: bold; font-size: 18px; margin-top: 8px;")
        header_row.addWidget(header)
        header_row.addStretch(1)

        help_btn = QPushButton("?")
        help_btn.setFixedWidth(44)
        help_btn.setToolTip(f"Open guide for {section} settings")
        help_btn.clicked.connect(lambda checked=False, s=section: self.open_guide_section(s))
        header_row.addWidget(help_btn)

        btn = QPushButton("Edit")
        btn.setFixedWidth(75)
        header_row.addWidget(btn)
        cat_box.addLayout(header_row)

        line = QWidget()
        line.setFixedHeight(1)
        line.setStyleSheet(self.theme.divider)
        self._category_dividers.append(line)
        cat_box.addWidget(line)

        section_widgets = []
        for i in range(0, len(fields), cols):
            row_box = QHBoxLayout()
            row_box.setSpacing(10)
            chunk = fields[i:i + cols]

            for f in chunk:
                key = f["key"]
                val = get_str(section, key, fallback="")

                box = QVBoxLayout()
                box.setSpacing(2)
                
                lbl = QLabel(key + ":")
                box.addWidget(lbl)

                if "options" in f:
                    w = QComboBox()
                    w.addItems(f["options"])
                    self._set_combo_value(w, val)
                    w.setEnabled(False)
                else:
                    w = QLineEdit()
                    w.setMaxLength(f.get("max_len", 30))
                    w.setText(val)
                    w.setReadOnly(True)

                desc = f.get("desc", "")
                if desc:
                    lbl.setToolTip(desc)
                    w.setToolTip(desc)

                w.setStyleSheet(self.theme.field_locked)
                w.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
                self._settings_bindings.append((section, key, w))
                box.addWidget(w)

                section_widgets.append((section, key, w, f))
                row_box.addLayout(box, stretch=1)

            for _ in range(cols - len(chunk)):
                row_box.addStretch(1)

            cat_box.addLayout(row_box)

        btn.clicked.connect(lambda: self.toggle_edit(section_widgets, btn))
        layout.addLayout(cat_box)

    def display_in_pyside(self, image_bgr, label_widget=None):
        if QThread.currentThread() is not self.thread():
            img_copy = image_bgr.copy() if image_bgr is not None else None
            self._display_image_requested.emit(img_copy, label_widget)
            return
        self._display_in_pyside_main(image_bgr, label_widget)

    def _display_in_pyside_main(self, image_bgr, label_widget=None):
        if image_bgr is None:
            return
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = image_rgb.shape
        bytes_per_line = ch * w
        
        qt_image = QImage(image_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(qt_image)

        # Save to the matching pixmap variable so they never mix up
        if label_widget is self.aruco_image_label:
            self.aruco_pixmap = pixmap
        else:
            self.result_pixmap = pixmap

        self._rescale_image()

    def _rescale_image(self):
        # Rescale segmentation image if it exists
        if getattr(self, "result_pixmap", None) is not None:
            scaled_result = self.result_pixmap.scaled(
                self.result_image_label.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            self.result_image_label.setPixmap(scaled_result)

        # Rescale ArUco calibration image if it exists
        if getattr(self, "aruco_pixmap", None) is not None:
            scaled_aruco = self.aruco_pixmap.scaled(
                self.aruco_image_label.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            self.aruco_image_label.setPixmap(scaled_aruco)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._rescale_image()

    def _validate_field(self, key, val, spec):
        """Return an error message if val is invalid for spec"""
        val = val.strip()
        if not val:
            return f"{key} cannot be empty"

        ftype = spec.get("type", "str")
        if ftype == "int":
            try:
                num = int(val)
            except ValueError:
                return f"{key} must be a whole number (integer)."
        elif ftype == "float":
            try:
                num = float(val)
            except ValueError:
                return f"{key} must be a number (use '.' for decimals)."
        else:
            return None

        if "min" in spec and num < spec["min"]:
            return f"{key} must be at least {spec['min']}."
        if "max" in spec and num > spec["max"]:
            return f"{key} must be at most {spec['max']}."
        return None


    def toggle_edit(self, section_widgets, btn):
        first = section_widgets[0][2]
        locked = first.isReadOnly() if isinstance(first, QLineEdit) else not first.isEnabled()
        if not locked:
            for section, key, w, spec in section_widgets:
                if isinstance(w, QLineEdit):
                    err = self._validate_field(key, w.text(), spec)
                    if err is not None:
                        QMessageBox.warning(self, "Invalid Setting", err)
                        w.setFocus()
                        w.selectAll()
                        return

        reload_model = False
        for section, key, w, spec in section_widgets:
            if locked: # Extra kontroll, kan nog tas bort
                fresh = get_str(section, key, fallback="")
                if isinstance(w, QLineEdit):
                    w.setText(fresh)
                else:
                    self._set_combo_value(w, fresh)


            if isinstance(w, QLineEdit):
                w.setReadOnly(not locked)
                val = w.text().strip()
            else:
                w.setEnabled(locked)
                val = w.currentText()

            w.setStyleSheet(self.theme.field_edit if locked else self.theme.field_locked)

            if not locked:
                if section == "Model" and key in ("USE_LOCAL_MODEL", "LOCAL_WEIGHTS", 
                                                  "ROBOFLOW_API_KEY", "ROBOFLOW_PROJECT",
                                                  "ROBOFLOW_MODEL_VERSION"):
                    if get_str(section, key, fallback="") != val:
                        reload_model = True
                    
                set_value(section, key, val)
                if section == "Robot Connection" and key == "ROBOT_SPEED" and self.robot is not None:
                    speed = int(val)
                    robot = self.robot
                    def _on_speed_err(err):
                        if self.pages.currentIndex() == 2:
                            QMessageBox.warning(self, "Speed Update Failed", f"Could not update robot speed: {err}")
                    self.run_robot(
                        lambda r=robot, s=speed: r.set_speed(s) if r is not None else None,
                        on_error=_on_speed_err,
                    )
                    

        if not locked and reload_model and self.model is not None:
            print("Model settings changed - reloading AI model...")
            self.load_AI_model()

        if locked:
            first.setFocus()
            btn.setText("Save")
        else:
            btn.setText("Edit")

    def _start_tracked_task(self, fn, on_done=None, on_error=None):
        """Run a callable on the worker pool and clean up signal/task references afterward."""
        task = Task(fn)
        self._pending_tasks.add(task)
        completed = [False]

        def _cleanup():
            if completed[0]:
                return
            completed[0] = True
            self._pending_tasks.discard(task)
            for sig in (task.signals.finished, task.signals.error):
                try:
                    sig.disconnect()
                except RuntimeError:
                    pass
            task.signals.deleteLater()
            if on_done is not None:
                on_done()
            if not self._pending_tasks and not self._disconnecting:
                for btn in self.run_buttons.values():
                    btn.setEnabled(True)

        def _handle_finished(_=None):
            _cleanup()

        def _handle_error(err):
            if on_error is not None:
                on_error(err)
            _cleanup()

        task.signals.finished.connect(_handle_finished)
        task.signals.error.connect(_handle_error)
        self.pool.start(task)

    def disconnect_robot(self):
        if self._disconnecting or self.robot is None:
            return
        self._disconnecting = True
        for btn in self.run_buttons.values():
            btn.setEnabled(False)
        self._update_connection_ui()

        robot = self.robot
        self._start_tracked_task(
            lambda r=robot: disconnect_robot_fn(r),
            on_done=self._on_disconnect_complete,
        )

    def _on_disconnect_complete(self):
        self.robot = None
        self._release_model_memory()
        self._disconnecting = False
        self._update_connection_ui()

    def go_home(self):
        self.run_robot(lambda: move_to_home(self.robot))

    def pack(self):
        self.run_robot(lambda: pack_mode(self.robot))

    def unpack(self):
        self.run_robot(lambda: unpack_mode(self.robot))

    def save_home(self):
        def task():
            if save_current_orientation_as_home(self.robot):
                self.marker_corners = None
                print("WARNING: Home-position changed. Run Calibrate (and Save C0/C1 if Aruco-marker has moved).")
        self.run_robot(task)

    def calibrate(self):
        self.tab_widget.setCurrentIndex(1)
        def task():
            _, marker_corners, disp = calibrate_system(self.robot)
            if marker_corners is not None:
                self.display_in_pyside(disp, self.aruco_image_label)
                self.marker_corners = marker_corners
        self.run_robot(task)

    def load_AI_model(self):
        if self._disconnecting:
            return
        for btn in self.run_buttons.values():
            btn.setEnabled(False)
        loaded = [None]

        def task():
            loaded[0] = load_model()

        def on_error(err):
            if self.pages.currentIndex() == 2:
                QMessageBox.warning(self, "Model Reload Failed", f"Could not load AI model: {err}")

        def on_done():
            model = loaded[0]
            loaded[0] = None
            if self._disconnecting or self.robot is None:
                del model
                gc.collect()
                return
            if model is not None:
                old_model = self.model
                self.model = model
                del old_model
                gc.collect()
                print("Model load successfully!")

        self._start_tracked_task(task, on_done=on_done, on_error=on_error)

    def run_robot(self, fn, on_error=None):
        """Queue a robot command on the worker thread."""
        if self._disconnecting or self.robot is None:
            print("Not connected. Press Connect first.", file=sys.stderr)
            return

        for btn in self.run_buttons.values():
            btn.setEnabled(False)

        self._start_tracked_task(fn, on_error=on_error)

    def refresh_settings(self):
        for section, key, w in self._settings_bindings:
            is_locked = w.isReadOnly() if isinstance(w, QLineEdit) else not w.isEnabled()
            if not is_locked:
                continue
            fresh = get_str(section, key, fallback="")
            if isinstance(w, QLineEdit):
                w.setText(fresh)
            else:
                self._set_combo_value(w, fresh)

    def open_guide_section(self, section):
        """Switch to User Guide and scroll the matching Settings subsection to the top."""
        self.pages.setCurrentIndex(3)
        if hasattr(self, "guide_action"):
            self.guide_action.setChecked(True)

        target = self._guide_settings_sections.get(section)
        if target is not None and hasattr(self, "guide_scroll"):
            def _scroll_to_target():
                y = target.mapTo(self.guide_scroll.widget(), target.rect().topLeft()).y()
                self.guide_scroll.verticalScrollBar().setValue(max(0, y - 16))

            QTimer.singleShot(0, _scroll_to_target)

def run():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
