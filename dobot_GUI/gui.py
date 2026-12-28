import os
import sys
import threading
from datetime import datetime
import numpy as np
import cv2

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Qt, QSize, QThread, QTimer, QPoint
from PySide6.QtGui import QColor, QPainter, QPen, QTextCharFormat, QTextCursor, QImage, QPixmap, QActionGroup, QAction, QIcon
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget, QTabWidget, QGridLayout, QComboBox,
    QSizePolicy, QScrollArea, QStackedWidget, QToolBar, QToolButton, QStyle, QStyleOptionButton, QMessageBox,
    QSplitter
)

from config_manager import CONFIG_PATH, get_float, get_int, get_str, set_value
from functions import ( connect_robot, move_to_home, save_current_orientation_as_home, 
    save_reference_c0, save_reference_c1, calibrate_system, run_pick, run_pick_all,
    pack_mode, unpack_mode)
from vision import load_model
from themes import get_theme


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


def open_session_log():
    base_dir = os.path.dirname(os.path.abspath(CONFIG_PATH))
    out_dir = os.path.normpath(os.path.join(base_dir, get_str("Camera", "OUTPUT_DIR", "./output")))
    try:
        os.makedirs(out_dir, exist_ok=True)
        name = datetime.now().strftime("session_%Y%m%d_%H%M%S.log")
        return open(os.path.join(out_dir, name), "w", encoding="utf-8")
    except OSError as exc:
        print(f"WARNING: Could not create session log file: {exc}", file=sys.__stderr__)
        return None


class LogStream(QObject):
    line_written = Signal(str, str)  # (formatted line, level)

    def __init__(self, original_stream, level, lock, log_file):
        super().__init__()
        self._original = original_stream
        self._level = level          # "info" for stdout, "error" for stderr
        self._lock = lock            # shared by both streams, so lines don't mix
        self._log_file = log_file
        self._buffer = ""

    def write(self, text):
        if not text:
            return
        self._original.write(text)
        with self._lock:
            self._buffer += text
            while "\n" in self._buffer:
                line, self._buffer = self._buffer.split("\n", 1)
                if line.strip():
                    self._emit_line(line)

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
            except OSError:
                pass  # a full disk shouldn't stop the GUI

        self.line_written.emit(formatted, level)

    def flush(self):
        self._original.flush()

class TaskSignals(QObject):
    finished = Signal(object)
    error = Signal(str)
class Task(QRunnable):

    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.signals = TaskSignals()

    def run(self):
        try:
            result = self.fn()
            self.signals.finished.emit(result)
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            self.signals.error.emit(str(exc))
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

        self.setWindowTitle("Dobot Pick-and-Place")
        self.showNormal()

        # 1. Initialize variables and existing components FIRST
        self.robot = None
        self.model = None
        self.marker_corners = None

        self.pool = QThreadPool()
        self.pool.setMaxThreadCount(1)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)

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

        # 2. Build the Home page (Connection group and Appearance toggle at the top)
        home_page = QWidget()
        home_layout = QVBoxLayout(home_page)
        home_layout.addWidget(self._build_connection_group())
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

        splitter = QSplitter(Qt.Orientation.Vertical, self)
        splitter.addWidget(self.pages)
        splitter.addWidget(self.log)
        splitter.setHandleWidth(8)
        splitter.setChildrenCollapsible(False)
        splitter.setSizes([700, 140])
        splitter.setStyleSheet("""
            QSplitter::handle {
                background-color: #2b4c7e;
                border-radius: 3px;
                margin: 2px 40px;
            }
            QSplitter::handle:hover {
                background-color: #38bdf8;
            }
        """)

        central_container = QWidget(self)
        main_vbox = QVBoxLayout(central_container)
        main_vbox.setContentsMargins(10, 10, 10, 10)
        main_vbox.addWidget(splitter)
        self.setCentralWidget(central_container)
        
        # 4. Create the toolbar (the top bar)
        self.toolbar = QToolBar("Main Menu", self)
        self.toolbar.setIconSize(QSize(32, 32))
        self.toolbar.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.toolbar.setMovable(False)
        self.addToolBar(Qt.TopToolBarArea, self.toolbar)

        # 5. Create ActionGroup and connect the icons
        action_group = QActionGroup(self)
        action_group.setExclusive(True)

        home_icon = self.load_icon("house.svg")
        run_icon = self.load_icon("play.svg")
        settings_icon = self.load_icon("settings.svg")
        guide_icon = self.load_icon("file-question-mark.svg")

        # Make sure the index matches the order in self.pages above
        self.add_tab(self.toolbar, action_group, home_icon, "Home", 0, selected=True)
        self.add_tab(self.toolbar, action_group, run_icon, "Run", 1)
        self.add_tab(self.toolbar, action_group, settings_icon, "Settings", 2)
        self.guide_action = self.add_tab(self.toolbar, action_group, guide_icon, "User guide", 3)

        for btn in self.findChildren(QPushButton):
            btn.setCursor(Qt.PointingHandCursor)

        self.apply_theme(False)


        if self.log_file is not None:
            print(f"Session log: {self.log_file.name}")
        print("Ready. Enter the robot's IP and port, then press Connect.")

        c0_x = get_float("Calibration", "C0_PX_X", 0.0)
        c0_y = get_float("Calibration", "C0_PX_Y", 0.0)
        c1_x = get_float("Calibration", "C1_PX_X", 0.0)
        c1_y = get_float("Calibration", "C1_PX_Y", 0.0)
        if c0_x != 0.0 or c0_y != 0.0 or c1_x != 0.0 or c1_y != 0.0:
            self.marker_corners = np.array([[c0_x, c0_y], [c1_x, c1_y]], dtype=float)
            print("Loaded saved calibration from config.ini.")

    def load_icon(self, filename):
        base_dir = os.path.dirname(os.path.abspath(CONFIG_PATH))
        icon_path = os.path.join(base_dir, "icons", filename)
        return QIcon(icon_path)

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
        print("Session ended.")
        sys.stdout = self._orig_stdout
        sys.stderr = self._orig_stderr
        if self.log_file is not None:
            self.log_file.close()
        super().closeEvent(event)

    def add_tab(self, toolbar, group, icon, text, page_index, selected=False):
        action = QAction(icon, text, self)
        action.setCheckable(True)
        action.setChecked(selected)
        
        # Safely switch page when triggered
        action.triggered.connect(lambda checked=False, idx=page_index: self.pages.setCurrentIndex(idx))
        
        group.addAction(action)
        self.toolbar.addAction(action)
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
                # {"key": "MARKER_SIZE_MM", "max_len": 15, "type": "float", "min": 0.1},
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
        title.setStyleSheet("font-size: 26px; font-weight: bold; color: #ffffff; margin-bottom: 4px;")
        subtitle = QLabel("How to install the required software, set up the hardware, and run the robot.")
        subtitle.setStyleSheet("font-size: 16px; color: #8cc2ff; margin-bottom: 10px;")

        layout.addWidget(title)
        layout.addWidget(subtitle)

        # Highlighted mandatory first step banner
        must_do_box = QGroupBox("IMPORTANT — DO THIS FIRST")
        must_do_box.setStyleSheet("""
            QGroupBox {
                background-color: #10243e;
                border: 2px solid #38bdf8;
                border-radius: 10px;
                margin-top: 16px;
                padding-top: 18px;
                font-size: 18px;
                font-weight: bold;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 16px;
                padding: 0 8px;
                color: #38bdf8;
            }
        """)
        must_do_layout = QVBoxLayout(must_do_box)
        must_do_layout.setContentsMargins(22, 22, 22, 22)

        must_do_lbl = QLabel("""
            <style>
                p { margin-top: 0px; margin-bottom: 14px; line-height: 1.65; }
                ul, ol { margin-top: 6px; margin-bottom: 16px; }
                li { margin-bottom: 10px; line-height: 1.65; }
            </style>

            <p style="font-size: 19px; color: #38bdf8;"><b>Install Required Software</b></p>

            <p style="font-size: 17px; color: #ffffff; margin-top: 18px;"><b>DobotStudio Pro (Needed to put the robot in TCP mode)</b></p>
            <ul>
                <li><b>Windows:</b>
                    <ul>
                        <li>Go to the <a href="https://portal.dobot-robots.com/home" style="color: #38bdf8;">Dobot Download Center</a>, select <b>Educational Products > Magician E6</b>, select <b>Software</b> under file types and download <b>DobotStudio Pro</b> for Windows (<code>.exe</code>).</li>
                        <li>Run the installer from your <b>Downloads</b> folder and accept any driver prompts during setup.</li>
                    </ul>
                </li>
                <li><b>macOS (Apple Silicon M1/M2/M3/M4):</b>
                    <ul>
                        <li>Open the <b>App Store</b> on your Mac and search for <b>Dobot Studio</b>, or open <a href="https://apps.apple.com/us/app/dobot-studio/id6740601641" style="color: #38bdf8;">Dobot Studio on the App Store</a>.</li>
                        <li>Install the <b>iPad version of Dobot Studio</b>.</li>
                    </ul>
                </li>
            </ul>

            <p style="font-size: 17px; color: #ffffff; margin-top: 18px;"><b>Basler pylon Viewer (Needed for camera drivers and testing)</b></p>
            <ul>
                <li>Go to <a href="https://baslerweb.com" style="color: #38bdf8;">baslerweb.com</a> and search for <b>pylon camera software suite</b>, or open <a href="https://www.baslerweb.com/en/search/?q=pylon+camera+software+suite&page=1&type=software" style="color: #38bdf8;">Basler Software Downloads</a> </li>
                <li><b>Windows:</b> Download the Windows installer (<code>.exe</code>), run it, and select the <b>Camera User</b> (or <b>Developer</b>) profile so the camera drivers are installed.</li>
                <li><b>macOS:</b> Download the macOS disk image (<code>.dmg</code>), open it, and run the <code>.pkg</code> installer inside.</li>
            </ul>

            <hr style="border: 1px solid #1e3e62; margin: 22px 0;">

            <p style="font-size: 19px; color: #38bdf8;"><b>Hardware &amp; Network Setup</b></p>
            <ol>
                <li>Turn on the Dobot controller and release the red <b>Emergency Stop</b> button.</li>
                <li>Make sure the workspace is clear and the camera is firmly mounted.</li>
                <li>Connect your computer to the same network as the robot (default IP: <code>192.168.5.1</code>).</li>
                <li>Open <b>pylon Viewer</b> to check that the camera works and shows a live feed, then <b>close pylon Viewer</b> (only one program can access the camera at a time).</li>
                <li>Open <b>Dobot Studio</b>, connect to the robot, and switch it to <b>TCP mode</b> before connecting here.</li>
            </ol>
        """)
        must_do_lbl.setWordWrap(True)
        must_do_lbl.setTextFormat(Qt.RichText)
        must_do_lbl.setOpenExternalLinks(True)
        must_do_lbl.setStyleSheet("""
            QLabel {
                color: #fff3d6;
                font-size: 16px;
                background-color: transparent;
            }
        """)
        must_do_layout.addWidget(must_do_lbl)
        layout.addWidget(must_do_box)

        # Guide sections
        sections = [
            ("Connection", """
                <p>1. Open the <b>Home</b> tab and check that the robot's <b>IP address</b> and <b>Port</b> are correct.</p>
                <p>2. Click <b>Connect and Enable</b>. The AI model loads automatically in the background.</p>
                <p>3. Check the log at the bottom of the window until it says both the robot and model are ready.</p>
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
            box.setStyleSheet("""
                QGroupBox {
                    border: 1px solid #1e3e62;
                    border-radius: 10px;
                    margin-top: 16px;
                    padding-top: 18px;
                    font-size: 18px;
                    font-weight: bold;
                    color: #ffffff;
                }
                QGroupBox::title {
                    subcontrol-origin: margin;
                    left: 16px;
                    padding: 0 8px;
                    color: #8cc2ff;
                }
            """)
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
            lbl.setStyleSheet("""
                QLabel {
                    color: #e2ecf7;
                    font-size: 16px;
                    background-color: transparent;
                }
            """)
            box_layout.addWidget(lbl)
            layout.addWidget(box)

        # Big unified Settings Reference box with jumpable subsections
        settings_guide = [
            ("Camera", """
                <ul>
                    <li><b>USE_WEBCAM:</b> Select camera source. <code>0</code> uses the industrial Basler camera via pylon (close pylon Viewer first). <code>1</code> uses a standard USB or laptop webcam via OpenCV.</li>
                    <li><b>OUTPUT_DIR:</b> Folder path (relative to <code>config.ini</code>) where session log files are stored.</li>
                    <li><b>PREVIEW_WIDTH / PREVIEW_HEIGHT:</b> Capture and preview size in pixels (minimum <code>2</code>). The Live Feed panel displays the stream at half this size. <i>Restart required after changing.</i></li>
                </ul>
            """),
            ("Model", """
                <ul>
                    <li><b>USE_LOCAL_MODEL:</b> Choose AI backend. <code>1</code> runs the local YOLO <code>.pt</code> weights file directly on your computer (works offline). <code>0</code> uses the Roboflow cloud API (requires internet). Takes effect next time you press <b>Connect and Enable</b>.</li>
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
        ref_box.setStyleSheet("""
            QGroupBox {
                border: 1px solid #1e3e62;
                border-radius: 10px;
                margin-top: 16px;
                padding-top: 18px;
                font-size: 18px;
                font-weight: bold;
                color: #ffffff;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 16px;
                padding: 0 8px;
                color: #8cc2ff;
            }
        """)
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
            sub_hdr.setStyleSheet("font-size: 18px; font-weight: bold; color: #38bdf8; background-color: transparent;")

            styled_sub_html = """
                <style>
                    ul { margin-top: 4px; margin-bottom: 4px; }
                    li { margin-bottom: 8px; line-height: 1.65; }
                </style>
            """ + sub_html

            sub_lbl = QLabel(styled_sub_html)
            sub_lbl.setWordWrap(True)
            sub_lbl.setTextFormat(Qt.RichText)
            sub_lbl.setStyleSheet("""
                QLabel {
                    color: #e2ecf7;
                    font-size: 16px;
                    background-color: transparent;
                }
            """)

            sub_layout.addWidget(sub_hdr)
            sub_layout.addWidget(sub_lbl)
            ref_layout.addWidget(sub_widget)

            self._guide_settings_sections[sub_title] = sub_widget

        layout.addWidget(ref_box)    

        layout.addStretch(1)
        scroll.setWidget(content)
        return scroll




    def _build_connection_group(self):
        box = QGroupBox("Connection")
        row = QHBoxLayout(box)

        self.ip_edit = QLineEdit(get_str("Robot Connection", "ROBOT_IP", "192.168.5.1"))
        self.port_edit = QLineEdit(str(get_int("Robot Connection", "ROBOT_PORT", 29999)))
        self.port_edit.setFixedWidth(70)

        connect_btn = QPushButton("Connect and Enable")
        connect_btn.clicked.connect(self.on_connect)
        disconnect_btn = QPushButton("Disconnect")
        disconnect_btn.clicked.connect(self.disconnect_robot)

        row.addWidget(QLabel("IP:"))
        row.addWidget(self.ip_edit)
        row.addWidget(QLabel("Port:"))
        row.addWidget(self.port_edit)
        row.addWidget(connect_btn)
        row.addWidget(disconnect_btn)
        return box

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

        for _, _, w in self._settings_bindings:
            locked = w.isReadOnly() if isinstance(w, QLineEdit) else not w.isEnabled()
            w.setStyleSheet(self.theme.field_locked if locked else self.theme.field_edit)

        for line in self._category_dividers:
            line.setStyleSheet(self.theme.divider)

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
                    w.setCurrentText(val)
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
                    w.setCurrentText(fresh)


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
                    self.run_robot(lambda s=speed: self.robot.set_speed(s))
                    

        if not locked and reload_model and self.model is not None:
            print("Model settings changed - reloading AI model...")
            self.load_AI_model()

        if locked:
            first.setFocus()
            btn.setText("Save")
        else:
            btn.setText("Edit")

    def on_connect(self):
        try:
            port = int(self.port_edit.text())
        except ValueError:
            print("ERROR: Port must be a number.", file=sys.stderr)
            return
        ip = self.ip_edit.text().strip() or None
        def task():
            robot = connect_robot(ip, port)
            if robot is not None:
                self.robot = robot
        self.pool.start(Task(task))
        if self.model is not None:
            print("Model already loaded")
        else:
            self.load_AI_model()

    def disconnect_robot(self):
        if self.robot is not None:
            self.run_robot(self.robot.disconnect)
            self.robot = None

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
            mm_per_pixel, _, marker_corners, disp = calibrate_system(self.robot)
            if mm_per_pixel is not None and marker_corners is not None:
                self.display_in_pyside(disp, self.aruco_image_label)
                self.marker_corners = marker_corners
        self.run_robot(task)

    def load_AI_model(self):
        def task():
            model = load_model()
            if model is not None:
                self.model = model
                print("Model load successfully!")
        self.pool.start(Task(task))

    def run_robot(self, fn):
        """Queue a robot command on the worker thread."""
        if self.robot is None:
            print("Not connected. Press Connect first.", file=sys.stderr)
            return

        for btn in self.run_buttons.values():
            btn.setEnabled(False)

        self._active_task = Task(fn)
        self._active_task.signals.finished.connect(
            lambda _: [btn.setEnabled(True) for btn in self.run_buttons.values()]
        )
        self._active_task.signals.error.connect(
            lambda _: [btn.setEnabled(True) for btn in self.run_buttons.values()]
        )
        self.pool.start(self._active_task)

    def refresh_settings(self):
        for section, key, w in self._settings_bindings:
            is_locked = w.isReadOnly() if isinstance(w, QLineEdit) else not w.isEnabled()
            if not is_locked:
                continue
            fresh = get_str(section, key, fallback="")
            if isinstance(w, QLineEdit):
                w.setText(fresh)
            else:
                w.setCurrentText(fresh)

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
