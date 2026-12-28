import sys
import os

from PySide6.QtCore import Qt, QTimer, QSize
from PySide6.QtGui import QAction, QPixmap
from PySide6.QtWidgets import (
    QDockWidget, QGridLayout, QHBoxLayout, QLabel, QPushButton,
    QSizePolicy, QStyle, QVBoxLayout, QWidget,
)

from camera_feed import CameraFeed
from config_manager import get_int, CONFIG_PATH
from gui import MainWindow
class LiveFeedWindow(MainWindow):
    def __init__(self):
        super().__init__()
        self.camera_feed = None
        self.feed_generation = 0
        self._user_stopped = False

        self.feed_dock = QDockWidget("Live feed", self)
        self.feed_dock.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        self.feed_dock.setWidget(self._build_feed_widget())
        self.feed_dock.visibilityChanged.connect(self._on_dock_visibility)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.feed_dock)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        spacer.setStyleSheet("background: transparent; border: none;")
        self.toolbar.addWidget(spacer)

        base_dir = os.path.dirname(os.path.abspath(CONFIG_PATH))
        logo_path = os.path.join(base_dir, "icons", "uw_white.png")
        logo_pixmap = QPixmap(logo_path)

        if not logo_pixmap.isNull():
            logo_pixmap = logo_pixmap.scaledToHeight(
                56, Qt.TransformationMode.SmoothTransformation
            )
            logo_label = QLabel()
            logo_label.setPixmap(logo_pixmap)
            logo_label.setContentsMargins(0, 0, 60, 0)
            logo_label.setStyleSheet("background: transparent;")
            self.toolbar.addWidget(logo_label)

        self.feed_btn = QPushButton("Close Live Feed")
        self.feed_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.feed_btn.clicked.connect(self._toggle_live_feed_dock)
        self.feed_btn.setFixedWidth(self.feed_btn.sizeHint().width() + 16)
        self.toolbar.addWidget(self.feed_btn)

        right_margin = QWidget()
        right_margin.setFixedWidth(10)
        right_margin.setStyleSheet("background: transparent; border: none;")
        self.toolbar.addWidget(right_margin)

        self.apply_theme(self.high_contrast)
        QTimer.singleShot(0, self._auto_start_feed)

    def _toggle_live_feed_dock(self):
        self.feed_dock.setVisible(not self.feed_dock.isVisible())


    def _build_feed_widget(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        row = QHBoxLayout()
        start_btn = QPushButton("Start")
        start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        start_btn.clicked.connect(self._on_start_clicked)
        stop_btn = QPushButton("Stop")
        stop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        stop_btn.clicked.connect(self._on_stop_clicked)
        row.addWidget(start_btn)
        row.addWidget(stop_btn)
        row.addStretch()
        layout.addLayout(row)

        preview_w = get_int("Camera", "PREVIEW_WIDTH", 640) // 2
        preview_h = get_int("Camera", "PREVIEW_HEIGHT", 480) // 2

        feed_row = QHBoxLayout()

        feed_container = QWidget()
        feed_container.setFixedSize(preview_w, preview_h)
        stack_layout = QGridLayout(feed_container)
        stack_layout.setContentsMargins(0, 0, 0, 0)

        self.feed_label = QLabel("Camera is off")
        self.feed_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.feed_label.setFixedSize(preview_w, preview_h)
        stack_layout.addWidget(self.feed_label, 0, 0)

        self.adjust_overlay = QLabel("Adjusting...")
        self.adjust_overlay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.adjust_overlay.setStyleSheet(self.theme.overlay)
        self.adjust_overlay.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.adjust_overlay.hide()
        stack_layout.addWidget(
            self.adjust_overlay,
            0,
            0,
            Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter,
        )

        side_col = QVBoxLayout()
        self.auto_adjust_btn = QPushButton("Auto Adjust")
        self.auto_adjust_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.auto_adjust_btn.setEnabled(False)
        self.auto_adjust_btn.clicked.connect(self._on_auto_adjust_clicked)
        side_col.addWidget(self.auto_adjust_btn)
        side_col.addStretch()

        feed_row.addWidget(feed_container)
        feed_row.addLayout(side_col)
        feed_row.addStretch()

        layout.addLayout(feed_row)
        layout.addStretch()
        return widget

    def _auto_start_feed(self):
        if not self._user_stopped and self.camera_feed is None:
            self.start_camera_feed()

    def _on_start_clicked(self):
        self._user_stopped = False
        self.start_camera_feed()

    def _on_stop_clicked(self):
        self._user_stopped = True
        self.stop_camera_feed()

    def start_camera_feed(self):
        if not self.stop_camera_feed():
            return
        gen = self.feed_generation
        feed = CameraFeed(
            generation=gen,
            parent=self,
            preview_size=(self.feed_label.width(), self.feed_label.height()),
        )
        feed.frame_ready.connect(self.show_frame)
        feed.auto_adjust_status.connect(self._on_auto_adjust_status)
        feed.failed.connect(lambda msg, g=gen: self._on_feed_failed(msg, g))
        feed.finished.connect(lambda f=feed: self._on_feed_finished(f))
        self.camera_feed = feed
        self._set_adjusting(False)
        feed.start()

    def stop_camera_feed(self):
        self.feed_generation += 1
        self.feed_label.clear()
        self.feed_label.setText("Camera is off")

        if self.camera_feed is not None:
            self.camera_feed.stop()
            if not self.camera_feed.wait(2000):
                print("ERROR: Camera feed thread did not stop within 2 seconds", file=sys.stderr)
                self._set_adjusting(False)
                return False
            self.camera_feed = None
        self._set_adjusting(False)
        return True

    def _on_auto_adjust_clicked(self):
        if self.camera_feed is None or not self.camera_feed.isRunning():
            print("Live feed must be running to Auto Adjust.")
            return
        self._set_adjusting(True)
        self.camera_feed.trigger_auto_adjust()

    def _on_auto_adjust_status(self, is_adjusting, generation):
        if generation != self.feed_generation:
            return
        self._set_adjusting(is_adjusting)

    def _set_adjusting(self, adjusting):
        self.adjust_overlay.setVisible(adjusting)
        if adjusting:
            self.adjust_overlay.raise_()
        self.auto_adjust_btn.setEnabled(not adjusting and self.camera_feed is not None)

    def _on_feed_failed(self, msg, generation):
        print(f"ERROR: {msg}", file=sys.stderr)
        if generation == self.feed_generation:
            self.feed_label.clear()
            self.feed_label.setText("Camera error")
            self._set_adjusting(False)
            self.auto_adjust_btn.setEnabled(False)

    def _on_feed_finished(self, feed):
        if self.camera_feed is feed:
            self.camera_feed = None
            self._set_adjusting(False)

    def show_frame(self, image, generation):
        if generation != self.feed_generation:
            return
        if image.size() != self.feed_label.size():
            image = image.scaled(
                self.feed_label.size(), Qt.AspectRatioMode.KeepAspectRatio
            )
        self.feed_label.setPixmap(QPixmap.fromImage(image))

    def _on_dock_visibility(self, visible):
        if hasattr(self, "feed_btn"):
            self.feed_btn.setText("Close Live Feed" if visible else "Open Live Feed")

        if not visible:
            if not self.isMinimized():
                self.stop_camera_feed()
        elif not self._user_stopped and self.camera_feed is None:
            self.start_camera_feed()


    def apply_theme(self, high_contrast):
        super().apply_theme(high_contrast)
        if hasattr(self, "adjust_overlay"):
            self.adjust_overlay.setStyleSheet(self.theme.overlay)

    def closeEvent(self, event):
        self.stop_camera_feed()
        super().closeEvent(event)
