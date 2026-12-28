"""Theme definitions (stylesheets and widget color palettes) for the GUI."""
#Holy fuck all CSS i GUI filen blev lite huvudvärks varning. Drar ut allt och lägger det här.

from dataclasses import dataclass


@dataclass(frozen=True)
class Theme:
    stylesheet: str
    field_locked: str
    field_edit: str
    image_box: str
    overlay: str
    divider: str
    warning_color: str
    error_color: str
    connected_bar: str
    disconnect_btn: str
    guide_title_color: str
    guide_subtitle_color: str
    guide_text_color: str
    guide_accent_color: str
    guide_must_do_bg: str
    guide_must_do_text: str
    guide_card_border: str
    guide_card_title_color: str
    guide_hr_color: str


DEFAULT_THEME = Theme(
    warning_color="#e6a200",
    error_color="#e05555",
    guide_title_color="#ffffff",
    guide_subtitle_color="#8cc2ff",
    guide_text_color="#e2ecf7",
    guide_accent_color="#38bdf8",
    guide_must_do_bg="#10243e",
    guide_must_do_text="#fff3d6",
    guide_card_border="#1e3e62",
    guide_card_title_color="#8cc2ff",
    guide_hr_color="#1e3e62",
    connected_bar="""
    QLabel {
        background-color: #1b7f46;
        color: #ffffff;
        border: 2px solid #2ecc71;
        border-radius: 10px;
        font-size: 18px;
        font-weight: bold;
    }
""",
    disconnect_btn="""
    QPushButton {
        background-color: #b71c1c;
        color: #ffffff;
        border: 2px solid #ff5252;
        border-radius: 8px;
        padding: 6px 16px;
        font-size: 14px;
        font-weight: bold;
    }
    QPushButton:hover {
        background-color: #d32f2f;
        border: 2px solid #ff8a80;
    }
    QPushButton:pressed {
        background-color: #8e1515;
    }
    QPushButton:disabled {
        background-color: #4a1c1c;
        color: #b08a8a;
        border: 2px solid #6e2c2c;
    }
""",
    divider="background-color: #cccccc;",
    field_locked="""
    QLineEdit, QLineEdit:read-only, QComboBox, QComboBox:disabled {
        background-color: #07111f;
        color: #8cc2ff;
        border: 1px solid #1e3e62;
        border-radius: 6px;
        padding: 4px 6px;
    }
""",
    field_edit="""
    QLineEdit, QComboBox {
        background-color: #162d4c;
        color: #ffffff;
        border: 2px solid #4a90e2;
        border-radius: 6px;
        padding: 4px 6px;
    }
    QComboBox QAbstractItemView {
        background-color: #ffffff;
        color: #000000;
        selection-background-color: #0078d7;
        selection-color: #ffffff;
    }
""",
    image_box="""
    QLabel {
        background-color: #07111f;
        border: 2px dashed #1e3e62;
        border-radius: 10px;
        color: #8cc2ff;
        font-size: 14px;
        font-weight: bold;
    }
""",
    overlay=(
        "background-color: rgba(7, 17, 31, 200); "
        "color: #ffffff; "
        "border: 1px solid #4a90e2; "
        "border-radius: 6px; "
        "padding: 6px 12px; "
        "margin-top: 8px; "
        "font-weight: bold;"
    ),
    stylesheet="""
    /* Main window and base backgrounds */
    QMainWindow, QWidget {
        background-color: #0b192c;
        color: #ffffff;
        font-family: "Segoe UI", Arial, sans-serif;
    }

    /* Top icon toolbar */
    QToolBar {
        background-color: #07111f;
        border-bottom: 1px solid #1e3e62;
        padding: 0px;
        spacing: 0px;                   
    }
    QToolButton {
        background-color: transparent;
        color: #b0c4de;
        border: none;
        border-radius: 0px;            
        padding: 12px 16px;
        min-width: 75px;
        font-weight: bold;
    }
    QToolButton:hover {
        background-color: #12253e;
        color: #ffffff;
    }
    QToolButton:pressed {
        background-color: #12253e;
        padding: 12px 16px;
    }
    QToolButton:checked {
        background-color: #1e3e62;
        color: #ffffff;
    }

    /* Push buttons (including the 5-column Run grid) */
    QPushButton {
        background-color: #162d4c;
        color: #ffffff;
        border: 1px solid #2b5485;
        border-radius: 10px;
        padding: 10px 14px;
        font-weight: bold;
    }
    QPushButton:hover {
        background-color: #1f406b;
        border: 1px solid #5aa2f8;
    }
    QPushButton:pressed {
        background-color: #0f2038;
    }
    QPushButton:disabled {
        background-color: #0e1d30;
        color: #6c829d;
        border: 1px solid #1a314d;
    }

    /* Checkboxes */
    QCheckBox {
        spacing: 8px;
        color: #ffffff;
        font-weight: bold;
    }
    QCheckBox::indicator {
        width: 18px;
        height: 18px;
        border: 1px solid #2b5485;
        border-radius: 4px;
        background-color: #07111f;
    }
    QCheckBox::indicator:hover {
        border: 1px solid #5aa2f8;
    }
    QCheckBox::indicator:checked {
        background-color: #4a90e2;
        border: 1px solid #8cc2ff;
    }

    /* Group boxes (Connection, Robot controls, etc.) */
    QGroupBox {
        border: 1px solid #1e3e62;
        border-radius: 8px;
        margin-top: 12px;
        padding-top: 10px;
        font-weight: bold;
        color: #ffffff;
    }
    QGroupBox::title {
        subcontrol-origin: margin;
        left: 12px;
        padding: 0 6px;
        color: #8cc2ff;
    }

    /* Inputs, dropdowns, and log output */
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit {
        background-color: #07111f;
        color: #ffffff;
        border: 1px solid #1e3e62;
        border-radius: 6px;
        padding: 5px;
    }
    QLineEdit:focus, QComboBox:focus, QPlainTextEdit:focus {
        border: 1px solid #4a90e2;
    }

    /* Inner tabs (from _build_tabs) */
    QTabWidget::pane {
        border: 1px solid #1e3e62;
        border-radius: 6px;
        background-color: #0b192c;
    }
    QTabBar::tab {
        background-color: #07111f;
        color: #b0c4de;
        padding: 8px 16px;
        border-top-left-radius: 6px;
        border-top-right-radius: 6px;
        margin-right: 2px;
    }
    QTabBar::tab:selected {
        background-color: #162d4c;
        color: #ffffff;
        border-bottom: 2px solid #4a90e2;
    }
    
    /* Scroll area on the Settings page */
    QScrollArea, QScrollArea > QWidget > QWidget {
        background-color: #0b192c;
        border: none;
    }

    /* Dropdown list popup items */
    QComboBox QAbstractItemView {
        background-color: #07111f;
        color: #ffffff;
        selection-background-color: #1e3e62;
        selection-color: #ffffff;
        border: 1px solid #4a90e2;
    }

    QToolTip {
        background-color: #162d4c;
        color: #ffffff;
        border: 1px solid #4a90e2;
        padding: 4px 8px;
    }

    /* Modern dark blue scrollbars */
    QScrollBar:vertical {
        background-color: #07111f;
        width: 10px;
        margin: 0px;
        border-radius: 5px;
    }
    QScrollBar::handle:vertical {
        background-color: #1e3e62;
        min-height: 25px;
        border-radius: 5px;
    }
    QScrollBar::handle:vertical:hover {
        background-color: #4a90e2;
    }
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
        height: 0px;
    }
""",
)

HIGH_CONTRAST_THEME = Theme(
    warning_color="#ffd600",
    error_color="#ff4d4d",
    guide_title_color="#ffffff",
    guide_subtitle_color="#66ccff",
    guide_text_color="#ffffff",
    guide_accent_color="#66ccff",
    guide_must_do_bg="#000000",
    guide_must_do_text="#ffffff",
    guide_card_border="#ffffff",
    guide_card_title_color="#66ccff",
    guide_hr_color="#ffffff",
    connected_bar="""
    QLabel {
        background-color: #146c3a;
        color: #ffffff;
        border: 2px solid #4dff88;
        border-radius: 10px;
        font-size: 18px;
        font-weight: bold;
    }
""",
    disconnect_btn="""
    QPushButton {
        background-color: #a80000;
        color: #ffffff;
        border: 2px solid #ff6666;
        border-radius: 8px;
        padding: 6px 16px;
        font-size: 14px;
        font-weight: bold;
    }
    QPushButton:hover {
        background-color: #cc0000;
        border: 2px solid #ffffff;
    }
    QPushButton:pressed {
        background-color: #7a0000;
    }
    QPushButton:disabled {
        background-color: #330000;
        color: #997777;
        border: 2px solid #663333;
    }
""",
    divider="background-color: #ffffff;",
    field_locked="""
    QLineEdit, QLineEdit:read-only, QComboBox, QComboBox:disabled {
        background-color: #000000;
        color: #ffffff;
        border: 1px solid #888888;
        border-radius: 6px;
        padding: 4px 6px;
    }
""",
    field_edit="""
    QLineEdit, QComboBox {
        background-color: #000000;
        color: #ffffff;
        border: 2px solid #66ccff;
        border-radius: 6px;
        padding: 4px 6px;
    }
    QComboBox QAbstractItemView {
        background-color: #000000;
        color: #ffffff;
        selection-background-color: #66ccff;
        selection-color: #000000;
    }
""",
    image_box="""
    QLabel {
        background-color: #000000;
        border: 2px dashed #ffffff;
        border-radius: 10px;
        color: #66ccff;
        font-size: 14px;
        font-weight: bold;
    }
""",
    overlay=(
        "background-color: rgba(0, 0, 0, 235); "
        "color: #66ccff; "
        "border: 2px solid #66ccff; "
        "border-radius: 6px; "
        "padding: 6px 12px; "
        "margin-top: 8px; "
        "font-weight: bold;"
    ),
    stylesheet="""
    /* Main window and base backgrounds */
    QMainWindow, QWidget {
        background-color: #000000;
        color: #ffffff;
        font-family: "Segoe UI", Arial, sans-serif;
    }

    /* Top icon toolbar */
    QToolBar {
        background-color: #000000;
        border-bottom: 2px solid #ffffff;
        padding: 0px;
        spacing: 0px;
    }
    QToolButton {
        background-color: #000000;
        color: #ffffff;
        border: none;
        border-radius: 0px;
        padding: 12px 16px;
        min-width: 75px;
        font-weight: bold;
    }
    QToolButton:hover {
        background-color: #222222;
        color: #66ccff;
    }
    QToolButton:pressed {
        background-color: #66ccff;
        color: #000000;
        padding: 12px 16px;
    }
    QToolButton:checked {
        background-color: #66ccff;
        color: #000000;
    }

    /* Push buttons (including the 5-column Run grid) */
    QPushButton {
        background-color: #000000;
        color: #ffffff;
        border: 2px solid #ffffff;
        border-radius: 10px;
        padding: 10px 14px;
        font-weight: bold;
    }
    QPushButton:hover {
        background-color: #66ccff;
        color: #000000;
        border: 2px solid #66ccff;
    }
    QPushButton:pressed {
        background-color: #ffffff;
        color: #000000;
        border: 2px solid #66ccff;
    }
    QPushButton:disabled {
        background-color: #000000;
        color: #7a7a7a;
        border: 2px solid #555555;
    }

    /* Checkboxes */
    QCheckBox {
        spacing: 8px;
        color: #ffffff;
        font-weight: bold;
    }
    QCheckBox::indicator {
        width: 18px;
        height: 18px;
        border: 2px solid #ffffff;
        border-radius: 4px;
        background-color: #000000;
    }
    QCheckBox::indicator:hover {
        border: 2px solid #66ccff;
    }
    QCheckBox::indicator:checked {
        background-color: #66ccff;
        border: 2px solid #ffffff;
    }

    /* Group boxes (Connection, Appearance, Robot controls, etc.) */
    QGroupBox {
        border: 2px solid #ffffff;
        border-radius: 8px;
        margin-top: 12px;
        padding-top: 10px;
        font-weight: bold;
        color: #ffffff;
    }
    QGroupBox::title {
        subcontrol-origin: margin;
        left: 12px;
        padding: 0 6px;
        color: #66ccff;
    }

    /* Dock widgets */
    QDockWidget {
        color: #ffffff;
        font-weight: bold;
    }
    QDockWidget::title {
        background-color: #000000;
        color: #66ccff;
        border-bottom: 2px solid #ffffff;
        padding: 6px;
    }

    /* Inputs, dropdowns, and log output */
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit {
        background-color: #000000;
        color: #ffffff;
        border: 2px solid #ffffff;
        border-radius: 6px;
        padding: 5px;
    }
    QLineEdit:focus, QComboBox:focus, QPlainTextEdit:focus {
        border: 2px solid #66ccff;
    }

    /* Inner tabs (from _build_tabs) */
    QTabWidget::pane {
        border: 2px solid #ffffff;
        border-radius: 6px;
        background-color: #000000;
    }
    QTabBar::tab {
        background-color: #000000;
        color: #ffffff;
        border: 1px solid #ffffff;
        padding: 8px 16px;
        border-top-left-radius: 6px;
        border-top-right-radius: 6px;
        margin-right: 2px;
    }
    QTabBar::tab:selected {
        background-color: #66ccff;
        color: #000000;
        border: 2px solid #66ccff;
        font-weight: bold;
    }

    /* Scroll area on the Settings page */
    QScrollArea, QScrollArea > QWidget > QWidget {
        background-color: #000000;
        border: none;
    }

    QToolTip {
        background-color: #000000;
        color: #ffffff;
        border: 2px solid #66ccff;
        padding: 4px 8px;
    }

    /* Dropdown list popup items */
    QComboBox QAbstractItemView {
        background-color: #000000;
        color: #ffffff;
        selection-background-color: #66ccff;
        selection-color: #000000;
        border: 2px solid #ffffff;
    }

    /* High-contrast scrollbars */
    QScrollBar:vertical {
        background-color: #000000;
        width: 12px;
        margin: 0px;
        border: 1px solid #ffffff;
        border-radius: 5px;
    }
    QScrollBar::handle:vertical {
        background-color: #ffffff;
        min-height: 25px;
        border-radius: 5px;
    }
    QScrollBar::handle:vertical:hover {
        background-color: #66ccff;
    }
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
        height: 0px;
    }
""",
)


def get_theme(high_contrast: bool) -> Theme:
    """Return the active Theme object for the requested contrast mode."""
    return HIGH_CONTRAST_THEME if high_contrast else DEFAULT_THEME
