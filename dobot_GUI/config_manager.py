"""Read and write settings stored in ``config.ini``.

All other modules get their tunable values (robot IP, camera options, pick
height, ...) through the helpers in this file instead of hard-coding them.
Each getter re-reads the file on every call, so an edit to ``config.ini`` takes
effect the next time a value is requested, without restarting the GUI.

Example:
    >>> from config_manager import get_float
    >>> get_float("Pick", "PICK_Z", 10.0)
    10.0
"""

import configparser
import os
import tempfile
import threading

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.ini")

_config_lock = threading.Lock()


def _load_config():
    """Create a fresh ConfigParser and read CONFIG_PATH without interpolation."""
    parser = configparser.ConfigParser(allow_no_value=True, interpolation=None)
    parser.read(CONFIG_PATH, encoding="utf-8")
    return parser


def get_str(section, key, fallback=None):
    """Return a string value from the config file.

    Args:
        section: Name of the ``[section]`` in ``config.ini``.
        key: Name of the key inside the section.
        fallback: Value returned if the section or key is missing.

    Returns:
        The stored string, or ``fallback`` if it is not found.
    """
    with _config_lock:
        return _load_config().get(section, key, fallback=fallback)


def get_float(section, key, fallback=None):
    """Return a value from the config file parsed as a float.

    Args:
        section: Name of the ``[section]`` in ``config.ini``.
        key: Name of the key inside the section.
        fallback: Value returned if the section or key is missing.

    Returns:
        The stored value as a float, or ``fallback`` if it is not found.

    Raises:
        ValueError: If the stored value is present but is not a number.
    """
    with _config_lock:
        return _load_config().getfloat(section, key, fallback=fallback)


def get_int(section, key, fallback=None):
    """Return a value from the config file parsed as an integer.

    Args:
        section: Name of the ``[section]`` in ``config.ini``.
        key: Name of the key inside the section.
        fallback: Value returned if the section or key is missing.

    Returns:
        The stored value as an int, or ``fallback`` if it is not found.

    Raises:
        ValueError: If the stored value is present but is not an integer.
    """
    with _config_lock:
        return _load_config().getint(section, key, fallback=fallback)


def get_bool(section, key, fallback=None):
    """Return a value from the config file parsed as a boolean.

    Accepts the values ``1``/``0``, ``yes``/``no``, ``true``/``false`` and
    ``on``/``off`` (case-insensitive).

    Args:
        section: Name of the ``[section]`` in ``config.ini``.
        key: Name of the key inside the section.
        fallback: Value returned if the section or key is missing.

    Returns:
        The stored value as a bool, or ``fallback`` if it is not found.

    Raises:
        ValueError: If the stored value is not a recognised boolean.
    """
    with _config_lock:
        return _load_config().getboolean(section, key, fallback=fallback)


def set_value(section, key, value):
    val_str = str(value).replace("\r", "").replace("\n", "")
    target_key = key.lower()
    config_dir = os.path.dirname(os.path.abspath(CONFIG_PATH))

    with _config_lock:
        if os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                lines = f.readlines()
        else:
            lines = []

        current_section = None
        section_found = False
        section_last_content_idx = None
        section_indent = None
        updated = False

        for i, line in enumerate(lines):
            stripped = line.strip()
            if not stripped or stripped.startswith((";", "#")):
                continue
            if stripped.startswith("[") and "]" in stripped:
                current_section = stripped[1:stripped.index("]")].strip()
                if current_section == section:
                    section_found = True
                    section_last_content_idx = i
                continue

            if current_section == section:
                section_last_content_idx = i
                if "=" in stripped:
                    if section_indent is None:
                        section_indent = line[: len(line) - len(line.lstrip())]
                    if stripped.split("=", 1)[0].strip().lower() == target_key:
                        lines[i] = f"{line.split('=', 1)[0]}= {val_str}\n"
                        updated = True
                        break

        if not updated:
            indent = section_indent if section_indent is not None else ""
            new_line = f"{indent}{key} = {val_str}\n"
            if section_found and section_last_content_idx is not None:
                if not lines[section_last_content_idx].endswith("\n"):
                    lines[section_last_content_idx] += "\n"
                lines.insert(section_last_content_idx + 1, new_line)
            else:
                if lines and not lines[-1].endswith("\n"):
                    lines[-1] += "\n"
                if lines and lines[-1].strip():
                    lines.append("\n")
                lines.append(f"[{section}]\n")
                lines.append(f"    {key} = {val_str}\n")

        os.makedirs(config_dir, exist_ok=True)
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=config_dir, delete=False
            ) as tmp:
                tmp_path = tmp.name
                tmp.writelines(lines)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, CONFIG_PATH)
        except Exception:
            if tmp_path is not None and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise