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
import threading

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.ini")

config = configparser.ConfigParser(allow_no_value=True)
_config_lock = threading.Lock()
_change_listeners = []


def add_change_listener(listener):
    """Register a callback ``listener(section, key, value)`` invoked after ``set_value``."""
    with _config_lock:
        if listener not in _change_listeners:
            _change_listeners.append(listener)


def remove_change_listener(listener):
    """Unregister a previously registered config change callback."""
    with _config_lock:
        if listener in _change_listeners:
            _change_listeners.remove(listener)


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
        config.read(CONFIG_PATH, encoding="utf-8")
        return config.get(section, key, fallback=fallback)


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
        config.read(CONFIG_PATH, encoding="utf-8")
        return config.getfloat(section, key, fallback=fallback)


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
        config.read(CONFIG_PATH, encoding="utf-8")
        return config.getint(section, key, fallback=fallback)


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
        config.read(CONFIG_PATH, encoding="utf-8")
        return config.getboolean(section, key, fallback=fallback)


def set_value(section, key, value):
    with _config_lock:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            lines = f.readlines()

        current_section = None
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith("["):
                current_section = stripped[1:-1]
            elif current_section == section and stripped.split("=", 1)[0].strip() == key:
                lines[i] = f"{line.split('=', 1)[0]}= {value}\n"
                break
        else:
            raise KeyError(f"Option {key!r} not found in section {section!r}")

        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            f.writelines(lines)

        listeners = list(_change_listeners)

    value_str = str(value)
    for listener in listeners:
        try:
            listener(section, key, value_str)
        except Exception:
            pass