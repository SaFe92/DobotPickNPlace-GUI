"""Manage session log files and prune the oldest ones beyond the configured limit.

Logs are created in the directory configured by ``[Camera] OUTPUT_DIR`` in
``config.ini`` using timestamped filenames (``session_YYYYMMDD_HHMMSS.log``).
Whenever a new session log is opened, older ``session_*.log`` files are deleted
if more than ``[Camera] MAX_LOG_FILES`` (default: 30) exist.

Example:
    >>> from log_handler import open_session_log
    >>> log_file = open_session_log()
"""

import configparser
import os
import sys
from datetime import datetime

from config_manager import CONFIG_PATH, get_int, get_str

LOG_PREFIX = "session_"
LOG_SUFFIX = ".log"
LOG_TIMESTAMP_FORMAT = "session_%Y%m%d_%H%M%S.log"
DEFAULT_MAX_LOG_FILES = 30


def _log_sort_key(path):
    """Return a sort key that orders session log files from oldest to newest.

    Prefers the timestamp encoded in the filename so overlapping sessions
    (where an earlier session closed later and has a newer mtime) are still
    ordered by creation time. Falls back to modification time if the filename
    does not match ``LOG_TIMESTAMP_FORMAT``.
    """
    filename = os.path.basename(path)
    try:
        timestamp = datetime.strptime(filename, LOG_TIMESTAMP_FORMAT).timestamp()
    except ValueError:
        try:
            timestamp = os.path.getmtime(path)
        except OSError:
            timestamp = 0.0
    return (timestamp, filename)


def get_log_dir():
    """Return the normalized directory path where session logs are stored."""
    base_dir = os.path.dirname(os.path.abspath(CONFIG_PATH))
    try:
        output_dir = get_str("Camera", "OUTPUT_DIR", "./output")
    except (configparser.Error, OSError):
        output_dir = "./output"
    return os.path.normpath(os.path.join(base_dir, output_dir))


def cleanup_old_logs(log_dir, max_files=DEFAULT_MAX_LOG_FILES, keep_path=None):
    """Delete the oldest ``session_*.log`` files so at most ``max_files`` remain.

    Args:
        log_dir: Directory containing session log files.
        max_files: Maximum number of session log files to keep. If less than 1,
            no files are deleted.
        keep_path: Optional path to a log file (such as the currently open
            session log) that must never be deleted.

    Returns:
        List of file paths that were deleted.
    """
    if max_files < 1:
        return []

    log_files = []
    try:
        with os.scandir(log_dir) as entries:
            for entry in entries:
                if (
                    entry.is_file()
                    and entry.name.startswith(LOG_PREFIX)
                    and entry.name.endswith(LOG_SUFFIX)
                ):
                    log_files.append(entry.path)
    except OSError:
        return []

    excess = len(log_files) - max_files
    if excess <= 0:
        return []

    log_files.sort(key=_log_sort_key)
    keep_abs = os.path.abspath(keep_path) if keep_path is not None else None
    deleted = []

    for path in log_files:
        if keep_abs is not None and os.path.abspath(path) == keep_abs:
            continue
        try:
            os.remove(path)
            deleted.append(path)
            if len(deleted) >= excess:
                break
        except OSError as exc:
            print(
                f"WARNING: Could not delete old session log '{path}': {exc}",
                file=sys.__stderr__,
            )

    return deleted


def open_session_log(max_files=None):
    """Create a new timestamped session log file and prune old logs if needed.

    Args:
        max_files: Optional override for the maximum number of session log
            files to keep. When ``None``, reads ``[Camera] MAX_LOG_FILES`` from
            ``config.ini`` (falling back to ``DEFAULT_MAX_LOG_FILES``).

    Returns:
        An open UTF-8 writable file object, or ``None`` if creation failed.
    """
    out_dir = get_log_dir()
    if max_files is None:
        try:
            limit = get_int("Camera", "MAX_LOG_FILES", DEFAULT_MAX_LOG_FILES)
        except (ValueError, configparser.Error) as exc:
            print(
                f"WARNING: Invalid MAX_LOG_FILES setting ({exc}); "
                f"using default {DEFAULT_MAX_LOG_FILES}.",
                file=sys.__stderr__,
            )
            limit = DEFAULT_MAX_LOG_FILES
    else:
        limit = max_files

    try:
        os.makedirs(out_dir, exist_ok=True)
        name = datetime.now().strftime(LOG_TIMESTAMP_FORMAT)
        log_path = os.path.join(out_dir, name)
        log_file = open(log_path, "w", encoding="utf-8")
        cleanup_old_logs(out_dir, max_files=limit, keep_path=log_path)
        return log_file
    except OSError as exc:
        print(f"WARNING: Could not create session log file: {exc}", file=sys.__stderr__)
        return None
