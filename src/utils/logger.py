"""
src/utils/logger.py
─────────────────────────────────────────────────────────────────────────────
Centralized logging utility for the BreastGuard AI system.

Features:
  - Colored console output (INFO=green, WARNING=yellow, ERROR=red)
  - Automatic timestamped log files saved to log_dir
  - Named loggers (one per module) to trace which module logged what
  - JSON structured logging option for machine-readable logs
  - Rotating file handler to prevent log files from growing unbounded
  - Thread-safe: safe to use from DataLoader workers
─────────────────────────────────────────────────────────────────────────────
"""

import os
import sys
import json
import logging
import threading
from datetime import datetime
from logging.handlers import RotatingFileHandler
from typing import Optional


# ═══════════════════════════════════════════════════════════════════════════
#  ANSI color codes for terminal output
# ═══════════════════════════════════════════════════════════════════════════

RESET  = "\033[0m"
BOLD   = "\033[1m"
DIM    = "\033[2m"

# Foreground colors
BLACK   = "\033[30m"
RED     = "\033[31m"
GREEN   = "\033[32m"
YELLOW  = "\033[33m"
BLUE    = "\033[34m"
MAGENTA = "\033[35m"
CYAN    = "\033[36m"
WHITE   = "\033[37m"

# Bright variants
BRIGHT_RED    = "\033[91m"
BRIGHT_GREEN  = "\033[92m"
BRIGHT_YELLOW = "\033[93m"
BRIGHT_BLUE   = "\033[94m"
BRIGHT_CYAN   = "\033[96m"
BRIGHT_WHITE  = "\033[97m"

# Level → color mapping
LEVEL_COLORS = {
    "DEBUG":    DIM + CYAN,
    "INFO":     BRIGHT_GREEN,
    "WARNING":  BRIGHT_YELLOW,
    "ERROR":    BRIGHT_RED,
    "CRITICAL": BOLD + BRIGHT_RED,
}

# Level → emoji mapping (optional decoration)
LEVEL_ICONS = {
    "DEBUG":    "🔍",
    "INFO":     "ℹ️ ",
    "WARNING":  "⚠️ ",
    "ERROR":    "✗ ",
    "CRITICAL": "🚨",
}


# ═══════════════════════════════════════════════════════════════════════════
#  Custom formatters
# ═══════════════════════════════════════════════════════════════════════════

class ColoredFormatter(logging.Formatter):
    """
    Console formatter with ANSI color codes.

    Format:
        2024-01-15 14:23:01  [Trainer]  INFO  → Training epoch 5/50

    Colors:
        - Timestamp: dim white
        - Logger name: cyan
        - Level: varies by level
        - Message: white (INFO), yellow (WARNING), red (ERROR)
    """

    FMT_TEMPLATE = (
        "{dim}{asctime}{reset}  "
        "{cyan}[{name}]{reset}  "
        "{level_color}{levelname:<8}{reset}  "
        "{msg_color}{message}{reset}"
    )

    def __init__(self, use_icons: bool = False):
        super().__init__()
        self.use_icons = use_icons

    def format(self, record: logging.LogRecord) -> str:
        level_color = LEVEL_COLORS.get(record.levelname, WHITE)
        msg_color   = (
            BRIGHT_YELLOW if record.levelname == "WARNING"
            else BRIGHT_RED if record.levelname in ("ERROR", "CRITICAL")
            else WHITE
        )

        # Format timestamp
        asctime = datetime.fromtimestamp(record.created).strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        # Optional icon prefix
        icon = ""
        if self.use_icons:
            icon = LEVEL_ICONS.get(record.levelname, "  ") + "  "

        formatted = self.FMT_TEMPLATE.format(
            dim         = DIM,
            asctime     = asctime,
            reset       = RESET,
            cyan        = CYAN,
            name        = record.name,
            level_color = level_color,
            levelname   = record.levelname,
            msg_color   = msg_color,
            message     = icon + record.getMessage(),
        )

        # Append exception info if present
        if record.exc_info:
            formatted += "\n" + self.formatException(record.exc_info)

        return formatted


class PlainFormatter(logging.Formatter):
    """
    Plain text formatter for log files (no ANSI codes).

    Format:
        2024-01-15 14:23:01  [Trainer]  INFO  Training epoch 5/50
    """

    def __init__(self):
        super().__init__(
            fmt     = "%(asctime)s  [%(name)s]  %(levelname)-8s  %(message)s",
            datefmt = "%Y-%m-%d %H:%M:%S",
        )


class JSONFormatter(logging.Formatter):
    """
    JSON structured formatter for machine-readable log files.

    Each log line is a JSON object:
        {
            "timestamp": "2024-01-15T14:23:01",
            "logger":    "Trainer",
            "level":     "INFO",
            "message":   "Training epoch 5/50",
            "module":    "trainer",
            "line":      142
        }
    """

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": datetime.fromtimestamp(record.created).isoformat(),
            "logger":    record.name,
            "level":     record.levelname,
            "message":   record.getMessage(),
            "module":    record.module,
            "funcName":  record.funcName,
            "line":      record.lineno,
        }
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_entry)


# ═══════════════════════════════════════════════════════════════════════════
#  Logger registry — prevent duplicate handlers
# ═══════════════════════════════════════════════════════════════════════════

_logger_registry: dict = {}
_registry_lock = threading.Lock()


def get_logger(
    name:         str            = "BCD",
    log_dir:      str            = "./logs",
    level:        int            = logging.INFO,
    use_colors:   bool           = True,
    use_icons:    bool           = False,
    write_json:   bool           = False,
    max_bytes:    int            = 10 * 1024 * 1024,   # 10 MB per file
    backup_count: int            = 5,
) -> logging.Logger:
    """
    Get or create a named logger with console + file handlers.

    Loggers are cached in a module-level registry to prevent adding
    duplicate handlers when the same logger is requested multiple times.

    Args:
        name         : logger name (shown in log output, e.g. 'Trainer')
        log_dir      : directory for log files
        level        : minimum log level (logging.DEBUG/INFO/WARNING/ERROR)
        use_colors   : use ANSI colors in console output
        use_icons    : prefix log messages with emoji icons
        write_json   : also write a JSON-formatted log file
        max_bytes    : maximum size per log file before rotation
        backup_count : number of rotated log files to keep

    Returns:
        logging.Logger instance

    Usage:
        logger = get_logger("Trainer")
        logger.info("Starting epoch 1")
        logger.warning("Low GPU memory")
        logger.error("NaN loss detected!")
    """
    with _registry_lock:
        if name in _logger_registry:
            return _logger_registry[name]

        # Create logger
        logger = logging.getLogger(name)
        logger.setLevel(level)
        logger.propagate = False   # don't propagate to root logger

        # ── Console handler ───────────────────────────────────────────────
        console_handler = logging.StreamHandler(stream=sys.stdout)
        console_handler.setLevel(level)

        if use_colors and _terminal_supports_colors():
            console_handler.setFormatter(ColoredFormatter(use_icons=use_icons))
        else:
            console_handler.setFormatter(PlainFormatter())

        logger.addHandler(console_handler)

        # ── File handler (rotating) ───────────────────────────────────────
        os.makedirs(log_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file  = os.path.join(log_dir, f"{name}_{timestamp}.log")

        file_handler = RotatingFileHandler(
            filename     = log_file,
            maxBytes     = max_bytes,
            backupCount  = backup_count,
            encoding     = "utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(PlainFormatter())
        logger.addHandler(file_handler)

        # ── Optional JSON file handler ────────────────────────────────────
        if write_json:
            json_file    = os.path.join(log_dir, f"{name}_{timestamp}.jsonl")
            json_handler = RotatingFileHandler(
                filename     = json_file,
                maxBytes     = max_bytes,
                backupCount  = backup_count,
                encoding     = "utf-8",
            )
            json_handler.setLevel(level)
            json_handler.setFormatter(JSONFormatter())
            logger.addHandler(json_handler)

        _logger_registry[name] = logger
        logger.debug(
            f"Logger initialized | "
            f"level={logging.getLevelName(level)} | "
            f"log_dir={os.path.abspath(log_dir)}"
        )

        return logger


def _terminal_supports_colors() -> bool:
    """
    Detect if the terminal supports ANSI color codes.

    Returns False on Windows CMD, non-TTY streams, CI environments
    that don't set COLORTERM.
    """
    # Force color in known CI environments
    if os.environ.get("COLORTERM") in ("truecolor", "24bit"):
        return True
    # Windows CMD doesn't support ANSI by default
    if sys.platform == "win32":
        return os.environ.get("ANSICON") is not None
    # Check if stdout is a real terminal
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def set_global_log_level(level: int):
    """
    Set the log level for all registered loggers simultaneously.

    Args:
        level : logging.DEBUG, logging.INFO, logging.WARNING, etc.

    Usage:
        from src.utils.logger import set_global_log_level
        set_global_log_level(logging.DEBUG)  # verbose mode
    """
    with _registry_lock:
        for name, logger in _logger_registry.items():
            logger.setLevel(level)
            for handler in logger.handlers:
                handler.setLevel(level)


def get_all_loggers() -> dict:
    """Return the registry of all created loggers."""
    return dict(_logger_registry)