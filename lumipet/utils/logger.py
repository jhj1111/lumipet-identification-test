import logging
import sys
from pathlib import Path
from typing import Union, Optional

class ColoredFormatter(logging.Formatter):
    """Custom formatter providing ANSI color codes for terminal output."""
    COLORS = {
        logging.DEBUG: "\033[36m",      # Cyan
        logging.INFO: "\033[0m",        # Reset / White
        logging.WARNING: "\033[33m",   # Yellow
        logging.ERROR: "\033[31m",     # Red
        logging.CRITICAL: "\033[1;31m" # Bold Red
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelno, self.RESET)
        prefix = "[ReID] "
        if record.levelno == logging.WARNING:
            prefix += "WARNING ⚠️ "
        elif record.levelno == logging.ERROR:
            prefix += "ERROR ❌ "
        elif record.levelno == logging.CRITICAL:
            prefix += "CRITICAL 💥 "
        elif record.levelno == logging.DEBUG:
            prefix += "DEBUG "

        msg = super().format(record)
        return f"{color}{prefix}{msg}{self.RESET}"


LOGGER = logging.getLogger("lumipet-reid")
LOGGER.propagate = False

_console_handler: Optional[logging.Handler] = None
_file_handler: Optional[logging.Handler] = None


def set_logging(
    name: str = "lumipet-reid",
    verbose: Union[bool, str] = "INFO",
    log_file: Optional[Union[str, Path]] = None
) -> None:
    global _console_handler, _file_handler

    # 1. Parse level
    if isinstance(verbose, bool):
        level = logging.INFO if verbose else logging.WARNING
    elif isinstance(verbose, str):
        v_upper = verbose.upper()
        if v_upper == "TRUE":
            level = logging.INFO
        elif v_upper == "FALSE":
            level = logging.WARNING
        else:
            level = getattr(logging, v_upper, logging.INFO)
    else:
        level = logging.INFO

    LOGGER.setLevel(level)

    # 2. Console Handler
    if _console_handler is None:
        _console_handler = logging.StreamHandler(sys.stdout)
        _console_handler.setFormatter(ColoredFormatter("%(message)s"))
        LOGGER.addHandler(_console_handler)
    _console_handler.setLevel(level)

    # 3. File Handler
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if _file_handler is not None:
            LOGGER.removeHandler(_file_handler)
        _file_handler = logging.FileHandler(str(log_path), encoding="utf-8")
        file_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        _file_handler.setFormatter(file_formatter)
        _file_handler.setLevel(level)
        LOGGER.addHandler(_file_handler)
