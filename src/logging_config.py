import logging
import logging.handlers
import sys

from src.constants import LOG_LEVEL, LOG_FORMAT, LOG_FILE, LOGS_DIR
def setup_logging(level: str = LOG_LEVEL):
    log_level = getattr(logging, level.upper(), logging.INFO)

    LOGS_DIR.mkdir(exist_ok=True)

    formatter = logging.Formatter(LOG_FORMAT)

    file_handler = logging.handlers.RotatingFileHandler(
        LOG_FILE, maxBytes=10 * 1024 * 1024, backupCount=5
    )
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)

    logging.basicConfig(
        level=log_level, handlers=[file_handler, console_handler], format=LOG_FORMAT
    )
