"""
Logging configuration for the ETL pipeline.

Sets up a logger named ``quant_risk`` with both file and console handlers.
Log files are written to the ``logs/`` directory with a timestamped filename.
"""

import logging
import os
from datetime import datetime

from config.settings import settings, PROJECT_ROOT


def setup_logging() -> logging.Logger:
    """
    Configure and return the root pipeline logger.

    * File handler  → ``logs/pipeline_YYYYMMDD_HHMMSS.log``
    * Console handler → stdout

    The log level is read from ``settings.LOG_LEVEL``.

    Returns:
        The configured ``quant_risk`` logger.
    """
    logs_dir = os.path.join(PROJECT_ROOT, "logs")
    os.makedirs(logs_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(logs_dir, f"pipeline_{timestamp}.log")

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # File handler
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    # Root logger for the project
    logger = logging.getLogger("quant_risk")
    logger.setLevel(getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO))

    # Prevent duplicate handlers if setup_logging is called more than once
    if not logger.handlers:
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    logger.info(f"Logging initialised — file: {log_file}")
    return logger
