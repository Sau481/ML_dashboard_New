"""Centralized logging configuration for ML Dashboard."""

import logging
import sys

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure application logging cleanly without duplicating handlers."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    app_logger = logging.getLogger("ml_dashboard")
    app_logger.setLevel(numeric_level)
    app_logger.handlers.clear()
    app_logger.addHandler(stream_handler)
    app_logger.propagate = False

    return app_logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the ml_dashboard namespace."""
    return logging.getLogger(f"ml_dashboard.{name}")
