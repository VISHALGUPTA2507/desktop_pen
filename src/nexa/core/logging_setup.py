"""Structured rotating-file and console logging configuration for NEXA."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from nexa.core.config import LogConfig


def configure_logging(config: LogConfig) -> logging.Logger:
    """Configure root NEXA logging with bounded rotating file output.

    Args:
        config: Logging configuration specifying directory, level, and rotation limits.

    Returns:
        Configured package logger (`nexa`).
    """
    config.log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("nexa")
    logger.setLevel(getattr(logging, config.level, logging.INFO))
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = RotatingFileHandler(
        filename=config.log_dir / "nexa.log",
        maxBytes=config.max_bytes,
        backupCount=config.backup_count,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger
