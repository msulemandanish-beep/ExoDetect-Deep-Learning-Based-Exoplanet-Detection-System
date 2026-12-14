"""Structured application logging utilities for ExoDetect."""

from __future__ import annotations

import logging


def get_logger(name: str = "exodetect") -> logging.Logger:
    """Return a clean logger configured once for application diagnostics."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
