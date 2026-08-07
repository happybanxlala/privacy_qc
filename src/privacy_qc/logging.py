"""Minimal local application logging configuration."""

from __future__ import annotations

import logging
import sys
from typing import TextIO

LOGGER_NAME = "privacy_qc"
_HANDLER_MARKER = "_privacy_qc_console_handler"


def configure_logging(*, verbose: bool = False, stream: TextIO | None = None) -> logging.Logger:
    """Configure an idempotent console logger without remote handlers."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.propagate = False

    for handler in list(logger.handlers):
        if getattr(handler, _HANDLER_MARKER, False):
            logger.removeHandler(handler)

    handler = logging.StreamHandler(stream or sys.stderr)
    setattr(handler, _HANDLER_MARKER, True)
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    logger.addHandler(handler)
    return logger
