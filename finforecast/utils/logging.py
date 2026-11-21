"""Consistent logging setup."""

from __future__ import annotations

import logging
import sys

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATEFMT = "%H:%M:%S"
_CONFIGURED = False


def get_logger(name: str = "finforecast", level: int = logging.INFO) -> logging.Logger:
    """Return a logger with the shared format (configured once per process)."""
    global _CONFIGURED
    if not _CONFIGURED:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATEFMT))
        root = logging.getLogger("finforecast")
        root.setLevel(level)
        root.addHandler(handler)
        root.propagate = False
        _CONFIGURED = True
    # ``python -m package.module`` sets __name__ == "__main__"; make it a child
    # of the package logger so it inherits the configured handler.
    if name == "__main__":
        name = "finforecast.cli"
    logger = logging.getLogger(name)
    logger.setLevel(level)
    return logger
