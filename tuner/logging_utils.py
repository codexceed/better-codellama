#!/usr/bin/env python3
"""Logging utilities for the tuner package."""

import logging
import logging.config
import pathlib
import sys

import yaml


def setup_logging() -> None:
    """Setup logging configuration for the tuner package."""
    project_root = pathlib.Path(__file__).parent.parent
    log_config_path = project_root / "logging.yaml"
    logs_dir = project_root / "logs"

    # Create logs directory if it doesn't exist
    logs_dir.mkdir(exist_ok=True)

    if log_config_path.exists():
        with open(log_config_path, encoding="utf-8") as f:
            config = yaml.safe_load(f)
        logging.config.dictConfig(config)
    else:
        # Fallback to basic config if yaml file doesn't exist
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(name)-40s | %(levelname)-8s | %(message)s",
            handlers=[
                logging.StreamHandler(sys.stdout),
                logging.FileHandler(logs_dir / "training.log"),
            ],
        )


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance for the tuner package.

    Args:
        name: Name for the logger, typically __name__

    Returns:
        logging.Logger: Configured logger instance
    """
    # Ensure the name starts with 'tuner' for proper configuration
    if not name.startswith("tuner"):
        name = f"tuner.{name}"
    return logging.getLogger(name)
