#!/usr/bin/env python3
"""Make tuner package executable with python -m tuner."""

import logging
import sys

from tuner.main import main

LOGGER = logging.getLogger(__name__)

if __name__ == "__main__":
    sys.exit(main())
