"""Compatibility alias for jupiter.hardware."""

import sys

from jupiter import hardware

sys.modules[__name__] = hardware
