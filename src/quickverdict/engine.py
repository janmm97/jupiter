"""Compatibility alias for jupiter.engine."""

import sys

from jupiter import engine

sys.modules[__name__] = engine
