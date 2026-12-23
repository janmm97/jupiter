"""Compatibility alias for jupiter.confidence."""

import sys

from jupiter import confidence

sys.modules[__name__] = confidence
