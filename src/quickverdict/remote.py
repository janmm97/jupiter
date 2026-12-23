"""Compatibility alias for jupiter.remote."""

import sys

from jupiter import remote

sys.modules[__name__] = remote
