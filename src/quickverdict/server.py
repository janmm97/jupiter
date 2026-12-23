"""Compatibility alias for jupiter.server."""

import sys

from jupiter import server

sys.modules[__name__] = server
