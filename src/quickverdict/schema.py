"""Compatibility alias for jupiter.schema."""

import sys

from jupiter import schema

sys.modules[__name__] = schema
