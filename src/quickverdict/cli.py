"""Compatibility alias for jupiter.cli."""

import sys

from jupiter import cli

if __name__ == "__main__":
    cli.main()
else:
    sys.modules[__name__] = cli
