"""``python -m scandy_online <video>``, same as the ``scandy-online`` command."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
