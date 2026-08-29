"""Allow running as: python -m hebrewscribe

Delegates to the ``hebrewscribe`` command, so both invocations behave the
same: no arguments opens the application window, ``transcribe`` runs a
batch from the terminal.
"""

import sys

from hebrewscribe.cli import main

sys.exit(main())
