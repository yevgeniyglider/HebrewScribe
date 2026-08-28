"""Allow running as: python -m hebrewscribe"""

from hebrewscribe.core.utils import setup_logging

setup_logging()

from hebrewscribe.ui.app import main

main()
