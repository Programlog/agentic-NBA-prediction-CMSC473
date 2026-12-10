"""Allow ``python -m nba_shots`` as an alias for the ``nba-shots`` command.

Usage::

    uv run python -m nba_shots --help
"""

from .cli import main

main()
