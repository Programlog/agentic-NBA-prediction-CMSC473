"""NBA shot-make probability experiments (CMSC473).

The package is a pipeline of independent stages behind one CLI (``nba-shots``, see ``cli``).
Stages talk only through files on disk. Importing the package does no network access and loads
no model; optional dependencies are imported inside the stages that need them.
"""

__version__ = "0.1.0"
