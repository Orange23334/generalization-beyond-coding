"""`python -m compare <command> [arguments]`: see compare/cli.py."""
import os
import sys

if __package__ in (None, ""):          # started as `python compare` or by path: make the repository importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from compare.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
