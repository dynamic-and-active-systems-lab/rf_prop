import sys
from pathlib import Path

# Lets the tests run from a fresh checkout without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
