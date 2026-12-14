"""Exploratory SSv2 E1, E2 and E4. Dry-run unless explicitly executed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tapp.ablations.runner import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
