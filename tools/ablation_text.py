"""E3 post-hoc study. Dry-run by default."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tapp.ablation_text.runner import main  # noqa: E402

if __name__ == '__main__':
    sys.exit(main())
