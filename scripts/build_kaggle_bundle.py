"""Create the small source ZIP to upload as a Kaggle Dataset."""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "dist" / "fire_project_code.zip"
FILES = [ROOT / "requirements.txt", ROOT / "scripts" / "run_baseline_training.py",
         *sorted((ROOT / "fire_project").glob("*.py"))]


def main() -> None:
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(DESTINATION, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in FILES:
            archive.write(path, path.relative_to(ROOT))
    print(f"Created {DESTINATION} ({DESTINATION.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
