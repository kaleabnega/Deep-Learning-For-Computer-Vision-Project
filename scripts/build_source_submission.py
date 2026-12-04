"""Build the source-code submission archive and its integrity manifest."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "deliverables" / "2 - Source Code - Fire and Flame Detection.zip"
ARCHIVE_ROOT = "2 - Source Code - Fire and Flame Detection"
TOP_LEVEL_FILES = ("README.md", "requirements.txt")
SOURCE_DIRECTORIES = ("fire_project", "notebooks", "scripts", "demo", "results", "tests")
EXCLUDED_PARTS = {"__pycache__", "outputs"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo"}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def included_files() -> list[Path]:
    files = [ROOT / name for name in TOP_LEVEL_FILES]
    for directory in SOURCE_DIRECTORIES:
        for path in (ROOT / directory).rglob("*"):
            relative = path.relative_to(ROOT)
            if not path.is_file():
                continue
            if any(part in EXCLUDED_PARTS for part in relative.parts):
                continue
            if path.suffix in EXCLUDED_SUFFIXES:
                continue
            files.append(path)
    return sorted(set(files), key=lambda path: str(path.relative_to(ROOT)))


def main() -> None:
    files = included_files()
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing submission files: {missing}")

    checkpoints = sorted((ROOT / "demo" / "models").glob("*.pt"))
    if not checkpoints:
        raise RuntimeError("No trained checkpoints were found under demo/models")
    oversized = [path.name for path in checkpoints if path.stat().st_size >= 100_000_000]
    if oversized:
        raise RuntimeError(f"Checkpoints exceed the 100 MB direct-submission limit: {oversized}")

    manifest = {
        "project": "Fire and Flame Detection in Images",
        "group": 2,
        "contents": [],
    }
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        DESTINATION, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True
    ) as archive:
        for path in files:
            relative = path.relative_to(ROOT)
            archive.write(path, f"{ARCHIVE_ROOT}/{relative.as_posix()}")
            manifest["contents"].append(
                {
                    "path": relative.as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": digest(path),
                }
            )
        archive.writestr(
            f"{ARCHIVE_ROOT}/MANIFEST.json",
            json.dumps(manifest, indent=2) + "\n",
        )

    print(f"Created {DESTINATION}")
    print(f"Files: {len(files)}")
    print(f"Size: {DESTINATION.stat().st_size} bytes")


if __name__ == "__main__":
    main()
