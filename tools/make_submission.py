"""Zip the project for Moodle, including evidence but not private settings."""

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_FOLDERS = {".venv", ".git", "__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".aws"}
SKIP_FILES = {"config.json", ".env", "RUN_ME_FIRST.md"}


def included(path):
    parts = path.relative_to(ROOT).parts
    return (
        path.is_file()
        and not SKIP_FOLDERS.intersection(parts)
        and path.name not in SKIP_FILES
        and path.suffix not in {".zip", ".pem"}
    )


def build(target=ROOT / "IT7207_submission.zip"):
    files = sorted(p for p in ROOT.rglob("*") if included(p))
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, Path("IT7207-Capstone") / path.relative_to(ROOT))
    return target, len(files)


if __name__ == "__main__":
    target, count = build(*(Path(a) for a in sys.argv[1:2]))
    print(f"Wrote {target.name}: {count} files, {target.stat().st_size / 1e6:.1f} MB")
