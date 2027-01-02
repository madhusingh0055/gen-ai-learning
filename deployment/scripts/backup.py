"""Local backup script creating a timestamped archive of backend JSON data."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def backup_directory(source_dir: Path, backup_root: Path) -> Path:
    backup_root.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    archive_base = backup_root / f"clouddesk_backup_{stamp}"
    archive_path = shutil.make_archive(str(archive_base), "zip", root_dir=str(source_dir))
    return Path(archive_path)


if __name__ == "__main__":
    out = backup_directory(REPO_ROOT / "backend" / "data", REPO_ROOT / "deployment" / "backups")
    print(f"Backup created: {out}")
