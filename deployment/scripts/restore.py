"""Safe restore script with Zip-Slip path traversal protection."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path


def restore_archive(archive_path: Path, target_dir: Path) -> int:
    target_resolved = target_dir.resolve()
    target_resolved.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(archive_path, "r") as zf:
        for member in zf.infolist():
            dest = (target_resolved / member.filename).resolve()
            dest.relative_to(target_resolved)  # Block Zip-Slip traversal
            zf.extract(member, target_resolved)
            count += 1
    return count


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python -m deployment.scripts.restore <backup.zip> <target_dir>")
        sys.exit(2)
    restored = restore_archive(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"Restored {restored} item(s) safely.")
