r"""Extract the supplied PhysioNet archive into a flat WFDB directory.

Usage from kicks: .venv\Scripts\python.exe extract_ltafdb.py
Every member is checked against the SHA256SUMS.txt packaged in the archive.
Existing files are verified in place and mismatches stop extraction.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import shutil
import zipfile


def main():
    data = Path(__file__).resolve().parent / "datasets"
    source = data / "ltafdb-1.0.0.zip"
    folder = data / "ltafdb"
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(source) as archive:
        manifest = archive.read("files/SHA256SUMS.txt")
        entries = [line.split(maxsplit=1) for line in manifest.decode().splitlines() if line.strip()]
        records = archive.read("files/RECORDS").decode().splitlines()
        if len(set(records)) != 84 or not all(
            any(name == rec + suffix for _, name in entries)
            for rec in records for suffix in (".dat", ".hea", ".atr")
        ):
            raise ValueError("Unexpected LTAFDB membership")
        for number, (expected, name) in enumerate(entries, 1):
            if not re.fullmatch(r"[A-Za-z0-9_-]+(?:\.[A-Za-z]+)?", name):
                raise ValueError(f"Unsafe member {name!r}")
            dest = folder / name
            temp = dest.with_suffix(dest.suffix + ".partial")
            if not dest.exists():
                with archive.open(f"files/{name}") as src, temp.open("wb") as out:
                    shutil.copyfileobj(src, out, length=1 << 20)
            candidate = dest if dest.exists() else temp
            with candidate.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                    raise ValueError(f"Checksum mismatch in {name}")
            if candidate == temp:
                temp.rename(dest)
            if number % 50 == 0:
                print(number, "verified", flush=True)
        saved = folder / "SHA256SUMS.txt"
        if saved.exists() and saved.read_bytes() != manifest:
            raise ValueError("Existing manifest differs")
        if not saved.exists():
            saved.write_bytes(manifest)
        print(f"Verified {len(entries)} files for {len(records)} LTAFDB records")


if __name__ == "__main__":
    main()
