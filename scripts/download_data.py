"""Download the real UCI Wall-Following Robot Navigation dataset.

Run from the project root:

    python scripts/download_data.py

Fetches the official archive from the UCI Machine Learning Repository,
extracts `sensor_readings_24.data`, and places it in `data/raw/`.

The dataset is distributed under Creative Commons Attribution 4.0 (CC BY 4.0)
— see the UCI page for full citation:
    Freire, A., Veloso, M., & Barreto, G. (2009).
    Wall-Following Robot Navigation Data. UCI Machine Learning Repository.
    https://doi.org/10.24432/C57C8W
"""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path
from urllib.request import urlopen, Request

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# Official UCI archive download
UCI_URL = (
    "https://archive.ics.uci.edu/static/public/194/"
    "wall+following+robot+navigation+data.zip"
)

TARGET_FILE = "sensor_readings_24.data"


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = RAW_DIR / TARGET_FILE

    if out.exists() and out.stat().st_size > 0:
        print(f"Already present: {out.relative_to(PROJECT_ROOT)} "
              f"({out.stat().st_size:,} bytes). Nothing to do.")
        return 0

    print(f"Downloading  {UCI_URL}")
    req = Request(UCI_URL, headers={"User-Agent": "python-urllib"})
    try:
        with urlopen(req, timeout=30) as resp:
            blob = resp.read()
    except Exception as exc:
        print(f"\nDownload failed: {exc}", file=sys.stderr)
        print(
            "\nIf the automatic download fails, download the dataset "
            "manually from:\n  "
            "https://archive.ics.uci.edu/dataset/194/wall+following+robot+navigation+data"
            f"\nand place `{TARGET_FILE}` in `{RAW_DIR}`.",
            file=sys.stderr,
        )
        return 1

    print(f"Downloaded   {len(blob):,} bytes — extracting archive...")

    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            candidates = [n for n in zf.namelist() if n.endswith(TARGET_FILE)]
            if not candidates:
                print(
                    f"ERROR: `{TARGET_FILE}` not found inside the archive.\n"
                    f"Archive contents: {zf.namelist()}",
                    file=sys.stderr,
                )
                return 2
            member = candidates[0]
            with zf.open(member) as src, open(out, "wb") as dst:
                dst.write(src.read())
    except zipfile.BadZipFile:
        # Some UCI pages serve the data file directly, not a zip
        out.write_bytes(blob)

    size = out.stat().st_size
    print(
        f"\nSaved to     {out.relative_to(PROJECT_ROOT)}  ({size:,} bytes)\n"
        f"Now run:     python -m src.train"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
