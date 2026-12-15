"""Download the original household power-consumption file from the UCI repository."""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data" / "raw"
ZIP_PATH = DATA_DIR / "household_power_consumption.zip"
DATA_PATH = DATA_DIR / "household_power_consumption.txt"


def download() -> Path:
    """Fetch and safely extract the UCI archive. Raw files stay out of Git."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if DATA_PATH.exists() and DATA_PATH.stat().st_size > 100_000_000:
        print(f"Using existing source data: {DATA_PATH}")
        return DATA_PATH

    partial = ZIP_PATH.with_suffix(".download")
    print(f"Downloading UCI archive from {URL}")
    try:
        with urllib.request.urlopen(URL, timeout=60) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
        if not zipfile.is_zipfile(partial):
            raise ValueError("The response is not a ZIP archive; check the UCI URL and network connection.")
        with zipfile.ZipFile(partial) as archive:
            member = next((name for name in archive.namelist()
                           if Path(name).name == "household_power_consumption.txt"), None)
            if member is None:
                raise FileNotFoundError("The expected household_power_consumption.txt was not in the UCI archive.")
            with archive.open(member) as source, DATA_PATH.open("wb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
    finally:
        partial.unlink(missing_ok=True)
        ZIP_PATH.unlink(missing_ok=True)
    print(f"Extracted source data: {DATA_PATH} ({DATA_PATH.stat().st_size / 1e6:.1f} MB)")
    return DATA_PATH


if __name__ == "__main__":
    download()
