from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path


COMPETITION = "h-and-m-personalized-fashion-recommendations"
FILES = ["transactions_train.csv", "articles.csv", "customers.csv"]
OPTIONAL_FILES = ["images.zip"]


def download_file(filename: str, raw_dir: Path) -> None:
    command = [
        sys.executable,
        "-m",
        "kaggle",
        "competitions",
        "download",
        "-c",
        COMPETITION,
        "-f",
        filename,
        "-p",
        str(raw_dir),
    ]
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            "Kaggle authentication failed or the competition terms were not accepted. "
            "Run `kaggle auth login` or set KAGGLE_API_TOKEN locally, then accept the "
            "competition rules on Kaggle and retry."
        ) from exc

    zip_path = raw_dir / (filename if filename.endswith(".zip") else f"{filename}.zip")
    if zip_path.exists():
        if filename.endswith(".zip"):
            return
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(raw_dir)
        zip_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download H&M Kaggle CSV data.")
    parser.add_argument("--include-images", action="store_true", help="Also download the large image archive.")
    args = parser.parse_args()

    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)

    for filename in FILES:
        download_file(filename, raw_dir)

    if args.include_images:
        for filename in OPTIONAL_FILES:
            download_file(filename, raw_dir)

    print(f"Downloaded files to {raw_dir}")


if __name__ == "__main__":
    main()
