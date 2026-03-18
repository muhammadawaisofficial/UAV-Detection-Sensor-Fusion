"""
download_zip.py  — standalone helper to download the Roboflow dataset zip
Run this directly: python download_zip.py
"""
import requests
import zipfile
import io
import os
import sys
import pathlib

DOWNLOAD_URL = "https://app.roboflow.com/ds/3LK7TRMItC?key=3DQ3EE3N6r"
DEST_DIR = pathlib.Path(__file__).parent / "dataset"


def download():
    DEST_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading dataset zip from Roboflow...")
    print(f"  URL: {DOWNLOAD_URL[:60]}...")

    with requests.get(DOWNLOAD_URL, stream=True, timeout=600) as r:
        r.raise_for_status()

        total_size = int(r.headers.get('content-length', 0))
        chunk_size = 1024 * 512  # 512 KB
        downloaded = 0
        zip_path = pathlib.Path(__file__).parent / "dataset.zip"

        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size:
                        pct = downloaded / total_size * 100
                        mb = downloaded / (1024 * 1024)
                        print(f"  {mb:.1f} MB  ({pct:.0f}%)", end="\r")

    print(f"\nDownloaded {downloaded / (1024*1024):.1f} MB to {zip_path}")

    print("Extracting...")
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(DEST_DIR)

    os.remove(zip_path)

    files = list(DEST_DIR.rglob("*.*"))
    print(f"Done! {len(files)} files extracted to {DEST_DIR}")
    for f in files[:15]:
        print(f"  {f.relative_to(DEST_DIR)}")


if __name__ == "__main__":
    download()
