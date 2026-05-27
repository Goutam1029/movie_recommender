"""
Movie Recommendation System - Dataset Downloader
Downloads MovieLens 100K dataset from GroupLens (public, free dataset)
URL: https://grouplens.org/datasets/movielens/
"""

import urllib.request
import zipfile
import os
import shutil

def download_movielens():
    url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
    zip_path = "data/ml-latest-small.zip"
    extract_path = "data/"

    print("📥 Downloading MovieLens Latest Small dataset...")
    print(f"   Source: {url}")

    os.makedirs("data", exist_ok=True)

    urllib.request.urlretrieve(url, zip_path)
    print("✅ Download complete!")

    print("📦 Extracting files...")
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(extract_path)

    # Move files to data/ root for easier access
    extracted_folder = "data/ml-latest-small/"
    for fname in os.listdir(extracted_folder):
        shutil.copy(os.path.join(extracted_folder, fname), extract_path)

    os.remove(zip_path)
    print("✅ Dataset ready in data/")
    print("\n📂 Files available:")
    for f in sorted(os.listdir("data/")):
        if f.endswith(".csv"):
            size = os.path.getsize(f"data/{f}") // 1024
            print(f"   • {f} ({size} KB)")

if __name__ == "__main__":
    download_movielens()