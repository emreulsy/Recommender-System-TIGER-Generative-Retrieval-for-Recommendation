"""
download_data.py, Download the Amazon Toys & Games dataset 
from HuggingFace.

Downloads:
    Toys_and_Games.jsonl          (reviews / interactions)
    meta_Toys_and_Games.jsonl     (item metadata)
"""

import os
import sys
import urllib.request

# ── ensure siblings importable ────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

HF_BASE = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main"

FILES = {
    "Toys_and_Games.jsonl": (
        f"{HF_BASE}/raw/review_categories/Toys_and_Games.jsonl.gz",
        f"{HF_BASE}/raw/review_categories/Toys_and_Games.jsonl",
    ),
    "meta_Toys_and_Games.jsonl": (
        f"{HF_BASE}/raw/meta_categories/meta_Toys_and_Games.jsonl.gz",
        f"{HF_BASE}/raw/meta_categories/meta_Toys_and_Games.jsonl",
    ),
}


def _progress_bar(block_num, block_size, total_size):
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(downloaded / total_size * 100, 100)
        bar = int(pct // 2)
        sys.stdout.write(
            f"\r  [{'=' * bar}{' ' * (50 - bar)}] {pct:5.1f}%"
            f"  ({downloaded / 1e6:.1f} / {total_size / 1e6:.1f} MB)"
        )
    else:
        sys.stdout.write(f"\r  {downloaded / 1e6:.1f} MB downloaded ...")
    sys.stdout.flush()


def download_file(dest_name: str, urls: tuple, dest_dir: str) -> str:
    """
    download files and decompress if needed
    """
    import gzip, shutil

    os.makedirs(dest_dir, exist_ok=True)
    dest_path = os.path.join(dest_dir, dest_name)

    if os.path.exists(dest_path):
        size_mb = os.path.getsize(dest_path) / 1e6
        print(f"  ! {dest_name} already exists ({size_mb:.1f} MB) — skipping.")
        return dest_path

    last_error = None
    for url in urls:
        tmp_path = dest_path + ".tmp"
        print(f"  ↓ Trying: {url}")
        try:
            urllib.request.urlretrieve(url, tmp_path, reporthook=_progress_bar)
            print()  # newline after progress bar

            # Check if the download is gzip-compressed (even if URL says .jsonl)
            with open(tmp_path, "rb") as f:
                magic = f.read(2)

            if magic == b"\x1f\x8b":   # gzip magic bytes
                print(f"  Decompressing ...")
                with gzip.open(tmp_path, "rb") as f_in, \
                     open(dest_path, "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out)
                os.remove(tmp_path)
            else:
                os.rename(tmp_path, dest_path)

            size_mb = os.path.getsize(dest_path) / 1e6
            print(f"  ! Saved → {dest_path} ({size_mb:.1f} MB)")
            return dest_path

        except Exception as exc:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            print(f"\n  ✗ Failed: {exc}")
            last_error = exc
            continue

    raise RuntimeError(
        f"All download URLs failed for {dest_name}.\n"
        f"Last error: {last_error}\n\n"
        "Manual download it instead\n"
    )


def main():
    print("=" * 60)
    print("TIGER — Amazon Toys & Games Dataset Downloader")
    print("Source: HuggingFace McAuley-Lab/Amazon-Reviews-2023")
    print("=" * 60)

    # Also update config to use .jsonl paths (not .jsonl.gz)
    for dest_name, urls in FILES.items():
        download_file(dest_name, urls, config.DATA_DIR)

    print()
    print("All files ready. You can now run:")
    print("  python preprocess.py")


if __name__ == "__main__":
    main()
