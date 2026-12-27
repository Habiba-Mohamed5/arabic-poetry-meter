"""Download the poetry corpus and record what was fetched.

One public Hugging Face dataset, no account needed:
PoetryMTEB/ArabicPoetryMeterClassification (CC-BY-4.0), 47,124 train and 8,316
test verses, each labelled with its meter.

    python download_data.py
"""

import hashlib
import json
import urllib.request
from pathlib import Path

DATA = Path(__file__).parent / "data"
BASE = ("https://huggingface.co/datasets/PoetryMTEB/"
        "ArabicPoetryMeterClassification/resolve/main/data/")

SOURCES = {"train.parquet": BASE + "train-00000-of-00001.parquet",
           "test.parquet": BASE + "test-00000-of-00001.parquet"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    DATA.mkdir(exist_ok=True)
    manifest = {}
    for name, url in SOURCES.items():
        target = DATA / name
        if not target.exists():
            print(f"downloading {name} ...")
            urllib.request.urlretrieve(url, target)
        size = target.stat().st_size
        digest = sha256(target)
        print(f"{name:16s} {size/1e6:6.1f} MB  sha256 {digest[:16]}...")
        manifest[name] = {"url": url, "bytes": size, "sha256": digest}
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("wrote data/manifest.json")


if __name__ == "__main__":
    main()
