"""Download the administrative KoRAG shards and the tokenizer for context lengths."""

import argparse
import hashlib
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

REVISION = "f69d65face57630d3f784f35d37e8174bcd8fc97"
BASE_URL = f"https://huggingface.co/datasets/LDCC/korag/resolve/{REVISION}"
TOKENIZER_REVISION = "46105e245750aad3be7fd1d81c21cb03a0e438ed"
TOKENIZER_URL = (
    "https://huggingface.co/unsloth/Qwen3-14B-unsloth-bnb-4bit/resolve/"
    f"{TOKENIZER_REVISION}/tokenizer.json"
)
DEFAULT_RAW = Path(__file__).resolve().parents[1] / "data/raw/korag"

# Only the first sources shard of each split contains the administration category.
# Parquet and tokenizer hashes are upstream LFS object IDs at the pinned revisions.
FILES = {
    "README.md":
        "103361e72683561027ba9861dffdce39360c4a494fbf0981da5229034dfe59cd",
    "tokenizer.json":
        "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "qa/train-00000-of-00001-ff527d7302819553.parquet":
        "f78e14278743d191a8688e8ef2b74a5b13c89b0f4ac7dafb9a1aa3f38315854a",
    "qa/validation-00000-of-00001-9ae4c13eb9fc68ad.parquet":
        "c47b92b4bdd10b1f7aded84b6a6217ae4642495700712323e46e0651df45c426",
    "sources/validation-00000-of-00002.parquet":
        "f3920d4793254c99032237e9603bc719ee5c10266e3b638ab6094940ae0d42aa",
    "sources/train-00000-of-00009.parquet":
        "50a28d5c4417590c0130a65bf524ece6c91a027b5ee90a6eb57a25f56a3902fd",
}


def checksum(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(raw_dir: Path) -> None:
    for name, expected_hash in FILES.items():
        destination = raw_dir / name
        if destination.is_file() and checksum(destination) == expected_hash:
            print(f"Verified {name}", flush=True)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {name}", flush=True)
        with TemporaryDirectory(dir=destination.parent) as temporary:
            partial = Path(temporary) / "download"
            url = TOKENIZER_URL if name == "tokenizer.json" else f"{BASE_URL}/{name}"
            subprocess.run(
                [
                    "curl", "--fail", "--location", "--silent", "--show-error",
                    "--retry", "3", "--connect-timeout", "30", "--speed-limit", "1024",
                    "--speed-time", "120", "--output", str(partial), url,
                ],
                check=True,
            )
            if checksum(partial) != expected_hash:
                raise ValueError(f"SHA-256 mismatch for {name}")
            partial.replace(destination)
        print(f"Verified {name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    download(parser.parse_args().raw_dir)
