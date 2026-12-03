"""Fetch the pinned service tokenizer during the Vercel build."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

REVISION = "46105e245750aad3be7fd1d81c21cb03a0e438ed"
CHECKSUMS = {
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "5f95699c6cf42ee1e3ea6c468d6a1ad61fef4aadf5802b1b56fddbf68370a192",
}


def main():
    directory = Path("outputs/qwen-tokenizer")
    directory.mkdir(parents=True, exist_ok=True)
    for name, expected in CHECKSUMS.items():
        path = directory / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            continue
        url = f"https://huggingface.co/unsloth/Qwen3-14B-unsloth-bnb-4bit/resolve/{REVISION}/{name}"
        with urlopen(url, timeout=60) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Unexpected tokenizer asset: {name}")
        path.write_bytes(content)


if __name__ == "__main__":
    main()
