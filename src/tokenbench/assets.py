import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

LOCK = json.loads(Path(__file__).with_name("model-lock.json").read_text())
MODEL = LOCK["model"]
REVISION = LOCK["revision"]


def verify(folder):
    for name, expected in LOCK["files"].items():
        with (folder / name).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError(f"weight or tokenizer checksum mismatch: {name}")


def fetch(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in LOCK["files"].items():
        dest = folder / name
        if dest.exists():
            with dest.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() == expected:
                    continue
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            with urlopen(
                f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}", timeout=120
            ) as response:
                with temp.open("wb") as output:
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
            with temp.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                    raise ValueError(f"download checksum mismatch: {name}")
            os.replace(temp, dest)
        finally:
            temp.unlink(missing_ok=True)
    verify(folder)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    fetch(parser.parse_args().folder)


if __name__ == "__main__":
    main()
