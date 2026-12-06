import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

REVISION = "f2970eb3a55777454c94069077cc8d9b5866312d"
URL = "https://huggingface.co/datasets/google/civil_comments/resolve/{revision}/data/{name}"
# sha256 of each file at that revision, the same bytes that data/raw.dvc points to
FILES = {
    "train-00000-of-00002.parquet": "c20f01c3aecbdd942886cacb0ee67e995df33bc712a622fde75927ed3d6ccefe",
    "train-00001-of-00002.parquet": "a76af69d7b24758bc38b196bc422d4767935c1dd7d3c1465554649c546d99ccb",
    "validation-00000-of-00001.parquet": "2e0eb65474e7e1290df8689fc93eea783160c898c09ae15382c0a9662367bd03",
    "test-00000-of-00001.parquet": "410f803ff161e7c4ba005db7de5b444cac413f4861bf056b0fd69d670d75aa08",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(name: str, target: Path) -> None:
    partial = target.with_name(target.name + ".part")
    with (
        urllib.request.urlopen(URL.format(revision=REVISION, name=name), timeout=60) as response,
        partial.open("wb") as f,
    ):
        shutil.copyfileobj(response, f, 1 << 20)
    if sha256(partial) != FILES[name]:
        partial.unlink()
        sys.exit(f"{name}: checksum mismatch, this is not the pinned file")
    partial.replace(target)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the raw civil_comments files at the pinned revision.")
    parser.add_argument("--out", default="data/raw")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        target = out / name
        if target.exists() and sha256(target) == expected:
            print(f"{target}: already there")
            continue
        download(name, target)
        print(f"{target}: downloaded, checksum ok")


if __name__ == "__main__":
    main()
