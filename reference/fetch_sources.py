"""Download the original Python code that everything here is compared with, at two fixed commits from GitHub.

    python fetch_sources.py     # writes sources/KittenTTS and sources/kokoro

Only the packages themselves and their licences are taken, both Apache-2.0.
"""
from __future__ import annotations

import io
import shutil
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath

SOURCES = Path(__file__).resolve().parent / "sources"

# kokoro/__init__.py is left out: it sets up logging and imports espeak, which nothing here needs.
ORIGINALS = {
    "KittenTTS": ("KittenML/KittenTTS", "7dbd28f8d5183a2c1657675977813c91fb6d2c0c", ("LICENSE", "kittenml/"), ()),
    "kokoro": ("hexgrad/kokoro", "dfb907a02bba8152ca444717ca5d78747ccb4bec", ("LICENSE", "kokoro/"), ("kokoro/__init__.py",)),
}


def fetch(name: str) -> None:
    repo, commit, wanted, unwanted = ORIGINALS[name]
    with urllib.request.urlopen(f"https://github.com/{repo}/archive/{commit}.tar.gz") as response:
        data = response.read()
    target = SOURCES / name
    shutil.rmtree(target, ignore_errors=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        members = archive.getmembers()
        found = archive.pax_headers.get("comment")      # where Git writes the commit of an archive
        if found != commit:
            raise SystemExit(f"{repo}: got commit {found} instead of {commit}")
        count = 0
        for member in members:
            path = PurePosixPath(*PurePosixPath(member.name).parts[1:])
            if not member.isfile() or ".." in path.parts or not str(path).startswith(wanted) or str(path) in unwanted:
                continue
            (target / path).parent.mkdir(parents=True, exist_ok=True)
            (target / path).write_bytes(archive.extractfile(member).read())
            count += 1
    print(f"{name}: {count} files of {repo} at {commit[:7]}")


if __name__ == "__main__":
    for name in ORIGINALS:
        fetch(name)
