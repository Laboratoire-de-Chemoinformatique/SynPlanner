"""Atomic file publication, streaming JSON and content digests."""

import contextlib
import gzip
import hashlib
import json
import os
import tempfile
from collections.abc import Generator
from io import TextIOWrapper
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import TextIO


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def open_binary(path: str | Path):
    """Read plain or gzip-compressed bytes without changing line endings."""
    path = Path(path)
    return gzip.open(path, "rb") if path.suffix.lower() == ".gz" else path.open("rb")


def open_text(path: str | Path) -> TextIO:
    """Open UTF-8 input while preserving CSV line endings."""
    return TextIOWrapper(open_binary(path), encoding="utf-8", newline="")


def read_json(path):
    """Read JSON from a plain or gzip-compressed UTF-8 file."""
    with open_text(path) as stream:
        return json.load(stream)


@contextlib.contextmanager
def atomic_output(path: str | Path) -> Generator[Path, None, None]:
    """Publish a closed file on success, discarding the staging area on exit.

    A private directory on the destination filesystem also isolates SQLite
    journals and error reports. Callers own streaming, flushing and closing.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=path.parent, prefix=f".{path.name}."
    ) as folder:
        temporary = Path(folder) / path.name
        temporary.touch(mode=0o600)
        yield temporary
        os.replace(temporary, path)


@contextlib.contextmanager
def atomic_text_output(path: str | Path) -> Generator[TextIO, None, None]:
    """Close the text and optional reproducible gzip streams before replacement."""
    with atomic_output(path) as temporary, temporary.open("wb") as handle:
        stream = (
            gzip.GzipFile(
                fileobj=handle, mode="wb", filename="", mtime=0, compresslevel=6
            )
            if temporary.suffix.lower() == ".gz"
            else handle
        )
        with TextIOWrapper(stream, encoding="utf-8", newline="\n") as text:
            yield text


def write_json_atomic(path, data):
    """Write a JSON document and reject non-finite numbers."""
    with atomic_text_output(path) as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def write_grouped_json_atomic(path, records):
    """Stream key-sorted pairs as a JSON object, grouping repeated keys into lists."""
    with atomic_text_output(path) as text:
        text.write("{")
        for index, (key, group) in enumerate(groupby(records, key=itemgetter(0))):
            values = [value for _, value in group]
            if index:
                text.write(",")
            text.write(json.dumps(key) + ":")
            json.dump(
                values[0] if len(values) == 1 else values,
                text,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        text.write("}\n")
