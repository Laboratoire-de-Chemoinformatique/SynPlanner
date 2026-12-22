"""Atomic JSON publication and file contents shared by multiple pipelines."""

import hashlib

import pytest

from synplan.utils.io import (
    read_json,
    sha256_file,
    write_grouped_json_atomic,
    write_json_atomic,
)


@pytest.mark.parametrize("suffix", [".json", ".json.gz"])
def test_grouped_json_keeps_order_and_singletons(tmp_path, suffix):
    path = tmp_path / ("materials" + suffix)
    records = [("a", {"id": 2}), ("a", {"id": 1}), ("b", {"name": "é"})]
    write_grouped_json_atomic(path, iter(records))
    expected = {"a": [{"id": 2}, {"id": 1}], "b": {"name": "é"}}
    assert read_json(path) == expected
    original = path.read_bytes()
    write_grouped_json_atomic(path, iter(records))
    assert path.read_bytes() == original
    write_grouped_json_atomic(path, iter(()))
    assert read_json(path) == {}


def test_incomplete_stream_preserves_previous_document(tmp_path):
    path = tmp_path / "stock.json.gz"
    write_json_atomic(path, {"original": True})

    def incomplete():
        yield "a", 1
        yield "b", 2
        raise OSError("read failed")

    with pytest.raises(OSError, match="read failed"):
        write_grouped_json_atomic(path, incomplete())
    assert read_json(path) == {"original": True}
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("size", [0, 2**20 + 1])
def test_digest_handles_empty_and_multiblock_inputs(tmp_path, size):
    path = tmp_path / "asset"
    data = b"x" * size
    path.write_bytes(data)
    expected = hashlib.sha256(data).hexdigest()
    assert sha256_file(path) == sha256_file(str(path)) == expected
