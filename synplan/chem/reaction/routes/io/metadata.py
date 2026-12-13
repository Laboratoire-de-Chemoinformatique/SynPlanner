"""Metadata helpers shared by route JSON and CSV codecs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def restore_reaction_metadata(reaction, metadata: Any) -> None:
    """Put a file's metadata back on a reaction.

    ``chython`` exposes ``meta`` as a lazily built dict with no setter, so this
    updates rather than assigns. Anything the file wrote that is not a mapping is
    ignored -- the metadata block is the one part of a route node with no shape.
    """

    if isinstance(metadata, Mapping):
        reaction.meta.update(metadata)
        restore_rma_count(reaction.meta)


def restore_rma_count(metadata: dict) -> None:
    """Upgrade grouped steps from early 1.8.2 files and pickles in place."""
    legacy = metadata.get("rma")
    if isinstance(legacy, Mapping) and "applications" in legacy:
        metadata.setdefault("rma_applications", legacy["applications"])
        del metadata["rma"]
