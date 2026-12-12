"""Metadata helpers shared by route JSON and CSV codecs."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from synplan.chem.reaction.site_history import remap_rma


def restore_reaction_metadata(reaction, metadata: Any, *, mapping=None) -> None:
    """Put a file's metadata back on a reaction.

    ``chython`` exposes ``meta`` as a lazily built dict with no setter, so this
    updates rather than assigns. Anything the file wrote that is not a mapping is
    ignored -- the metadata block is the one part of a route node with no shape.
    """

    if isinstance(metadata, Mapping):
        if mapping is not None:
            metadata = deepcopy(metadata)
            if "rma" in metadata:
                metadata["rma"] = remap_rma(metadata["rma"], mapping)
        elif "rma" in metadata:
            metadata = {**metadata, "rma": deepcopy(metadata["rma"])}
        reaction.meta.update(metadata)
