"""Mapped bond edits for grouped applications, in retrosynthetic order."""

from collections.abc import Mapping
from typing import TypedDict


class SiteEdits(TypedDict):
    broken: list[list[int]]
    formed: list[list[int]]
    modified: list[list[int]]


class RMAHistory(TypedDict):
    applications: int
    sites: list[SiteEdits]


def remap_rma(history: RMAHistory, mapping: Mapping[int, int]) -> RMAHistory:
    """Return a new history in the same atom numbering as the reaction."""

    def translate(bonds):
        return [
            [*sorted((mapping.get(a, a), mapping.get(b, b))), *orders]
            for a, b, *orders in bonds
        ]

    return {
        "applications": history["applications"],
        "sites": [
            {
                "broken": translate(site["broken"]),
                "formed": translate(site["formed"]),
                "modified": translate(site["modified"]),
            }
            for site in history["sites"]
        ],
    }
