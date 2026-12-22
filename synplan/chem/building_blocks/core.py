"""The public building-block record and immutable runtime catalogue."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import TypeAlias

from frozendict import frozendict

STEREO_TYPES = ("", "absolute", "relative", "racemic", "unknown", "unspecified")
_REQUIRED = {"smiles", "has_stereo"}
_OFFERS = {"vendors", "sources"}
_FIELDS = _REQUIRED | _OFFERS | {"stereo_type"}


def parse_price(raw: str, label: str) -> float:
    """Source and TSV prices may be zero, meaning no quoted price."""
    try:
        price = float(raw)
    except ValueError as error:
        raise ValueError(f"{label} is not numeric") from error
    if not 0 <= price < math.inf:
        raise ValueError(f"{label} must be finite and non-negative")
    return price


def add_vendor_price(offers: list[dict], vendor: str, price: float) -> None:
    """Keep the original supplier ID and price spelling on an exact match."""
    prices = (
        float(offer.get("ppg") or 0)
        for offer in offers
        if offer.get("vendor") == vendor
    )
    if price in prices:
        return
    offers.append({"vendor": vendor, "ppg": str(price)})


def nonempty_text(value) -> bool:
    return isinstance(value, str) and bool(value)


def validate_vendor_source(source, location):
    error = f"{location}: each source needs vendor and id strings or a price"
    if not isinstance(source, dict) or not source.get("vendor"):
        raise ValueError(error)
    if not all(isinstance(item, str) for item in (*source, *source.values())):
        raise ValueError(error)
    if not (source.get("id") or source.get("ppg")):
        raise ValueError(error)


def source_offer(source, location):
    validate_vendor_source(source, location)
    offer = {
        k: v
        for k, v in source.items()
        if k not in {"smiles", "url", "lead_time", "availability"}
    }
    if offer.get("ppg") and not parse_price(offer["ppg"], f"{location}: source price"):
        del offer["ppg"]
        if not offer.get("id"):
            return None
    return offer


def legacy_price(vendor, raw, location):
    if not nonempty_text(vendor):
        raise ValueError(f"{location}: vendor names must be non-empty strings")
    if isinstance(raw, bool) or not isinstance(raw, (int, float, Decimal)):
        raise ValueError(f"{location}: {vendor} price must be numeric")
    price = float(raw)
    if not 0 < price < math.inf:
        raise ValueError(f"{location}: {vendor} price must be finite and positive")
    return price


def record_offers(record, location):
    sources = record.get("sources", [])
    if not isinstance(sources, list):
        raise ValueError(f"{location}: sources must be a list")
    offers = [offer for source in sources if (offer := source_offer(source, location))]
    vendors = record.get("vendors", {})
    if not isinstance(vendors, dict):
        raise ValueError(f"{location}: vendors must be a JSON object")
    for vendor, raw in vendors.items():
        add_vendor_price(offers, vendor, legacy_price(vendor, raw, location))
    return tuple(map(frozendict, offers))


def validate_stock_record(record, location):
    if not isinstance(record, dict):
        raise ValueError(f"{location}: record must be a JSON object")
    fields = record.keys()
    if not _REQUIRED <= fields <= _FIELDS or not _OFFERS & fields:
        raise ValueError(
            f"{location}: expected smiles, has_stereo, and vendors or sources fields"
        )
    if not nonempty_text(record["smiles"]):
        raise ValueError(f"{location}: smiles must be a non-empty string")
    if not isinstance(record["has_stereo"], bool):
        raise ValueError(f"{location}: has_stereo must be boolean")
    if record.get("stereo_type", "") not in STEREO_TYPES:
        raise ValueError(f"{location}: invalid stereo_type")


@dataclass(frozen=True, slots=True)
class BuildingBlock:
    """One material, optional prices, and immutable supplier provenance."""

    smiles: str
    inchikey: str
    has_stereo: bool
    sources: tuple[frozendict[str, str], ...] = ()
    stereo_type: str = ""

    @classmethod
    def from_record(cls, key: str, record: dict, *, context: str) -> BuildingBlock:
        """Decode current or legacy stock fields without redoing chemistry."""
        if not isinstance(key, str) or not re.fullmatch(
            r"[A-Z]{14}-[A-Z]{8}SA-[A-Z]", key
        ):
            raise ValueError(f"{context}: invalid Standard InChIKey {key!r}")
        location = f"{context}:{key}"
        validate_stock_record(record, location)
        return cls(
            smiles=record["smiles"],
            inchikey=key,
            has_stereo=record["has_stereo"],
            sources=record_offers(record, location),
            stereo_type=record.get("stereo_type", ""),
        )

    @property
    def material_variant(self) -> tuple[str, str]:
        """Distinguish supplier declarations and CX groups within a full key."""
        return self.stereo_type, self.smiles if "|" in self.smiles else ""

    @property
    def price(self) -> float | None:
        return min(
            (float(source["ppg"]) for source in self.sources if source.get("ppg")),
            default=None,
        )

    def to_record(self) -> dict:
        record = {
            "smiles": self.smiles,
            "has_stereo": self.has_stereo,
            "sources": [dict(source) for source in self.sources],
        }
        if self.stereo_type:
            record["stereo_type"] = self.stereo_type
        return record


BuildingBlockCatalogue: TypeAlias = Mapping[str, tuple[BuildingBlock, ...]]


def merge_records(existing: dict, incoming: dict) -> dict:
    """Merge two normalized raw-stock records of the same key and variant.

    Keep the first spelling and the order of distinct offers. Prepared input
    must instead reject duplicates, not silently repair them.
    """
    existing["has_stereo"] |= incoming["has_stereo"]
    sources = existing["sources"]
    sources.extend(source for source in incoming["sources"] if source not in sources)
    return existing


def catalogue_from_blocks(blocks: Iterable[BuildingBlock]) -> BuildingBlockCatalogue:
    """Index a small, explicit selection without dropping repeated materials."""
    buckets: dict[str, list[BuildingBlock]] = {}
    for block in blocks:
        buckets.setdefault(block.inchikey[:14], []).append(block)
    return frozendict({key: tuple(records) for key, records in buckets.items()})


def match_building_blocks(
    catalogue: BuildingBlockCatalogue,
    inchikey: str,
) -> tuple[BuildingBlock, ...]:
    """Return all catalogue records sharing an InChIKey connectivity block.

    This is candidate retrieval only. Search uses ``compatible_records`` to
    check molecular identity and every specified stereo requirement before
    choosing a full record from this bucket.
    """

    return catalogue.get(inchikey[:14], ())


__all__ = [
    "BuildingBlock",
    "BuildingBlockCatalogue",
    "match_building_blocks",
]
