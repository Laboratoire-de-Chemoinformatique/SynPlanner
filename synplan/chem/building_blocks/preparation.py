"""Stream prepared stock or convert raw vendor rows to catalogue materials.

Only raw TSV rows run chemistry and collect per-row errors. Prepared JSON is
already keyed: decode its fields, rejecting any malformed input as a unit.
"""

from __future__ import annotations

import csv
import functools
import gzip
import json
import math
import re
from collections.abc import Iterator
from pathlib import Path

import ijson
from chython import inchi_key, smiles
from chython.containers import MoleculeContainer

from synplan.chem.stereo import has_stereo, has_stereo_groups
from synplan.chem.utils import safe_canonicalization
from synplan.utils.files import open_text
from synplan.utils.parallel import chunked, process_pool_map_stream

from .core import STEREO_TYPES, BuildingBlock, add_vendor_price

_LEGACY_CX_R = re.compile(r"(?:\||,)r(?=[:,|])")


def iter_prepared_catalogue(path: Path) -> Iterator[BuildingBlock]:
    """Preserve duplicate keys for the index to check, including material lists."""
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    try:
        with opener(path, "rb") as stream:
            for key, record in ijson.kvitems(stream, ""):
                variants = record if isinstance(record, list) else (record,)
                if not variants:
                    raise ValueError(f"{path}: empty material variants for {key}")
                for variant in variants:
                    yield BuildingBlock.from_record(key, variant, context=str(path))
    except (OSError, EOFError, ijson.JSONError) as error:
        raise ValueError(
            f"Could not read building-block catalogue {path}: {error}"
        ) from error


def _price_columns(header):
    return [name for name in header if name.casefold().endswith("_ppg")]


def is_vendor_tsv(path: Path) -> bool:
    """A plain SMILES table may also have a TSV extension."""
    with open_text(path) as stream:
        columns = next(csv.reader(stream, delimiter="\t"), ())
    return "sources" in columns or bool(_price_columns(columns))


def prepare_catalogue_batches(source: Path, num_workers: int):
    """Emit materials and rejects in source order, including across workers."""
    try:
        stream = open_text(source)
    except OSError as error:
        raise ValueError(f"Could not read building-block TSV {source}") from error

    with stream:
        reader = csv.DictReader(stream, delimiter="\t")
        header = tuple(reader.fieldnames or ())
        smiles_columns = [name for name in header if name.casefold() == "smiles"]
        price_columns = _price_columns(header)
        if len(smiles_columns) != 1:
            raise ValueError(f"{source}: expected exactly one SMILES column")
        if not price_columns and "sources" not in header:
            raise ValueError(f"{source}: expected at least one *_ppg vendor column")
        worker = functools.partial(
            _prepare_catalogue_batch,
            smiles_column=smiles_columns[0],
            price_columns=price_columns,
        )
        batches = chunked(enumerate(reader, start=2), 1000)
        if num_workers == 1:
            yield from map(worker, batches)
        else:
            yield from process_pool_map_stream(
                batches, worker, max_workers=num_workers, ordered=True, timeout=0
            )


def _prepare_catalogue_batch(rows, *, smiles_column, price_columns):
    records, errors = [], []
    for line_number, row in rows:
        try:
            records.append(_prepare_row(row, line_number, smiles_column, price_columns))
        except Exception as error:
            errors.append((line_number, str(error) or type(error).__name__))
    return records, errors


def _vendor_offers(row, price_columns):
    sources = json.loads(row["sources"]) if row.get("sources") else []
    for column in price_columns:
        raw_price = row[column].strip()
        if not raw_price:
            continue
        try:
            price = float(raw_price)
        except ValueError as error:
            raise ValueError(f"{column}: price {raw_price!r} is not numeric") from error
        if not math.isfinite(price) or price < 0.0:
            raise ValueError(
                f"{column}: price {raw_price!r} must be finite and non-negative"
            )
        if price > 0.0:
            add_vendor_price(sources, column[: -len("_ppg")], price)
    return sources


def _prepare_row(row, line_number, smiles_column, price_columns) -> BuildingBlock:
    if None in row or any(value is None for value in row.values()):
        raise ValueError("row does not match the header column count")
    raw_smiles = row[smiles_column].strip()
    if not raw_smiles:
        raise ValueError("SMILES is empty")
    sources = _vendor_offers(row, price_columns)
    molecule = smiles(raw_smiles, strict_stereo=True)
    if not isinstance(molecule, MoleculeContainer):
        raise ValueError("SMILES does not describe one molecule")
    molecule = safe_canonicalization(molecule, clean_stereo=False)
    smiles_text = str(molecule)
    key = inchi_key(molecule)
    restored = smiles(smiles_text, strict_stereo=True)
    if inchi_key(restored) != key:
        raise ValueError("prepared SMILES changes identity when read back")
    stereo_type = (row.get("stereo_type") or "").removesuffix(" (not confirmed)")
    # The pinned reader ignores the legacy molecule-level CX r flag.
    # Keep its supplier ID, but never promote it to absolute stock.
    if _LEGACY_CX_R.search(raw_smiles):
        if not sources:
            raise ValueError("CX r requires source metadata for unassessed stock")
        stereo_type = "unknown"
    return BuildingBlock.from_record(
        key,
        {
            "smiles": smiles_text,
            "sources": sources,
            "has_stereo": has_stereo(molecule),
            "stereo_type": stereo_type,
        },
        context=f"row {line_number}",
    )


def mcule_to_cxsmiles(smiles_text: str, stereo_type: str) -> tuple[str, str]:
    """Return canonical CXSMILES and the Mcule material declaration; retain both.

    REL/RAC link all depicted tetrahedral centres in one OR/AND group. E/Z stays
    unchanged. UNK is not an OR group, and RAC's 1:1 ratio requires the declaration.
    Plain SMILES cannot recover the distinction between wavy and unmarked centres
    in a source drawing; unassigned centres are never assigned here.
    """
    kind = stereo_type.strip().lower().removesuffix(" (not confirmed)")
    kind = {
        "abs": "absolute",
        "rel": "relative",
        "rac": "racemic",
        "unk": "unknown",
    }.get(kind, kind)
    if kind not in STEREO_TYPES:
        raise ValueError(f"Unknown Mcule stereo type: {stereo_type!r}")
    if _LEGACY_CX_R.search(smiles_text):
        raise ValueError(
            "Legacy CX r needs separate assessment; it is not a Mcule stereo type"
        )
    molecule = smiles(smiles_text, strict_stereo=True)
    if not isinstance(molecule, MoleculeContainer):
        raise ValueError("Mcule SMILES must describe a molecule")
    if not kind and has_stereo(molecule):
        kind = (
            "unknown"  # Missing export metadata is not confirmation of absolute stock.
        )
    text = str(molecule)
    group = {"relative": "o", "racemic": "&"}.get(kind)
    centres = {n for n, atom in molecule.atoms() if atom.stereo is not None}
    if has_stereo_groups(molecule):
        groups = {molecule.atom(n).extended_stereo for n in centres}
        if kind == "absolute" or (
            group
            and (
                None in groups
                or len(groups) != 1
                or (next(iter(groups)) < 0) != (group == "o")
            )
        ):
            raise ValueError(
                "Existing CX groups conflict with the Mcule material declaration"
            )
        return text, kind
    if group and centres:
        if not centres <= molecule.stereogenic_tetrahedrons.keys():
            raise ValueError(
                "Mcule REL/RAC conversion supports tetrahedral centres only"
            )
        indices = ",".join(
            str(i) for i, n in enumerate(molecule.smiles_atoms_order) if n in centres
        )
        annotation = f"{group}1:{indices}"
        text = (
            f"{text[:-1]},{annotation}|"
            if text.endswith("|")
            else f"{text} |{annotation}|"
        )
        text = str(smiles(text, strict_stereo=True))
    return text, kind
