"""Stream prepared stock or convert raw vendor rows to catalogue materials.

Only raw TSV rows run chemistry and collect per-row errors. Prepared JSON is
already keyed: decode its fields, rejecting any malformed input as a unit.
"""

from __future__ import annotations

import csv
import functools
import gzip
import json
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

from .core import STEREO_TYPES, BuildingBlock, add_vendor_price, parse_price

_LEGACY_CX_R = re.compile(r"(?:\||,)r(?=[:,|])")


def is_prepared_catalogue(path: Path) -> bool:
    return path.name.lower().endswith((".json", ".json.gz"))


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


def map_batches(batches, worker, num_workers, *, ordered=False):
    """Keep vendor rows in file order. Plain stock is an unordered set."""
    if num_workers < 1:
        raise ValueError("num_workers must be >= 1")
    if num_workers == 1:
        return map(worker, batches)
    options = {"ordered": True, "timeout": 0} if ordered else {}
    return process_pool_map_stream(batches, worker, max_workers=num_workers, **options)


def vendor_worker(source, columns):
    header = columns or ()
    smiles_columns = [name for name in header if name.casefold() == "smiles"]
    price_columns = _price_columns(header)
    if len(smiles_columns) != 1:
        raise ValueError(f"{source}: expected exactly one SMILES column")
    if not price_columns and "sources" not in header:
        raise ValueError(f"{source}: expected at least one *_ppg vendor column")
    return functools.partial(
        _prepare_catalogue_batch,
        smiles_column=smiles_columns[0],
        price_columns=price_columns,
    )


def prepare_catalogue_batches(source: Path, num_workers: int):
    """Emit materials and rejects in source order, including across workers."""
    try:
        stream = open_text(source)
    except OSError as error:
        raise ValueError(f"Could not read building-block TSV {source}") from error

    with stream:
        reader = csv.DictReader(stream, delimiter="\t")
        worker = vendor_worker(source, reader.fieldnames)
        batches = chunked(enumerate(reader, start=2), 1000)
        yield from map_batches(batches, worker, num_workers, ordered=True)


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
        price = parse_price(raw_price, f"{column}: price {raw_price!r}")
        if price > 0.0:
            add_vendor_price(sources, column[: -len("_ppg")], price)
    return sources


def read_stock_molecule(text: str) -> MoleculeContainer:
    molecule = smiles(text, strict_stereo=True)
    if not isinstance(molecule, MoleculeContainer):
        raise ValueError("SMILES does not describe one molecule")
    return molecule


def stock_stereo_type(raw_smiles, stereo_type, sources):
    # The pinned reader ignores legacy CX r. Never promote it to absolute stock.
    if not _LEGACY_CX_R.search(raw_smiles):
        return stereo_type.removesuffix(" (not confirmed)")
    if not sources:
        raise ValueError("CX r requires source metadata for unassessed stock")
    return "unknown"


def _prepare_row(row, line_number, smiles_column, price_columns) -> BuildingBlock:
    if None in row or None in row.values():
        raise ValueError("row does not match the header column count")
    raw_smiles = row[smiles_column].strip()
    if not raw_smiles:
        raise ValueError("SMILES is empty")
    sources = _vendor_offers(row, price_columns)
    molecule = safe_canonicalization(
        read_stock_molecule(raw_smiles), clean_stereo=False
    )
    smiles_text = str(molecule)
    key = inchi_key(molecule)
    if inchi_key(read_stock_molecule(smiles_text)) != key:
        raise ValueError("prepared SMILES changes identity when read back")
    stereo_type = stock_stereo_type(raw_smiles, row.get("stereo_type", ""), sources)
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


def check_mcule_groups(molecule, centres, kind, group):
    conflict = "Existing CX groups conflict with the Mcule material declaration"
    if kind == "absolute":
        raise ValueError(conflict)
    if group is None:
        return
    groups = {molecule.atom(n).extended_stereo for n in centres}
    if len(groups) != 1 or None in groups:
        raise ValueError(conflict)
    (group_id,) = groups
    if (group_id < 0) != (group == "o"):
        raise ValueError(conflict)


def grouped_smiles(molecule, centres, group):
    text = str(molecule)
    if not centres <= molecule.stereogenic_tetrahedrons.keys():
        raise ValueError("Mcule REL/RAC conversion supports tetrahedral centres only")
    indices = ",".join(
        str(i) for i, n in enumerate(molecule.smiles_atoms_order) if n in centres
    )
    annotation = f"{group}1:{indices}"
    text = (
        f"{text[:-1]},{annotation}|" if text.endswith("|") else f"{text} |{annotation}|"
    )
    return str(read_stock_molecule(text))


def mcule_kind(stereo_type):
    kind = stereo_type.strip().lower().removesuffix(" (not confirmed)")
    kind = {
        "abs": "absolute",
        "rel": "relative",
        "rac": "racemic",
        "unk": "unknown",
    }.get(kind, kind)
    if kind not in STEREO_TYPES:
        raise ValueError(f"Unknown Mcule stereo type: {stereo_type!r}")
    return kind


def mcule_to_cxsmiles(smiles_text: str, stereo_type: str) -> tuple[str, str]:
    """Return canonical CXSMILES and the Mcule material declaration; retain both.

    REL/RAC link all depicted tetrahedral centres in one OR/AND group. E/Z stays
    unchanged. UNK is not an OR group, and RAC's 1:1 ratio requires the declaration.
    Plain SMILES cannot recover the distinction between wavy and unmarked centres
    in a source drawing; unassigned centres are never assigned here.
    """
    kind = mcule_kind(stereo_type)
    if _LEGACY_CX_R.search(smiles_text):
        raise ValueError(
            "Legacy CX r needs separate assessment; it is not a Mcule stereo type"
        )
    molecule = read_stock_molecule(smiles_text)
    if not kind and has_stereo(molecule):
        kind = (
            "unknown"  # Missing export metadata is not confirmation of absolute stock.
        )
    group = {"relative": "o", "racemic": "&"}.get(kind)
    centres = {n for n, atom in molecule.atoms() if atom.stereo is not None}
    if has_stereo_groups(molecule):
        check_mcule_groups(molecule, centres, kind, group)
    elif group and centres:
        return grouped_smiles(molecule, centres, group), kind
    return str(molecule), kind
