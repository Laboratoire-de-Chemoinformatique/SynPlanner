"""Building-block format dispatch, loading and preparation."""

from __future__ import annotations

import contextlib
import functools
import gzip
import json
import logging
import os
import shutil
import tempfile
from contextlib import closing
from io import TextIOWrapper
from itertools import groupby
from pathlib import Path
from typing import Any

import yaml
from chython.files.SDFrw import SDFRead
from tqdm.auto import tqdm

from synplan.chem.utils import (
    safe_canonicalization,
    standardize_sdf_text,
    standardize_smiles_batch,
)
from synplan.utils.files import (
    MoleculeReader,
    MoleculeWriter,
    atomic_output,
    count_sdf_records,
    count_smiles_records,
    iter_csv_smiles,
    iter_csv_smiles_blocks,
    iter_sdf_text_blocks,
    iter_smiles,
    iter_smiles_blocks,
)
from synplan.utils.parallel import process_pool_map_stream

from .core import BuildingBlockCatalogue
from .database import build_catalogue, load_building_block_catalogue
from .preparation import is_vendor_tsv
from .preparation import mcule_to_cxsmiles as mcule_to_cxsmiles


def load_building_blocks(
    building_blocks_path: str | Path,
    standardize: bool = True,
    silent: bool = True,
    num_workers: int | None = None,
    chunksize: int = 1000,
    *,
    header: bool = True,
    delimiter: str = ",",
    smiles_column: str = "SMILES",
) -> frozenset[str] | BuildingBlockCatalogue:
    """Load molecular stock or a cached stereo-aware vendor catalogue.

    Prepared catalogues retain their InChIKeys and vendor offers and skip
    chemistry preparation, regardless of ``standardize``.
    JSON/JSON.GZ is indexed into SQLite once; vendor TSV/TSV.GZ first performs
    chemistry preparation. SQLite files open directly with bounded reader caches.

    :param building_blocks_path: The path to the file containing the building blocks.
    :param standardize: Flag if building blocks have to be standardized before loading. Default=True.
    :param header: For CSV/CSV.GZ files: treat the first row as header. Default=True.
    :param delimiter: For CSV/CSV.GZ files: delimiter character. Default=",".
    :param smiles_column: For CSV/CSV.GZ files: header column name containing SMILES.
        Default="SMILES" (case-insensitive match is supported).
    :return: A read-only catalogue for JSON/SQLite/vendor TSV, otherwise a SMILES set.
    """

    building_blocks_path = Path(building_blocks_path).resolve()
    suffixes = "".join(building_blocks_path.suffixes).lower()
    vendor_tsv = (
        header
        and suffixes.endswith((".tsv", ".tsv.gz"))
        and is_vendor_tsv(building_blocks_path)
    )
    if suffixes.endswith((".json", ".json.gz", ".sqlite", ".sqlite.gz")) or vendor_tsv:
        return load_building_block_catalogue(
            building_blocks_path, num_workers=1 if num_workers is None else num_workers
        )
    return _load_smiles_building_blocks(
        building_blocks_path,
        standardize,
        silent,
        num_workers,
        chunksize,
        header=header,
        delimiter=delimiter,
        smiles_column=smiles_column,
    )


@functools.cache
def _load_smiles_building_blocks(
    building_blocks_path,
    standardize,
    silent,
    num_workers,
    chunksize,
    *,
    header,
    delimiter,
    smiles_column,
):
    suffixes = "".join(building_blocks_path.suffixes).lower()
    suffix = building_blocks_path.suffix.lower()
    table = suffixes.endswith((".csv", ".csv.gz", ".tsv", ".tsv.gz"))
    if not table and suffix not in {".smi", ".smiles", ".sdf"}:
        raise ValueError(
            f"Unsupported building blocks file extension: '{building_blocks_path.name}'. "
            "Supported: .smi, .smiles, .sdf, .csv, .csv.gz, .tsv, .tsv.gz, .json, .json.gz"
        )
    options = {
        "header": header,
        "delimiter": "\t" if suffixes.endswith((".tsv", ".tsv.gz")) else delimiter,
        "smiles_column": smiles_column,
    }
    if not standardize:
        if table:
            return frozenset(iter_csv_smiles(building_blocks_path, **options))
        if suffix == ".sdf":
            stock = set()
            with SDFRead(str(building_blocks_path)) as sdf:
                for mol in sdf:
                    with contextlib.suppress(Exception):
                        stock.add(str(mol))
            return frozenset(stock)
        return frozenset(iter_smiles(building_blocks_path))

    if num_workers is None:
        num_workers = max(1, os.cpu_count() - 1)
    if num_workers < 1:
        raise ValueError("num_workers must be >= 1")
    step = max(1, chunksize or (5000 if suffix == ".sdf" else 1000))
    worker = standardize_smiles_batch
    if table:
        total = None
        blocks = iter_csv_smiles_blocks(building_blocks_path, step, **options)
    elif suffix == ".sdf":
        total = count_sdf_records(building_blocks_path) if not silent else None
        blocks = iter_sdf_text_blocks(building_blocks_path, step)
        worker = standardize_sdf_text
    else:
        total = count_smiles_records(building_blocks_path) if not silent else None
        blocks = iter_smiles_blocks(building_blocks_path, step)

    stock = set()
    progress = _building_blocks_progress(total, silent=silent)
    try:
        for batch in _map_blocks(blocks, worker, num_workers=num_workers):
            if batch:
                stock.update(batch)
                if progress is not None:
                    progress.update(len(batch))
    finally:
        if progress is not None:
            progress.close()
    return frozenset(stock)


def standardize_building_blocks(
    input_file: str, output_file: str, *, num_workers: int = 1
) -> str:
    """Standardizes custom building blocks.

    :param input_file: The path to the file that stores the original building blocks.
    :param output_file: The path to the file that will store the standardized building
        blocks.
    :param num_workers: Worker processes for TSV to JSON/JSON.GZ/SQLite preparation.
    :return: The path to the file with standardized building blocks.
    """
    if input_file == output_file:
        raise ValueError("input_file name and output_file name cannot be the same.")

    if Path(output_file).suffix.lower() == ".sqlite":
        return str(
            build_catalogue(
                Path(input_file), Path(output_file), num_workers=num_workers
            )
        )

    if Path(output_file).name.lower().endswith((".json", ".json.gz")):
        return standardize_building_block_catalogue(
            input_file, output_file, num_workers=num_workers
        )

    with (
        MoleculeReader(input_file) as inp_file,
        MoleculeWriter(output_file) as out_file,
    ):
        for mol in tqdm(
            inp_file,
            desc="Number of building blocks processed: ",
            bar_format="{desc}{n} [{elapsed}]",
        ):
            try:
                mol = safe_canonicalization(mol)
            except Exception as e:
                logging.debug(e)
                continue
            out_file.write(mol)

    return output_file


def _building_blocks_progress(total: int | None, *, silent: bool):
    """Create a consistent progress bar for building blocks loading."""
    if silent:
        return None
    return tqdm(
        total=total,
        desc="Building blocks",
        unit="mol",
        unit_scale=True,
        unit_divisor=1000,
        dynamic_ncols=True,
        smoothing=0.1,
        disable=silent,
    )


def _map_blocks(blocks, worker_fn, *, num_workers: int):
    """Map blocks through worker function, optionally using a process pool.

    For `num_workers == 1`, this runs sequentially to avoid process-spawn overhead.
    """
    if num_workers < 1:
        raise ValueError("num_workers must be >= 1")
    if num_workers == 1:
        for block in blocks:
            yield worker_fn(block)
        return
    yield from process_pool_map_stream(blocks, worker_fn, max_workers=num_workers)


def _write_json_atomic(path: Path, records) -> None:
    with atomic_output(path) as temporary, temporary.open("wb") as handle:
        stream = (
            gzip.GzipFile(
                fileobj=handle, mode="wb", filename="", mtime=0, compresslevel=6
            )
            if path.suffix.lower() == ".gz"
            else handle
        )
        with TextIOWrapper(stream, encoding="utf-8", newline="\n") as text:
            text.write("{")
            for index, (key, group) in enumerate(
                groupby(records, key=lambda item: item[0])
            ):
                # SQLite records() has already decoded and normalized each material.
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


def standardize_building_block_catalogue(
    input_file: str | Path, output_file: str | Path, *, num_workers: int = 1
) -> str:
    """Prepare once through SQLite, then stream JSON with bounded memory."""

    source = Path(input_file)
    output = Path(output_file)
    if source.resolve() == output.resolve():
        raise ValueError("input_file name and output_file name cannot be the same.")
    if not output.name.lower().endswith((".json", ".json.gz")):
        raise ValueError("building-block catalogue output must use .json or .json.gz")
    if num_workers < 1:
        raise ValueError("num_workers must be >= 1")

    error_path = Path(f"{output}.errors.tsv")
    with tempfile.TemporaryDirectory() as folder:
        database = (
            source
            if source.suffix.lower() == ".sqlite"
            else Path(folder) / "stock.sqlite"
        )
        try:
            if database != source:
                build_catalogue(source, database, num_workers=num_workers)
            with closing(load_building_block_catalogue(database)) as stock:
                _write_json_atomic(output, stock.records())
            error_path.unlink(missing_ok=True)
        finally:
            errors = Path(f"{database}.errors.tsv")
            if errors.exists():
                error_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(errors, error_path)
    return str(output)


def vendor_names(catalogue: Any) -> dict[str, str]:
    """``{vendor code: trading name}`` read from a catalogue's release metadata.

    Only a prepared catalogue carries the ``meta.yaml`` its release was built
    with. Anything else answers empty, which leaves the caller showing the codes
    the records themselves hold.
    """

    metadata = getattr(catalogue, "metadata", None) or {}
    try:
        source = yaml.safe_load(metadata.get("source_metadata") or "") or {}
    except yaml.YAMLError:
        return {}
    vendors = source.get("vendors") if isinstance(source, dict) else None
    if not isinstance(vendors, dict):
        return {}
    return {
        str(code): str(entry["name"])
        for code, entry in vendors.items()
        if isinstance(entry, dict) and entry.get("name")
    }


__all__ = [
    "load_building_block_catalogue",
    "load_building_blocks",
    "standardize_building_block_catalogue",
    "standardize_building_blocks",
    "vendor_names",
]
