"""Reaction atom-atom mapping via neural attention (GPU-accelerated).

Three-stage concurrent pipeline:
  parse (ProcessPool) → GPU inference (main thread) → map + write (ProcessPool)
"""

import logging
import signal
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, field
from itertools import chain, count
from math import inf
from pathlib import Path
from typing import Literal, TextIO

import torch
from chython.containers import ReactionContainer
from chytorch.utils.data import ReactionEncoderDataset, collate_encoded_reactions
from chytorch.zoo.rxnmap import Model
from numpy import (
    argmax,
    array,
    concatenate,
    isclose,
    ix_,
    nonzero,
    ones,
    unravel_index,
    zeros,
)
from pydantic import Field
from scipy.linalg import block_diag
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from synplan.utils.config import BaseConfigModel
from synplan.utils.files import (
    RawReactionReader,
    extract_origin_fields,
    init_parse_worker,
    parse_error_message,
    parse_one,
    tsv_safe,
    write_error_row,
    write_error_tsv_header,
)
from synplan.utils.parallel import (
    _shutdown_process_pool_executor,
    default_num_workers,
    select_device,
)

logger = logging.getLogger(__name__)


# -- Configuration -----------------------------------------------------------


class MappingConfig(BaseConfigModel):
    """Configuration for the GPU reaction-mapping pipeline.

    :param batch_size: Batch size for GPU inference.
    :param chunk_size: Lines per streaming chunk.
    :param device: ``"cuda"``, ``"mps"``, ``"cpu"`` or *None* (auto-detect).
    :param no_amp: Disable automatic mixed precision.
    :param worker_timeout: Timeout in seconds per worker task (parse/map chunk).
        If a chunk takes longer, it is skipped and reactions are logged as failed.
        Set to 0 to disable.
    """

    batch_size: int = Field(default=16, ge=1)
    chunk_size: int = Field(default=5000, ge=1)
    device: Literal["cuda", "mps", "cpu"] | None = None
    no_amp: bool = False
    worker_timeout: int = Field(default=120, ge=0)


# -- Worker functions (module-level for ProcessPool pickling) ----------------


def _map_and_format(args):
    """Map reaction with pre-computed attention → ``(smiles | None, error | None)``."""
    rxn, am = args
    try:
        _map_reaction(rxn, am)
        return format(rxn, "m"), None
    except Exception as e:
        return None, f"mapping: {e}"


def _append_smi_source_fields(mapped_smiles: str, raw_item: str, fmt: str) -> str:
    """Restore original tab-separated source columns for mapped SMI records."""
    if fmt != "smi" or not isinstance(raw_item, str):
        return mapped_smiles
    parts = raw_item.split("\t", 1)
    if len(parts) == 1:
        return mapped_smiles
    return f"{mapped_smiles}\t{parts[1]}"


def _fix_dupes(molecules, counter):
    """Remap atoms if indices collide across *molecules*."""
    atoms = [n for m in molecules for n in m]
    if len(atoms) != len(set(atoms)):
        for m in molecules:
            m.remap({n: next(counter) for n in m})


def _side_info(molecules):
    """Build adjacency matrix, atomic numbers, and role-mask bits for one side.

    Returns ``(atom_map, adj, atomic_numbers, mask_bits)``.
    """
    atom_map = [n for m in molecules for n in m]
    adj_blocks = [m.adjacency_matrix() for m in molecules]
    adj = (
        block_diag(*adj_blocks).astype(bool)
        if adj_blocks
        else zeros((0, 0), dtype=bool)
    )
    atomic_nums = array(
        [a.atomic_number for m in molecules for _, a in m.atoms()],
        dtype=int,
    )
    # Role mask: [sep, sep, atoms..., sep, atoms..., ...]
    mask = (
        concatenate([[False], *[[False] + [True] * len(m) for m in molecules]])
        if molecules
        else array([False])
    )
    return atom_map, adj, atomic_nums, mask


def match_attention(reactants, products, attention, multiplier):
    """Match like elements, preferring neighbours of already matched atoms."""
    r_map, r_adj, r_atoms, r_mask = reactants
    p_map, p_adj, p_atoms, p_mask = products
    ram = concatenate([r_mask, zeros(len(p_mask) - 1, dtype=bool)])
    pam = concatenate([zeros(len(r_mask), dtype=bool), p_mask[1:]])
    scores = (attention[ix_(pam, ram)] + attention[ix_(ram, pam)].T) * (
        p_atoms[:, None] == r_atoms
    )

    mapping = {}
    scope = zeros(len(p_map), dtype=bool)
    unseen = ones(len(p_map), dtype=bool)
    for _ in p_map:
        rows = nonzero(scope)[0]
        candidates = scores[rows] if rows.size else scores
        i, j = unravel_index(argmax(candidates), candidates.shape)
        if rows.size:
            i = rows[i]
        if isclose(scores[i, j], 0.0):
            mapping.update(dict.fromkeys(set(p_map).difference(mapping), 0))
            break
        mapping[p_map[i]] = r_map[j]
        scores[ix_(p_adj[i], r_adj[j])] *= multiplier
        scores[i] = scores[:, j] = 0
        unseen[i] = scope[i] = False
        scope[p_adj[i] & unseen] = True
    return mapping


def renumber_molecules(molecules, numbers):
    """Apply one sequence of fresh atom IDs across a reaction side."""
    ids = {n: next(numbers) for mol in molecules for n in mol}
    for mol in molecules:
        mol.remap(ids)
    return ids


def apply_atom_mapping(rxn, reactant_ids, mapping, fixed):
    """Keep deduplicated IDs, otherwise number reactants, new products, then reagents."""
    if fixed:
        reactants = {n: n for n in reactant_ids}
    else:
        reactants = renumber_molecules(rxn.reactants, count(1))

    fresh = count(max(reactants.values()) + 1)
    products = {n: reactants.get(m) or next(fresh) for n, m in mapping.items()}
    for mol in rxn.products:
        mol.remap(products)
    if not fixed:
        renumber_molecules(rxn.reagents, fresh)
    rxn.flush_cache()


def _map_reaction(rxn, am, multiplier=1.75):
    """Apply atom-atom mapping using a pre-computed attention matrix."""
    c = count(1)
    _fix_dupes(list(chain(rxn.reactants, rxn.reagents)), c)
    _fix_dupes(list(rxn.products), c)
    fixed = next(c) != 1
    if fixed:
        rxn.flush_cache()
    reactants = _side_info(rxn.reactants)
    products = _side_info(rxn.products)
    if not reactants[0] or not products[0]:
        return False

    mapping = match_attention(reactants, products, am, multiplier)
    if any(n != m for n, m in mapping.items()):
        apply_atom_mapping(rxn, reactants[0], mapping, fixed)
        fixed = True
    fixed = rxn.fix_groups_mapping() or fixed
    return rxn.fix_mapping() or fixed


# -- Single-reaction helper --------------------------------------------------


def map_reaction(
    rxn: ReactionContainer,
    *,
    device: str | None = None,
    no_amp: bool = False,
) -> ReactionContainer:
    """Map a single reaction using GPU-accelerated neural attention.

    :param rxn: Reaction to map.
    :param device: ``"cuda"``, ``"mps"``, ``"cpu"`` or *None* (auto-detect).
    :param no_amp: Disable automatic mixed precision.
    :returns: The same reaction object with atom-atom mapping applied.
    """
    inference = MappingInference(device, no_amp)
    _map_reaction(rxn, inference.attention([rxn], 1)[0])
    return rxn


# -- GPU inference -----------------------------------------------------------


class MappingInference:
    """Share the model and device settings across batches of reactions."""

    def __init__(self, device, no_amp):
        self.device = select_device(device)
        self.use_amp = not no_amp and self.device.type in ("cuda", "mps")
        self.model = Model()
        self.model.to(self.device).eval()

    @torch.no_grad()
    def attention(self, reactions, batch_size):
        return _batched_attention(
            self.model, reactions, batch_size, self.device, self.use_amp
        )


def reaction_size(reaction):
    return sum(map(len, chain(reaction.reactants, reaction.products)))


def attention_weights(model, batch, amp_ctx):
    atoms, neighbors, distances, roles = batch
    n = atoms.size(1)
    mask = torch.zeros_like(roles, dtype=torch.float).masked_fill_(roles == 0, -inf)
    mask = mask.view(-1, 1, 1, n).expand(-1, model.nhead, n, -1)
    with amp_ctx:
        x = model.molecule_encoder((atoms, neighbors, distances)) * (
            roles > 1
        ).unsqueeze_(-1)
        x = x + model.role_encoder(roles)
        for layer in model.layers[:-1]:
            x, _ = layer(x, mask)
        _, weights = model.layers[-1](x, mask, need_embedding=False, need_weights=True)
    return [matrix.float().cpu().numpy() for matrix in weights]


def _batched_attention(model, reactions, batch_size, device, use_amp=False):
    """Compute attention matrices for *reactions* using batched GPU inference."""
    if not reactions:
        return []

    # Sort by size for efficient batching, then restore original order.
    order = sorted(range(len(reactions)), key=lambda i: reaction_size(reactions[i]))
    attns: list = [None] * len(reactions)
    amp_ctx = torch.autocast(device.type) if use_amp else nullcontext()

    ds = ReactionEncoderDataset([reactions[i] for i in order])
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_encoded_reactions,
    )

    positions = iter(order)
    for batch in dl:
        for matrix in attention_weights(model, batch.to(device), amp_ctx):
            attns[next(positions)] = matrix

    # Free GPU memory between chunks.
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()

    return attns


# -- Main pipeline -----------------------------------------------------------


def worker_results(pool, worker, items, *, timeout):
    """Submit one chunk concurrently and keep results in source order."""
    stage = "parse" if worker is parse_one else "mapping"
    futures = [pool.submit(worker, item) for item in items]
    for future in futures:
        try:
            yield future.result(timeout=timeout)
        except FuturesTimeoutError:
            future.cancel()
            yield None, f"{stage} timeout"
        except Exception as error:
            yield None, f"{stage} worker: {error}"


@dataclass
class MappingChunk:
    """Keep row provenance through parsing, inference and formatting."""

    offset: int
    items: list
    reactions: list = field(default_factory=list)
    indices: list[int] = field(default_factory=list)
    failures: list = field(default_factory=list)

    def infer(self, inference, batch_size):
        if not self.reactions:
            return []
        try:
            return inference.attention(self.reactions, batch_size)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            logger.warning("GPU OOM (%d rxns)", len(self.reactions))
            self.failures.extend((i, "GPU out of memory") for i in self.indices)
            self.reactions.clear()
            self.indices.clear()
            return []

    def write_failures(self, output):
        for index, error in self.failures:
            # RDF records use the first line. Preserve source fields in SMILES.
            item = self.items[index]
            line = item.partition("\n")[0] if isinstance(item, str) else str(item)
            original, info = extract_origin_fields(line, fmt="smi")
            details = parse_error_message(tsv_safe(str(error)), default_stage="mapping")
            write_error_row(output, original, info, *details)


def parse_chunk(chunks, pool, timeout):
    raw = next(chunks, None)
    if raw is None:
        return None
    chunk = MappingChunk(*raw)
    results = worker_results(pool, parse_one, chunk.items, timeout=timeout)
    for i, (rxn, error) in enumerate(results):
        if rxn is None:
            chunk.failures.append((i, error))
        else:
            chunk.reactions.append(rxn)
            chunk.indices.append(i)
    return chunk


@dataclass
class MappingPipeline:
    """Overlap parsing, inference and ordered output for a single mapping run."""

    output: TextIO
    errors: TextIO | None
    progress: tqdm
    fmt: str
    mapped: int = 0
    failed: int = 0

    def write(self, chunk, attention, pool, timeout):
        pairs = zip(chunk.reactions, attention, strict=True)
        results = worker_results(pool, _map_and_format, pairs, timeout=timeout)
        for i, (smiles, error) in zip(chunk.indices, results, strict=True):
            if smiles is None:
                if error == "mapping timeout":
                    logger.warning(
                        "Mapping timeout for reaction at offset %d+%d", chunk.offset, i
                    )
                chunk.failures.append((i, error))
            else:
                self.output.write(
                    _append_smi_source_fields(smiles, chunk.items[i], self.fmt) + "\n"
                )
                self.mapped += 1
        self.failed += len(chunk.failures)
        if self.errors:
            chunk.write_failures(self.errors)
        self.progress.update(len(chunk.items))

    def run(self, chunks, inference, config, workers, stop):
        worker_timeout = config.worker_timeout or None
        with ExitStack() as stack:
            threads = stack.enter_context(ThreadPoolExecutor(max_workers=2))
            pool = ProcessPoolExecutor(
                max_workers=workers,
                initializer=init_parse_worker,
                initargs=(self.fmt,),
            )
            stack.callback(_shutdown_process_pool_executor, pool, force_terminate=True)

            # One chunk ahead and one behind inference. Await every write in order
            # so an I/O failure cannot be mistaken for a graceful stop.
            parsing = threads.submit(parse_chunk, chunks, pool, worker_timeout)
            writing = None
            while not stop.is_set() and (chunk := parsing.result()) is not None:
                parsing = threads.submit(parse_chunk, chunks, pool, worker_timeout)
                attention = chunk.infer(inference, config.batch_size)
                if writing is not None:
                    writing.result()
                writing = threads.submit(
                    self.write, chunk, attention, pool, worker_timeout
                )
            if writing is not None:
                writing.result()


def map_reactions_from_file(
    config: MappingConfig,
    input_reaction_data_path: str | Path,
    mapped_reaction_data_path: str | Path = "reaction_data_mapped.smi",
    *,
    num_workers: int = 0,
    silent: bool = True,
    ignore_errors: bool = False,
    error_file_path: str | Path | None = None,
) -> None:
    """Map reactions from file using a 3-stage GPU pipeline.

    :param config: Mapping configuration.
    :param input_reaction_data_path: Input reaction SMILES file.
    :param mapped_reaction_data_path: Output file for mapped reactions.
    :param num_workers: CPU worker processes (0 = auto).
    :param silent: Suppress progress bar.
    :param ignore_errors: Write failed records to a default error TSV when no path is supplied.
    :param error_file_path: Explicit TSV path for failures. Failed reactions are omitted from the mapped output.
    """
    input_path = Path(input_reaction_data_path)
    output_path = Path(mapped_reaction_data_path)

    workers = num_workers if num_workers > 0 else default_num_workers()

    error_path: Path | None = None
    if error_file_path is not None:
        error_path = Path(error_file_path)
    elif ignore_errors:
        error_path = output_path.with_suffix(".errors.tsv")

    raw_reader = RawReactionReader(input_path)

    total = raw_reader.count()
    logger.info("Total: %d reactions", total)

    inference = MappingInference(config.device, config.no_amp)
    logger.info(
        "Device: %s  AMP: %s  Workers: %d", inference.device, inference.use_amp, workers
    )

    stop = threading.Event()

    def handle_sigterm(signum, frame):
        logger.warning("SIGTERM received — stopping mapping pipeline")
        stop.set()

    t0 = time.perf_counter()
    with ExitStack() as stack:
        previous = signal.signal(signal.SIGTERM, handle_sigterm)
        stack.callback(signal.signal, signal.SIGTERM, previous)
        out = stack.enter_context(output_path.open("w", encoding="utf-8"))
        errors = None
        if error_path:
            errors = stack.enter_context(error_path.open("w", encoding="utf-8"))
            write_error_tsv_header(errors)
        progress = stack.enter_context(
            tqdm(total=total, desc="Mapping", unit="rxn", disable=silent)
        )
        pipeline = MappingPipeline(out, errors, progress, raw_reader.format)
        chunks = raw_reader.iter_chunks(config.chunk_size)
        pipeline.run(chunks, inference, config, workers, stop)

    elapsed = time.perf_counter() - t0

    throughput = (pipeline.mapped + pipeline.failed) / elapsed if elapsed > 0 else 0
    summary = (
        f"Mapped {pipeline.mapped}, failed {pipeline.failed} "
        f"in {elapsed:.1f}s ({throughput:.0f} rxn/s)"
    )
    print(summary)
    logger.info(summary)
    if error_path and pipeline.failed:
        logger.info("Errors written to: %s", error_path)
