"""Tree-local reuse of raw, atom-mapped reaction-rule applications."""

from collections import OrderedDict
from copy import deepcopy
from itertools import chain
from math import isfinite
from sys import getsizeof

from chython.containers import MoleculeContainer
from chython.reactor import Reactor

from synplan.chem.reaction.reactor import CanonicalRetroReactor, apply_reaction_rule

_UNPREPARED = object()
# Attached by the planner; built-in reactors operate on the molecular graph.
_OCCURRENCE_METADATA = {
    "reactor_id",
    "rule_source",
    "rule_key",
    "policy_rank",
    "assumed_trivial",
    "selected_stock",
    "query_assessment_diagnostics",
}


class OwnedProducts(list):
    """Products copied for this cache-hit consumer and safe to modify in place."""

    __slots__ = ()


class _SubstrateKey(tuple):
    """The graph tuple is reused for every rule at one expansion."""

    def __new__(cls, atoms, bonds):
        key = super().__new__(cls, (atoms, bonds))
        key.cached_hash = tuple.__hash__(key)
        return key

    def __hash__(self):
        return self.cached_hash

    def __getnewargs__(self):
        return tuple(self)

    def __getstate__(self):
        # Recompute the tuple hash in the receiving process.
        return None


def _metadata_bytes(value, remaining, seen):
    """Bound traversal of arbitrary nested metadata copied by the backend."""
    identity = id(value)
    if identity in seen:
        return 0
    seen.add(identity)
    size = getsizeof(value)
    if remaining is not None and size > remaining:
        return size
    kind = type(value)
    if kind is dict:
        items = chain.from_iterable(value.items())
    elif kind in (tuple, list, set, frozenset):
        items = value
    elif kind in (str, bytes, int, float, bool, bytearray, type(None)):
        return size
    else:
        # A custom object's deep copy can own unobservable native memory.
        return size if remaining is None else remaining + 1
    for item in items:
        size += _metadata_bytes(
            item, None if remaining is None else remaining - size, seen
        )
        if remaining is not None and size > remaining:
            break
    return size


def _outcome_bytes(products, remaining):
    # Approximate the retained copies, including adjacency dictionaries, atom
    # objects and two directed bond references. This is not a process RSS limit.
    size = 128
    for product in products:
        size += 640 + 640 * len(product) + 128 * product.bonds_count
        if remaining is not None and size > remaining:
            break
        if product.meta:
            size += _metadata_bytes(
                product.meta, None if remaining is None else remaining - size, set()
            )
            if remaining is not None and size > remaining:
                break
    return size


def copy_molecule(product):
    """Detach mutable coordinates without forcing every lazy atom into memory."""
    molecule = product.copy()
    # In chython-synplan 1.108 both Element.copy and copy_native share
    # mutable Vector instances. Native storage also accepts immutable pairs
    # and creates a fresh (0, 0) vector for a missing entry on first access.
    state = getattr(getattr(molecule, "_atoms", None), "state", None)
    if state is not None and not state.atoms:
        state.coordinates = {
            i: (x, y) for i, (x, y) in state.coordinates.items() if x or y
        }
    else:
        for _, atom in molecule.atoms():
            atom.xy = tuple(atom.xy)
    return molecule


def _copy_products(products, container=list):
    copies = container()
    for product in products:
        molecule = copy_molecule(product)
        if product.meta:
            molecule.meta.update(deepcopy(product.meta))
        copies.append(molecule)
    return copies


class RuleOutcomeCache:
    """Cache completed enumerations under this tree's fixed rule collection.

    The value is upstream of route-specific screening, stock and fresh atom-ID
    allocation. Each consumer owns its product molecules. No live search nodes,
    rule ranks, or acceptance decisions are retained. The byte estimate includes
    staged and retained snapshots. A single enumeration may consume at most
    one eighth of a finite budget. Zero bypasses the cache and None restores
    entry-count-only admission.

    Misses count lookups absent from the cache. Bypasses count enumerations
    that skip staging or abandon it to respect the configured budget.
    """

    def __init__(self, maxsize: int = 1024, budget_mb: float | None = 64):
        if maxsize < 0:
            raise ValueError("maxsize must be nonnegative")
        if budget_mb is not None and (not isfinite(budget_mb) or budget_mb < 0):
            raise ValueError("budget_mb must be finite and nonnegative or None")
        self.maxsize = maxsize
        self.budget_bytes = None if budget_mb is None else int(budget_mb * 1024**2)
        self._entry_limit = (
            None if self.budget_bytes is None else self.budget_bytes // 8
        )
        self.current_bytes = self.staged_bytes = 0
        self.peak_bytes = self.peak_staged_bytes = 0
        self.evictions = self.oversized = 0
        self._entries = OrderedDict()
        self.hits = self.misses = self.bypasses = 0
        self.reactor_calls = self.incomplete = 0

    def statistics(self):
        """Scalar counts only, safe to retain after the tree releases the cache."""
        return {
            "entries": len(self._entries),
            "misses": self.misses,
            "bypasses": self.bypasses,
            "evictions": self.evictions,
            "oversized": self.oversized,
            "incomplete": self.incomplete,
            "budget_bytes": self.budget_bytes,
            "current_bytes": self.current_bytes,
            "peak_bytes": self.peak_bytes,
            "peak_staged_bytes": self.peak_staged_bytes,
        }

    @staticmethod
    def molecule_key(molecule):
        """Return an exact substrate key, or None for unsupported inputs.

        Include local atom numbering and traversal order. Both can change
        which mapped outcomes the backend returns under a top-K cap. The
        stereo signs use the backend's neighbor order as their reference.
        """
        if type(molecule) is not MoleculeContainer or (
            molecule.meta.keys() - _OCCURRENCE_METADATA
        ):
            return None
        atoms = tuple(
            (
                n,
                atom.atomic_number,
                atom.isotope,
                atom.charge,
                atom.is_radical,
                atom.implicit_hydrogens,
                atom.stereo,
                atom.extended_stereo,
                tuple(atom.xy),
                molecule.neighbor_numbers(n),
            )
            for n, atom in molecule.atoms()
        )
        bonds = tuple((n, m, int(bond), bond.stereo) for n, m, bond in molecule.bonds())
        return _SubstrateKey(atoms, bonds)

    @property
    def enabled(self):
        return self.maxsize > 0 and self.budget_bytes != 0

    def _evict(self):
        _, (_, size) = self._entries.popitem(last=False)
        self.current_bytes -= size
        self.evictions += 1

    def _reserve(self, size, entry_size):
        """Reserve cache-owned staging space before any product copy."""
        if self._entry_limit is not None:
            if entry_size + size > self._entry_limit:
                self.oversized += 1
                return False
            if self.staged_bytes + size > self.budget_bytes:
                # Other in-flight enumerations own the rest of the budget.
                return False
            while self.current_bytes + self.staged_bytes + size > self.budget_bytes:
                self._evict()
        self.staged_bytes += size
        self.peak_staged_bytes = max(self.peak_staged_bytes, self.staged_bytes)
        self.peak_bytes = max(self.peak_bytes, self.current_bytes + self.staged_bytes)
        return True

    def apply(
        self,
        molecule,
        rule,
        *,
        top_reactions_num,
        multirule,
        rm_dup,
        max_mapping_work,
        diagnostics,
        molecule_key=_UNPREPARED,
        apply_rule=apply_reaction_rule,
    ):
        """Yield ordered (products, grouped application count) pairs.

        A caller may prepare the substrate key once for an expansion. A
        partial iteration, an error, or a backend diagnostic never publishes
        an entry. Complete empty results are reusable with identical options.
        """
        key = None
        if self.enabled and type(rule) in (CanonicalRetroReactor, Reactor):
            if molecule_key is _UNPREPARED:
                molecule_key = self.molecule_key(molecule)
            if molecule_key is not None:
                key = (
                    molecule_key,
                    rule,
                    top_reactions_num,
                    multirule,
                    rm_dup,
                    max_mapping_work,
                    apply_rule,
                )
        entry = self._entries.get(key) if key is not None else None
        if entry is not None:
            self.hits += 1
            outcomes, _ = entry
            self._entries.move_to_end(key)
            for products, count in outcomes:
                yield _copy_products(products, OwnedProducts), count
            return

        if key is None:
            self.bypasses += 1
        else:
            self.misses += 1
        self.reactor_calls += 1
        diagnostic_start = len(diagnostics)
        snapshot = None
        entry_size = 0
        if key is not None:
            # Charge a full key to each entry even when one prepared graph tuple
            # is shared by several rules. Rule/function objects are caller-owned.
            atoms, bonds = molecule_key
            key_size = 544 + 320 * len(atoms) + 112 * len(bonds)
            if self._reserve(key_size, 0):
                entry_size = key_size
                snapshot = []
            else:
                self.bypasses += 1
        complete = False
        try:
            for products, count in apply_rule(
                molecule,
                rule,
                top_reactions_num=top_reactions_num,
                multirule=multirule,
                rm_dup=rm_dup,
                max_mapping_work=max_mapping_work,
                diagnostics=diagnostics,
                with_counts=True,
            ):
                if snapshot is not None:
                    remaining = (
                        None
                        if self._entry_limit is None
                        else self._entry_limit - entry_size
                    )
                    size = _outcome_bytes(products, remaining)
                    if self._reserve(size, entry_size):
                        entry_size += size
                        snapshot.append((_copy_products(products), count))
                    else:
                        self.bypasses += 1
                        snapshot = None
                        self.staged_bytes -= entry_size
                        entry_size = 0
                yield products, count
            complete = len(diagnostics) == diagnostic_start
            if complete and snapshot is not None and key not in self._entries:
                if len(self._entries) >= self.maxsize:
                    self._evict()
                self._entries[key] = (snapshot, entry_size)
                self.current_bytes += entry_size
        finally:
            self.staged_bytes -= entry_size
            if not complete:
                self.incomplete += 1
