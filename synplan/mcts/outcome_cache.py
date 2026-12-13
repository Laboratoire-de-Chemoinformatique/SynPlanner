"""Tree-local reuse of raw, atom-mapped reaction-rule applications."""

from collections import OrderedDict
from copy import deepcopy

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


def _copy_products(products):
    copies = []
    for product in products:
        molecule = product.copy()
        if product.meta:
            molecule.meta.update(deepcopy(product.meta))
        copies.append(molecule)
    return copies


class RuleOutcomeCache:
    """Cache completed enumerations under this tree's fixed rule collection.

    The value is upstream of route-specific screening, stock and fresh atom-ID
    allocation. Each consumer owns its product molecules. No live search nodes,
    rule ranks, or acceptance decisions are retained.
    """

    def __init__(self, maxsize: int = 1024):
        if maxsize < 0:
            raise ValueError("maxsize must be nonnegative")
        self.maxsize = maxsize
        self._entries = OrderedDict()
        self.hits = self.misses = self.bypasses = 0
        self.reactor_calls = self.incomplete = 0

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
        return atoms, bonds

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
        if self.maxsize and type(rule) in (CanonicalRetroReactor, Reactor):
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
        if key is not None and key in self._entries:
            self.hits += 1
            outcomes = self._entries[key]
            self._entries.move_to_end(key)
            for products, count in outcomes:
                yield _copy_products(products), count
            return

        if key is None:
            self.bypasses += 1
        else:
            self.misses += 1
        self.reactor_calls += 1
        diagnostic_start = len(diagnostics)
        snapshot = []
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
                if key is not None:
                    snapshot.append((_copy_products(products), count))
                yield products, count
            complete = len(diagnostics) == diagnostic_start
        finally:
            if not complete:
                self.incomplete += 1
        if key is not None and complete:
            self._entries[key] = snapshot
            self._entries.move_to_end(key)
            if len(self._entries) > self.maxsize:
                self._entries.popitem(last=False)
