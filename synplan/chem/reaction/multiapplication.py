"""Conservative multi-site retrosynthesis for curated ring-opening rules."""

from collections.abc import Iterator
from dataclasses import dataclass

from chython.containers import MoleculeContainer
from chython.exceptions import InvalidAromaticRing

from synplan.chem.mapping import MappingBudgetExceeded, mapping_budget
from synplan.chem.reaction.reactor import CanonicalRetroReactor, apply_reaction_rule
from synplan.chem.stereo import has_stereo, has_stereo_groups


def _bonds(graph):
    return {(min(a, b), max(a, b)): bond for a, b, bond in graph.bonds()}


def _candidate(rule) -> bool:
    """Cheap template screen. Verify connectivity on the actual molecules too."""
    if not isinstance(rule, CanonicalRetroReactor) or not rule._one_shot:
        return False
    if len(rule._patterns) != 1 or len(rule._products) != 1:
        return False
    left, right = rule._patterns[0], rule._products[0]
    if not set(left).issubset(right):
        return False
    removed = _bonds(left).keys() - _bonds(right).keys()
    if len(removed) != 1:
        return False
    # A query may leave the element unspecified. The substrate resolves it.
    elements = [getattr(left.atom(n), "atomic_number", None) for n in removed.pop()]
    return None in elements or elements.count(6) == 1


def remap_rma(history: dict, mapping: dict[int, int]) -> dict:
    """Translate the two endpoints of each retro edit without changing bond orders."""

    def translate(bond):
        a, b, *orders = bond
        return [*sorted((mapping.get(a, a), mapping.get(b, b))), *orders]

    return {
        "applications": history["applications"],
        "sites": [
            {key: [translate(bond) for bond in bonds] for key, bonds in site.items()}
            for site in history["sites"]
        ],
    }


def _opening(
    before: MoleculeContainer, after: MoleculeContainer
) -> tuple[frozenset[int], dict] | None:
    """Return original center atoms and the mapped bond edits for one opening."""
    if after.connected_components_count != 1 or not set(before).issubset(after):
        return None
    if has_stereo(after) or has_stereo_groups(after):
        return None
    old, new = _bonds(before), _bonds(after)
    # Both graphs are connected. E - V + 1 is the number of independent cycles.
    if len(old) - len(before) != len(new) - len(after) + 1:
        return None
    removed = old.keys() - new.keys()
    if len(removed) != 1:
        return None
    edge = removed.pop()
    elements = {before.atom(n).atomic_number for n in edge}
    if (
        len(elements) != 2
        or 6 not in elements
        or 1 in elements
        or not old[edge].in_ring
    ):
        return None
    added = sorted(new.keys() - old.keys())
    if any(
        after.atom(a).atomic_number == after.atom(b).atomic_number == 6
        for a, b in added
    ):
        return None
    modified = sorted(k for k in old.keys() & new.keys() if int(old[k]) != int(new[k]))
    edits = {
        "broken": [[*edge, int(old[edge])]],
        "formed": [[*k, int(new[k])] for k in added],
        "modified": [[*k, int(old[k]), int(new[k])] for k in modified],
    }
    center = frozenset(
        n for k in [edge, *added, *modified] for n in k if before.has_atom(n)
    )
    for n, atom in before.atoms():
        other = after.atom(n)
        if (
            atom.atomic_number != other.atomic_number
            or atom.isotope != other.isotope
            or atom.charge != other.charge
            or atom.is_radical != other.is_radical
            or (n not in center and atom.implicit_hydrogens != other.implicit_hydrogens)
        ):
            return None
    return center, edits


@dataclass
class _Site:
    mapping: dict[int, int]
    center: frozenset[int]
    outcome: str


def _combine(molecule, rule, sites):
    """Replay only the original sites, checking the same match is still valid."""
    query = rule._patterns[0]
    history = []
    current = molecule
    for site in sites:
        if current is not molecule:
            if site.mapping not in query.get_mapping(
                current,
                automorphism_filter=False,
                searching_scope=set(site.mapping.values()),
            ):
                return None
        product = rule._patcher(current, site.mapping.copy())
        change = _opening(current, product)
        if change is None or change[0] != site.center:
            return None
        history.append(change[1])
        current = product
    return current, {"applications": len(history), "sites": history}


def _grouped(molecule, rule, sites):
    if len(sites) < 2:
        return None
    occupied = set()
    for site in sites:
        if occupied.intersection(site.center):
            return None
        occupied.update(site.center)
    forward = _combine(molecule, rule, sites)
    if forward is not None:
        backward = _combine(molecule, rule, reversed(sites))
        if backward is not None and str(forward[0]) == str(backward[0]):
            return forward
    return None


def apply_auto_rule(
    molecule: MoleculeContainer,
    rule: CanonicalRetroReactor,
    *,
    limit: int,
    max_mapping_work: int,
    diagnostics: list[dict],
) -> Iterator[tuple[list[MoleculeContainer], dict | None]]:
    """Yield (precursors, optional history) for one priority rule on one parent.

    Chython normally merges identical reactions before yielding them. A symmetric
    molecule can have several physical sites with the same single-site product,
    so retain their mappings separately until the grouped product has been built.
    """
    if (
        not _candidate(rule)
        or molecule.connected_components_count != 1
        or any(
            has_stereo(g) or has_stereo_groups(g)
            for g in (molecule, *rule._patterns, *rule._products)
        )
    ):
        for products in apply_reaction_rule(
            molecule,
            rule,
            top_reactions_num=limit,
            max_mapping_work=max_mapping_work,
            diagnostics=diagnostics,
        ):
            yield products, None
        return

    singles = {}
    seen_matches = set()
    sites = {}
    can_group = limit > 1
    grouped = None
    try:
        with mapping_budget(max_mapping_work):
            for mapping in rule._patterns[0].get_mapping(
                molecule, automorphism_filter=False
            ):
                # Check every orientation for competing edits even if the
                # ordinary reactor keeps only the first match per atom set.
                keep_single = True
                if rule._automorphism_filter:
                    atoms = frozenset(mapping.values())
                    keep_single = atoms not in seen_matches
                    seen_matches.add(atoms)
                try:
                    product = rule._patcher(molecule, mapping.copy())
                except InvalidAromaticRing:
                    can_group = False
                    continue
                key = str(product)
                if keep_single:
                    singles.setdefault(key, product)
                    if len(singles) > limit:
                        del singles[max(singles)]
                if not can_group:
                    continue
                change = _opening(molecule, product)
                if change is None:
                    can_group = False
                    continue
                center, _ = change
                # Opposite orientations can open the same ring. Conflicting
                # products at one site require separate search decisions.
                prior = sites.setdefault(center, _Site(mapping, center, key))
                if prior.outcome != key:
                    can_group = False
            if can_group:
                grouped = _grouped(molecule, rule, list(sites.values()))
    except MappingBudgetExceeded as error:
        diagnostics.append({"reason": "mapping_budget_exceeded", "detail": str(error)})
    except (IndexError, InvalidAromaticRing, ValueError):
        # As in ordinary application, keep valid outcomes already collected.
        pass

    if grouped is not None and str(grouped[0]) in singles:
        grouped = None
    # Preserve the normal enumeration order unless the cap would discard a
    # distinct single. In that case select by structure, independent of mapping order.
    slots = limit - int(grouped is not None)
    if len(singles) > slots:
        del singles[max(singles)]
    for product in singles.values():
        yield [product], None
    if grouped is not None:
        yield [grouped[0]], grouped[1]
