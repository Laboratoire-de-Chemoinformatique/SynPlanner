"""Group independent ring openings into one retrosynthetic search step.

Only carbon–heteroatom ring openings that preserve carbon–carbon connectivity
are eligible. Each match is checked on the molecule before grouping sites.
"""

from collections.abc import Iterator
from dataclasses import dataclass

from chython.containers import MoleculeContainer
from chython.exceptions import InvalidAromaticRing

from synplan.chem.mapping import MappingBudgetExceeded, mapping_budget
from synplan.chem.reaction.reactor import CanonicalRetroReactor, apply_reaction_rule
from synplan.chem.stereo import has_stereo, has_stereo_groups


def _bonds_by_atom_pair(graph):
    return {(min(a, b), max(a, b)): bond for a, b, bond in graph.bonds()}


def _is_candidate_rule(molecule, rule) -> bool:
    """Screen one-to-one templates for a possible carbon–heteroatom cleavage."""
    template = rule.single_template if isinstance(rule, CanonicalRetroReactor) else None
    if template is None:
        return False
    left, right = template
    if not set(left).issubset(right):
        return False
    removed = _bonds_by_atom_pair(left).keys() - _bonds_by_atom_pair(right).keys()
    if len(removed) != 1:
        return False
    # A query may leave the element unspecified. The substrate resolves it.
    elements = [getattr(left.atom(n), "atomic_number", None) for n in removed.pop()]
    if None not in elements and elements.count(6) != 1:
        return False
    return molecule.connected_components_count == 1 and not any(
        has_stereo(g) or has_stereo_groups(g) for g in (molecule, left, right)
    )


def _reaction_center(parent: MoleculeContainer, old_bonds, new_bonds) -> frozenset[int]:
    """Collect parent atoms on broken, formed or order-changed bonds."""
    changed = old_bonds.keys() ^ new_bonds.keys()
    changed.update(
        pair
        for pair in old_bonds.keys() & new_bonds.keys()
        if int(old_bonds[pair]) != int(new_bonds[pair])
    )
    return frozenset(n for pair in changed for n in pair if parent.has_atom(n))


def _get_ring_opening_center(
    before: MoleculeContainer, after: MoleculeContainer
) -> frozenset[int] | None:
    """Return the reaction center for a valid opening, else None.

    Opening one ring removes one independent cycle and preserves C–C
    connectivity. Bond orders can change as the ring loses aromaticity.
    """
    if after.connected_components_count != 1 or not set(before).issubset(after):
        return None
    if has_stereo(after) or has_stereo_groups(after):
        return None
    old, new = _bonds_by_atom_pair(before), _bonds_by_atom_pair(after)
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
    added = new.keys() - old.keys()
    if any(
        after.atom(a).atomic_number == after.atom(b).atomic_number == 6
        for a, b in added
    ):
        return None
    center = _reaction_center(before, old, new)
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
    return center


@dataclass
class _ReactionSite:
    """One physical site, identified by its edited atoms on the parent.

    Multiple SMARTS mappings can describe the same center. Keep one mapping
    for replay and compare product SMILES to detect competing orientations.
    """

    mapping: dict[int, int]
    center: frozenset[int]
    outcome: str


def _apply_rule_at_sites(molecule, rule, sites):
    """Replay the original matches, verifying each reaction center.

    An opening can invalidate another match or expose a new one. Recheck the
    remaining matches and leave newly exposed sites for a later search step.
    """
    current = molecule
    for site in sites:
        product = rule.apply_at(current, site.mapping, recheck=current is not molecule)
        if product is None or _get_ring_opening_center(current, product) != site.center:
            return None
        current = product
    return current


def _try_combined_application(molecule, rule, sites):
    """Require disjoint centers and the same product in both traversal orders.

    Even when the edits share no atoms, one can change another site's
    SMARTS context.
    """
    if len(sites) < 2:
        return None
    occupied = set()
    for site in sites:
        if occupied.intersection(site.center):
            return None
        occupied.update(site.center)
    forward = _apply_rule_at_sites(molecule, rule, sites)
    if forward is not None:
        backward = _apply_rule_at_sites(molecule, rule, reversed(sites))
        if backward is not None and str(forward) == str(backward):
            return forward, len(sites)
    return None


def apply_rule_with_auto_multiapplication(
    molecule: MoleculeContainer,
    rule: CanonicalRetroReactor,
    *,
    limit: int,
    max_mapping_work: int,
    diagnostics: list[dict],
) -> Iterator[tuple[list[MoleculeContainer], int | None]]:
    """Yield (precursors, application count) pairs for one rule on one parent.

    Single applications yield a count of None. Only the grouped opening
    carries the number of independent sites opened in that search step.

    Symmetry can give identical single-site products at distinct centers.
    Keep each center for replay even when the product is already known.

    Ineligible rules use ordinary single applications. If grouping fails,
    keep the valid singles found so far. Discovery and replay share the
    mapping budget. Exhaustion is recorded in ``diagnostics``.
    """
    if not _is_candidate_rule(molecule, rule):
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
    sites = {}
    can_group = limit > 1
    grouped = None
    try:
        with mapping_budget(max_mapping_work):
            seen_matches = set()
            for mapping in rule.mapped_sites(molecule):
                # Apply the ordinary symmetry filter only to singles. Grouping
                # must still check every orientation for competing products.
                keep_single = True
                if rule.automorphism_filter:
                    atoms = frozenset(mapping.values())
                    keep_single = atoms not in seen_matches
                    seen_matches.add(atoms)
                product = rule.apply_at(molecule, mapping, recheck=False)
                if product is None:
                    can_group = False
                    continue
                key = str(product)
                if keep_single:
                    singles.setdefault(key, product)
                    if len(singles) > limit:
                        del singles[max(singles)]
                if not can_group:
                    continue
                center = _get_ring_opening_center(molecule, product)
                if center is None:
                    can_group = False
                    continue
                # Opposite orientations can open the same ring. Conflicting
                # products at one site require separate search decisions.
                prior = sites.setdefault(center, _ReactionSite(mapping, center, key))
                if prior.outcome != key:
                    can_group = False
            if can_group:
                grouped = _try_combined_application(
                    molecule, rule, list(sites.values())
                )
    except MappingBudgetExceeded as error:
        diagnostics.append({"reason": "mapping_budget_exceeded", "detail": str(error)})
    except (IndexError, InvalidAromaticRing, ValueError):
        # As in ordinary application, keep valid outcomes already collected.
        pass

    yield from _limit_reaction_outcomes(singles, grouped, limit)


def _limit_reaction_outcomes(singles, grouped, limit):
    """Yield distinct singles up to the limit, reserving room for a new group.

    A limit of one disables grouping. Otherwise a verified all-sites product
    takes the last slot only if it differs from the retained singles.
    """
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


# Keep existing planner and user imports working.
apply_auto_rule = apply_rule_with_auto_multiapplication
