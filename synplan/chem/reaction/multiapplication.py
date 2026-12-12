"""Group independent ring openings into one retrosynthetic search step.

The oligomer example's rule C opens a furan by breaking a C–O bond. A C–C
cut in a macrocycle can also leave one connected molecule, but it changes
the carbon skeleton. Each such cut remains a separate search choice.
"""

from collections.abc import Iterator
from dataclasses import dataclass

from chython.containers import MoleculeContainer
from chython.exceptions import InvalidAromaticRing

from synplan.chem.mapping import MappingBudgetExceeded, mapping_budget
from synplan.chem.reaction.reactor import CanonicalRetroReactor, apply_reaction_rule
from synplan.chem.reaction.site_history import RMAHistory, SiteEdits
from synplan.chem.stereo import has_stereo, has_stereo_groups


def _bonds(graph):
    return {(min(a, b), max(a, b)): bond for a, b, bond in graph.bonds()}


def _candidate(molecule, rule) -> bool:
    """Screen one-to-one templates for a possible carbon–heteroatom cleavage."""
    template = rule.single_template if isinstance(rule, CanonicalRetroReactor) else None
    if template is None:
        return False
    left, right = template
    if not set(left).issubset(right):
        return False
    removed = _bonds(left).keys() - _bonds(right).keys()
    if len(removed) != 1:
        return False
    # A query may leave the element unspecified. The substrate resolves it.
    elements = [getattr(left.atom(n), "atomic_number", None) for n in removed.pop()]
    if None not in elements and elements.count(6) != 1:
        return False
    return molecule.connected_components_count == 1 and not any(
        has_stereo(g) or has_stereo_groups(g) for g in (molecule, left, right)
    )


def _opening(
    before: MoleculeContainer, after: MoleculeContainer
) -> tuple[frozenset[int], SiteEdits] | None:
    """Return the reaction center and mapped edits for a valid opening, else None.

    Opening one ring removes one independent cycle and preserves C–C
    connectivity. Bond orders can change as the ring loses aromaticity.
    Only original atoms on edited bonds belong to the center.
    """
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
    edits: SiteEdits = {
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
    """One physical site, identified by its edited atoms on the parent.

    Multiple SMARTS mappings can describe the same center. Keep one mapping
    for replay and compare product SMILES to detect competing orientations.
    """

    mapping: dict[int, int]
    center: frozenset[int]
    outcome: str


def _combine(molecule, rule, sites):
    """Replay the original matches in order and collect each site's bond edits.

    An opening can invalidate another match or expose a new one. Recheck the
    remaining matches and leave newly exposed sites for a later search step.
    """
    history = []
    current = molecule
    for site in sites:
        product = rule.apply_at(current, site.mapping, recheck=current is not molecule)
        if product is None:
            return None
        change = _opening(current, product)
        if change is None or change[0] != site.center:
            return None
        history.append(change[1])
        current = product
    return current, {"applications": len(history), "sites": history}


def _grouped(molecule, rule, sites):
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
) -> Iterator[tuple[list[MoleculeContainer], RMAHistory | None]]:
    """Yield (precursors, history) pairs for one priority rule on one parent.

    Single applications have no history. At most one grouped outcome carries
    the mapped edits for all original sites in retrosynthetic application order.

    For example, three furans in a symmetric linear oligomer can give six
    mappings of rule C and two distinct single-site products. Retain all
    three centers to generate the fully opened precursor.

    Ineligible rules use ordinary single applications. If grouping fails,
    keep the valid singles found so far. Discovery and replay share the
    mapping budget. Exhaustion is recorded in ``diagnostics``.
    """
    if not _candidate(molecule, rule):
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
            for mapping, keep_single in rule.mapped_sites(molecule):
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

    yield from _select_outcomes(singles, grouped, limit)


def _select_outcomes(singles, grouped, limit):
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
