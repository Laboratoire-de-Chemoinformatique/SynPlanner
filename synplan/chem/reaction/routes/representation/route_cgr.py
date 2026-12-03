"""Compose detached synthesis routes into condensed graphs of reaction."""

from __future__ import annotations

import logging
from itertools import chain, count
from typing import TYPE_CHECKING

from chython.containers import CGRContainer

from synplan.chem.reaction.reactor import (
    ATOM_ORIGINS_META,
    ROUTE_ATOM_MAPPING_CONTRACT,
)
from synplan.chem.reaction.routes.contracts import (
    RouteCGRBuildResult,
    RouteDiagnostic,
)
from synplan.chem.reaction.routes.representation.container import (
    enable_route_cgr_container,
)
from synplan.chem.reaction.routes.representation.deconvolution import (
    reaction_from_step_cgr,
)
from synplan.chem.reaction.routes.representation.state import (
    RouteDynamicBond,
    bond_key,
    route_atom,
    transient_bond,
)
from synplan.chem.reaction.routes.representation.stereo import (
    snapshot,
)
from synplan.chem.reaction.routes.traversal import steps_by_product
from synplan.chem.stereo import has_stereo

if TYPE_CHECKING:
    from collections.abc import Mapping

    from synplan.chem.reaction.routes.route import Route

logger = logging.getLogger(__name__)


def _record_route_orders(
    cgr,
    route_order,
    route_step_order,
    bond_route_orders,
    atom_route_orders,
    bond_route_step_orders,
    atom_route_step_orders,
):
    """Collect route depth and chronological step metadata after remapping."""

    for atom_num, atom in cgr.atoms():
        if getattr(atom, "is_dynamic", False):
            atom_route_orders.setdefault(atom_num, set()).add(route_order)
            atom_route_step_orders.setdefault(atom_num, set()).add(route_step_order)

    for atom1, atom2, bond in cgr.bonds():
        if bond.order == bond.p_order:
            continue
        key = bond_key(atom1, atom2)
        bond_route_orders.setdefault(key, set()).add(route_order)
        bond_route_step_orders.setdefault(key, set()).add(route_step_order)
        atom_route_orders.setdefault(atom1, set()).add(route_order)
        atom_route_orders.setdefault(atom2, set()).add(route_order)
        atom_route_step_orders.setdefault(atom1, set()).add(route_step_order)
        atom_route_step_orders.setdefault(atom2, set()).add(route_step_order)


def _atom_step_state(atom):
    return (atom.charge, atom.p_charge, atom.is_radical, atom.p_is_radical)


def _bond_step_state(bond):
    return (bond.order, bond.p_order)


def _aromatic_n_hydrogens(molecules):
    return {
        n: atom.implicit_hydrogens
        for molecule in molecules
        for n, atom in molecule.atoms()
        if atom.atomic_number == 7
        and atom.hybridization == 4  # aromatic in Chython
        and atom.implicit_hydrogens is not None
    }


def _record_deconvolution_labels(
    reaction,
    cgr,
    route_step_order,
    atom_step_states,
    bond_step_states,
):
    """Collect per-step CGR states needed for native RouteCGR deconvolution."""

    # Chython includes unchanged reagents on both sides of the raw reconstruction.
    before = _aromatic_n_hydrogens(chain(reaction.reactants, reaction.reagents))
    after = _aromatic_n_hydrogens(chain(reaction.products, reaction.reagents))
    hydrogens = {n: (before.get(n), after.get(n)) for n in before.keys() | after.keys()}
    for atom_num, atom in cgr.atoms():
        state = _atom_step_state(atom) + hydrogens.get(atom_num, ())
        atom_step_states.setdefault(atom_num, {})[route_step_order] = state

    for atom1, atom2, bond in cgr.bonds():
        bond_step_states.setdefault(bond_key(atom1, atom2), {})[route_step_order] = (
            _bond_step_state(bond)
        )
    return hydrogens


def _apply_route_orders(
    cgr,
    bond_route_orders,
    atom_route_orders,
    bond_route_step_orders,
    atom_route_step_orders,
    atom_step_states,
    bond_step_states,
    preserve_transient_bonds,
):
    if preserve_transient_bonds:
        for atom1, atom2 in sorted(
            set(bond_step_states) - {bond_key(a1, a2) for a1, a2, _ in cgr.bonds()}
        ):
            if cgr.has_atom(atom1) and cgr.has_atom(atom2):
                cgr.add_bond(atom1, atom2, transient_bond())

    for atom1, atom2, bond in list(cgr.bonds()):
        key = bond_key(atom1, atom2)
        has_step_states = key in bond_step_states
        route_orders = bond_route_orders.get(key)
        if not route_orders:
            atom1_orders = atom_route_orders.get(atom1, set())
            atom2_orders = atom_route_orders.get(atom2, set())
            route_orders = (atom1_orders & atom2_orders) or (
                atom1_orders | atom2_orders
            )
        route_step_orders = bond_route_step_orders.get(key)
        if not route_step_orders:
            atom1_steps = atom_route_step_orders.get(atom1, set())
            atom2_steps = atom_route_step_orders.get(atom2, set())
            route_step_orders = (atom1_steps & atom2_steps) or (
                atom1_steps | atom2_steps
            )
        if not route_orders and not route_step_orders and not has_step_states:
            continue
        route_order = min(route_orders) if route_orders else None
        if isinstance(bond, RouteDynamicBond):
            bond.route_order = route_order
            bond.route_step_order = set(route_step_orders)
        else:
            bond = RouteDynamicBond.from_bond(
                bond,
                route_order,
                route_step_orders,
            )
            cgr.set_bond(atom1, atom2, bond)
        bond.route_bond_step_states = dict(bond_step_states.get(key, {}))

    for atom_num in sorted(
        set(atom_route_orders) | set(atom_route_step_orders) | set(atom_step_states)
    ):
        if cgr.has_atom(atom_num):
            cgr.replace_atom(
                atom_num,
                route_atom(
                    cgr.atom(atom_num),
                    atom_route_orders.get(atom_num, set()),
                    atom_route_step_orders.get(atom_num, set()),
                ),
            )
            cgr.atom(atom_num).route_atom_step_states = dict(
                atom_step_states.get(atom_num, {})
            )

    cgr.flush_cache()
    return cgr


def _compose_cgrs(
    curr_cgr: CGRContainer,
    accum_cgr: CGRContainer,
    preserve_transient_bonds: bool,
):
    composed_cgr = curr_cgr.compose(accum_cgr)
    if not preserve_transient_bonds:
        return composed_cgr

    for atom1, atom2, bond in curr_cgr.bonds():
        next_bond = accum_cgr.get_bond(atom1, atom2)
        if (
            bond.order is None
            and (
                bond.p_order is None
                or (
                    next_bond is not None
                    and next_bond.order == bond.p_order
                    and next_bond.p_order is None
                )
            )
            and composed_cgr.get_bond(atom1, atom2) is None
        ):
            if bond.p_order is None:
                composed_cgr.add_bond(atom1, atom2, bond)
                continue
            composed_cgr.add_bond(atom1, atom2, transient_bond())

    for atom1, atom2, bond in accum_cgr.bonds():
        if (
            bond.order is None
            and bond.p_order is None
            and composed_cgr.get_bond(atom1, atom2) is None
        ):
            composed_cgr.add_bond(atom1, atom2, bond)

    return composed_cgr


def _validate_atom_origins(reactions, *, allow_missing: bool = False) -> bool:
    """Validate native provenance once, optionally recognizing legacy routes."""

    if not reactions:
        if allow_missing:
            return False
        raise ValueError("cannot compose an empty route")

    origin_tables = []
    for step, reaction in enumerate(reactions, 1):
        for side_name, molecules in (
            ("reactant", reaction.reactants),
            ("product", reaction.products),
        ):
            for molecule_index, molecule in enumerate(molecules):
                origins = molecule.meta.get(ATOM_ORIGINS_META)
                if origins is None:
                    if allow_missing:
                        return False
                    raise ValueError(
                        "native RouteCGR requires atom-origin metadata on every "
                        f"molecule; missing at step {step} {side_name} "
                        f"{molecule_index}"
                    )
                atoms = set(molecule)
                if atoms != origins.keys():
                    if allow_missing:
                        return False
                    missing = atoms - origins.keys()
                    extra = origins.keys() - atoms
                    raise ValueError(
                        "incomplete atom-origin metadata at step "
                        f"{step} {side_name} {molecule_index}: "
                        f"missing={sorted(missing)[:10]}, extra={sorted(extra)[:10]}"
                    )
                origin_tables.append(origins.items())

    map_to_origin = {}
    origin_to_map = {}
    for atom_map, origin in chain.from_iterable(origin_tables):
        previous_origin = map_to_origin.setdefault(atom_map, origin)
        if previous_origin != origin:
            raise ValueError(
                f"atom map {atom_map} refers to origins {previous_origin} and {origin}"
            )
        previous_map = origin_to_map.setdefault(origin, atom_map)
        if previous_map != atom_map:
            raise ValueError(
                f"atom origin {origin} appears under maps {previous_map} and {atom_map}"
            )
    return True


def _aligned_reactions(route):
    """Align each producer with the reactant occurrence its product supplies."""
    used = set()
    inherited = {}
    reactions = []
    highest = max(n for step in route for mol in step.reaction.molecules() for n in mol)
    fresh = count(highest + 1)
    for step in reversed(route.steps):
        reaction = step.reaction
        # The consumer has already assigned these particular atoms their route IDs.
        mapping = inherited.pop(id(step.product), {})
        identities = {}
        maps_by_molecule = []
        changed = False
        for molecule in (*reaction.products, *reaction.reactants, *reaction.reagents):
            local = {}
            for n, atom in molecule.atoms():
                identity = (n, atom.atomic_number, atom.isotope)
                if identity not in identities:
                    if molecule is step.product and n in mapping:
                        value = mapping[n]
                    elif n not in used:
                        value = n
                    else:
                        value = next(fresh)
                    identities[identity] = value
                    used.add(value)
                local[n] = identities[identity]
            changed |= any(n != v for n, v in local.items())
            maps_by_molecule.append(local)
        start = len(reaction.products)
        for mol, local in zip(reaction.reactants, maps_by_molecule[start:]):
            inherited[id(mol)] = local
        if changed:
            reaction = reaction.copy()
            for mol, local in zip(
                (*reaction.products, *reaction.reactants, *reaction.reagents),
                maps_by_molecule,
            ):
                mol.remap(local)
            reaction.flush_cache()
        reactions.append(reaction)
    return list(reversed(reactions))


def _fold_route(route, reactions, preserve_transient_bonds, include_reactions):
    producers = steps_by_product(route.steps)
    depths = [1] * len(route)
    for index in reversed(range(len(route))):
        for molecule in route.steps[index].reaction.reactants:
            producer = producers.get(id(molecule))
            if producer is not None:
                depths[producer] = depths[index] + 1
    preserve_stereo = any(
        has_stereo(m) for reaction in reactions for m in reaction.molecules()
    )
    stereo_steps = {}
    kept = {} if include_reactions else None
    bond_depths, atom_depths = {}, {}
    bond_steps, atom_steps = {}, {}
    atom_states, bond_states = {}, {}
    accum = None
    for index in reversed(range(len(reactions))):
        reaction = reactions[index]
        cgr = reaction.compose()
        step = index + 1
        if preserve_stereo:
            stereo_steps[str(step)] = snapshot(reaction, cgr)
        hydrogens = _record_deconvolution_labels(
            reaction, cgr, step, atom_states, bond_states
        )
        if kept is not None:
            kept[index] = (
                reaction.copy()
                if preserve_stereo
                else reaction_from_step_cgr(cgr, hydrogens)
            )
        _record_route_orders(
            cgr, depths[index], step, bond_depths, atom_depths, bond_steps, atom_steps
        )
        accum = (
            cgr
            if accum is None
            else _compose_cgrs(cgr, accum, preserve_transient_bonds)
        )

    _apply_route_orders(
        accum,
        bond_depths,
        atom_depths,
        bond_steps,
        atom_steps,
        atom_states,
        bond_states,
        preserve_transient_bonds,
    )
    graph = enable_route_cgr_container(accum)
    # Reconciliation can renumber atoms; use the aligned copy of the designated product.
    final_step = route.steps[-1]
    target = next(
        aligned
        for original, aligned in zip(
            final_step.reaction.products, reactions[-1].products
        )
        if original is final_step.product
    )
    for atom_num in target:
        graph.atom(atom_num).route_target_atom = True
    if stereo_steps:
        graph.route_stereo_steps = stereo_steps
    return graph, kept


def build_route_cgr(
    route: Route,
    preserve_transient_bonds: bool = True,
    *,
    include_reactions: bool = False,
    reconcile_atom_mapping: bool | None = None,
) -> RouteCGRBuildResult:
    """Compose a Route using the order of ``route.steps``.

    Step labels start at 1. Deconvolution returns the corresponding reactions
    at their zero-based route indices. Independent branches can therefore have
    a different step order from the original search. Route depth follows the
    producer-consumer links, with the final reaction at depth 1.

    Set ``reconcile_atom_mapping`` to True to reconcile maps, False to require
    verified atom origins, or None to select automatically.
    """
    from synplan.chem.reaction.routes.route import Route

    if not isinstance(route, Route):
        raise TypeError("build_route_cgr requires a Route")
    route_id = route.provenance.tree_node_id if route.provenance else None
    reactions = [step.reaction for step in route]
    stage = "route_cgr_native_composition"
    try:
        if reconcile_atom_mapping is not True:
            try:
                allow_missing = (
                    reconcile_atom_mapping is None
                    and route.atom_mapping_contract != ROUTE_ATOM_MAPPING_CONTRACT
                )
                if _validate_atom_origins(reactions, allow_missing=allow_missing):
                    result = _fold_route(
                        route, reactions, preserve_transient_bonds, include_reactions
                    )
                    return RouteCGRBuildResult(route_id, *result)
            except (ValueError, KeyError, IndexError) as error:
                if reconcile_atom_mapping is False:
                    raise
                logger.warning(
                    "Route %s: falling back to legacy reconciliation: %s",
                    route_id,
                    error,
                )
        stage = "route_cgr_composition"
        result = _fold_route(
            route,
            _aligned_reactions(route),
            preserve_transient_bonds,
            include_reactions,
        )
        return RouteCGRBuildResult(route_id, *result)
    except (ValueError, KeyError, IndexError) as error:
        return RouteCGRBuildResult(
            route_id,
            diagnostic=RouteDiagnostic(
                route_id, stage, str(error), type(error).__name__
            ),
        )


def compose_all_route_cgrs(
    routes_by_id: Mapping[int, Route],
    *,
    preserve_transient_bonds: bool = True,
    reconcile_atom_mapping: bool | None = None,
):
    """Compose routes under their original IDs. Failed routes have a None value."""
    result = {}
    for route_id, route in routes_by_id.items():
        built = build_route_cgr(
            route,
            preserve_transient_bonds,
            reconcile_atom_mapping=reconcile_atom_mapping,
        )
        if built.diagnostic:
            logger.warning("Route %s: %s", route_id, built.diagnostic.message)
        result[route_id] = built.cgr
    return result
