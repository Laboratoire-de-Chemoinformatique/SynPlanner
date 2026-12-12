"""Reconstruct route reaction dictionaries from native RouteCGR labels."""

from __future__ import annotations

from copy import deepcopy

from chython.containers import CGRContainer, ReactionContainer

from synplan.chem.reaction.routes.representation.state import (
    RouteDynamicBond,
    bond_key,
)


def _step_ids(route_cgr: CGRContainer) -> list[int]:
    steps = set()
    for _, atom in route_cgr.atoms():
        steps.update(getattr(atom, "route_atom_step_states", {}))
    for _, _, bond in route_cgr.bonds():
        steps.update(getattr(bond, "route_bond_step_states", {}))
    if not steps:
        raise ValueError(
            "RouteCGR does not carry native deconvolution labels. "
            "Build it with compose_route_cgr(..., preserve_transient_bonds=True)."
        )
    return sorted(int(step) for step in steps)


def _set_atom_state(
    cgr: CGRContainer, atom_num: int, state: tuple[int, int, bool, bool]
) -> None:
    charge, p_charge, is_radical, p_is_radical = state
    atom = cgr.atom(atom_num)
    atom._charge = charge
    atom._p_charge = p_charge
    atom._is_radical = is_radical
    atom._p_is_radical = p_is_radical
    cgr._charges[atom_num] = charge
    cgr._p_charges[atom_num] = p_charge
    cgr._radicals[atom_num] = is_radical
    cgr._p_radicals[atom_num] = p_is_radical


def _step_cgr(route_cgr: CGRContainer, step: int) -> CGRContainer:
    atom_nums = [
        atom_num
        for atom_num, atom in route_cgr.atoms()
        if step in getattr(atom, "route_atom_step_states", {})
    ]
    if not atom_nums:
        raise ValueError(f"RouteCGR deconvolution labels have no atoms for step {step}")

    step_cgr = route_cgr.substructure(atom_nums)

    for atom_num in atom_nums:
        state = route_cgr.atom(atom_num).route_atom_step_states[step]
        _set_atom_state(step_cgr, atom_num, state)

    step_bonds = {}
    for atom1, atom2, bond in route_cgr.bonds():
        states = getattr(bond, "route_bond_step_states", {})
        if step in states:
            step_bonds[bond_key(atom1, atom2)] = states[step]

    for atom1, atom2, _ in list(step_cgr.bonds()):
        if bond_key(atom1, atom2) not in step_bonds:
            step_cgr.delete_bond(atom1, atom2)

    for atom1, atom2 in sorted(step_bonds):
        order, p_order = step_bonds[(atom1, atom2)]
        if order is None and p_order is None:
            continue
        step_cgr.set_bond(atom1, atom2, RouteDynamicBond(order, p_order))

    step_cgr.flush_cache()
    return step_cgr


def _source_reactions(route_cgr: CGRContainer) -> dict[int, ReactionContainer]:
    """Reconstruct mapped reaction steps from native RouteCGR labels."""
    from synplan.chem.reaction.routes.representation.stereo import restore

    snapshots = getattr(route_cgr, "route_stereo_steps", None)
    reactions = {}
    for step in _step_ids(route_cgr):
        cgr = _step_cgr(route_cgr, step)
        reactions[step - 1] = (
            restore(snapshots[str(step)], cgr)
            if snapshots is not None
            else ReactionContainer.from_cgr(cgr)
        )
    return reactions


def reactions_from_route_cgr(route_cgr: CGRContainer) -> dict[int, ReactionContainer]:
    """Recover native steps and their mapped site histories."""
    reactions = _source_reactions(route_cgr)
    for step, history in getattr(route_cgr, "route_rma_steps", {}).items():
        # A projection may have discarded a transient bond. Do not attach
        # site edits to a step that no longer contains those bonds.
        for site in history["sites"]:
            for edits in site.values():
                for a, b, *_ in edits:
                    bond = route_cgr.get_bond(a, b)
                    if step + 1 not in getattr(bond, "route_bond_step_states", {}):
                        raise ValueError(f"Missing RMA bond {a}-{b} in step {step}")
        reactions[step].meta["rma"] = deepcopy(history)
    return reactions


def routes_dict_from_route_cgrs(
    route_cgrs: dict[int, CGRContainer],
) -> dict[int, dict[int, ReactionContainer]]:
    """Convert ``route_id -> RouteCGR`` into ``route_id -> step_id -> Reaction``."""

    return {
        int(route_id): reactions_from_route_cgr(route_cgr)
        for route_id, route_cgr in sorted(route_cgrs.items())
    }
