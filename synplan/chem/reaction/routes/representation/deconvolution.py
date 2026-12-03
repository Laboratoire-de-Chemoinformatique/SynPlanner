"""Reconstruct route reaction dictionaries from native RouteCGR labels."""

from __future__ import annotations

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
            "Build it with route.route_cgr(preserve_transient_bonds=True)."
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


def _step_cgr(
    route_cgr: CGRContainer, step: int
) -> tuple[CGRContainer, dict[int, tuple[int | None, int | None]]]:
    atom_nums = [
        atom_num
        for atom_num, atom in route_cgr.atoms()
        if step in getattr(atom, "route_atom_step_states", {})
    ]
    if not atom_nums:
        raise ValueError(f"RouteCGR deconvolution labels have no atoms for step {step}")

    step_cgr = route_cgr.substructure(atom_nums)

    hydrogens = {}
    for atom_num in atom_nums:
        state = route_cgr.atom(atom_num).route_atom_step_states[step]
        _set_atom_state(step_cgr, atom_num, state[:4])
        # Historical states and atoms without hydrogen annotations have four fields.
        if len(state) == 6:
            hydrogens[atom_num] = (state[4], state[5])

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
    return step_cgr, hydrogens


def reaction_from_step_cgr(
    cgr: CGRContainer, hydrogens: dict[int, tuple[int | None, int | None]]
) -> ReactionContainer:
    """Decode a single step and restore known aromatic N hydrogens on each side."""
    reaction = ReactionContainer.from_cgr(cgr)
    if hydrogens:
        for side, molecules in enumerate((reaction.reactants, reaction.products)):
            for molecule in molecules:
                for atom_num, counts in hydrogens.items():
                    count = counts[side]
                    if count is not None and molecule.has_atom(atom_num):
                        # Chython exposes implicit_hydrogens as a read-only property.
                        molecule.atom(atom_num)._implicit_hydrogens = count
        reaction.flush_cache()
    return reaction


def reactions_from_route_cgr(route_cgr: CGRContainer) -> dict[int, ReactionContainer]:
    """Reconstruct mapped reaction steps from native RouteCGR labels."""
    from synplan.chem.reaction.routes.representation.stereo import restore

    snapshots = getattr(route_cgr, "route_stereo_steps", None)
    reactions = {}
    for step in _step_ids(route_cgr):
        cgr, hydrogens = _step_cgr(route_cgr, step)
        reactions[step - 1] = (
            restore(snapshots[str(step)], cgr)
            if snapshots is not None
            else reaction_from_step_cgr(cgr, hydrogens)
        )
    return reactions


def routes_dict_from_route_cgrs(
    route_cgrs: dict[int, CGRContainer],
) -> dict[int, dict[int, ReactionContainer]]:
    """Convert ``route_id -> RouteCGR`` into ``route_id -> step_id -> Reaction``."""

    return {
        int(route_id): reactions_from_route_cgr(route_cgr)
        for route_id, route_cgr in sorted(route_cgrs.items())
    }
