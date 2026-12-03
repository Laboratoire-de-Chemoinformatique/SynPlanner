import pickle

import pytest
from chython import smiles
from chython.containers import ReactionContainer
from chython.containers.bonds import DynamicBond

from synplan.chem.reaction.reactor import ATOM_ORIGINS_META
from synplan.chem.reaction.routes.io import (
    read_routes_json,
)
from synplan.chem.reaction.routes.representation import (
    build_route_cgr,
    compose_all_route_cgrs,
    compose_sb_cgr,
    reactions_from_route_cgr,
    routes_dict_from_route_cgrs,
)
from synplan.chem.reaction.routes.representation.container import RouteCGRContainer
from synplan.chem.reaction.routes.representation.state import RouteDynamicBond
from synplan.chem.reaction.routes.route import Route, Step


@pytest.fixture(scope="module")
def imported_route():
    return read_routes_json(
        "tests/data/clustering/routes_mol_complex.json", as_routes=True
    )[0]


def test_route_cgr_build_and_deconvolution(imported_route):
    result = build_route_cgr(imported_route, include_reactions=True)
    assert result.ok
    assert isinstance(result.cgr, RouteCGRContainer)
    restored = routes_dict_from_route_cgrs({38: result.cgr})[38]
    assert (
        set(restored) == set(result.reactions_dict) == set(range(len(imported_route)))
    )
    assert all(isinstance(r, ReactionContainer) for r in restored.values())
    assert len(compose_sb_cgr(result.cgr)) < len(result.cgr)


@pytest.mark.parametrize(
    "reconcile_atom_mapping", [True, False], ids=["reconciled", "direct"]
)
def test_from_routecgr_keeps_target_bearing_products_and_all_reactants(
    reconcile_atom_mapping,
):
    left = smiles("[CH2:4]=[CH2:5].[BrH:1]>>[CH3:4][CH2:5][Br:1]")
    right = smiles("[CH3:6][Cl:3].[NH3:7]>>[CH3:6][NH2:7].[ClH:3]")
    target = smiles("[CH3:4][CH2:5][NH:7][CH3:6]")
    coupling = ReactionContainer(
        [left.products[0], right.products[0]], [smiles("[BrH:1]"), target]
    )
    route = Route(
        (
            Step(left, left.products[0]),
            Step(right, right.products[0]),
            Step(coupling, target),
        )
    )
    if not reconcile_atom_mapping:
        for step in route:
            for molecule in step.reaction.molecules():
                molecule.meta[ATOM_ORIGINS_META] = {n: n for n in molecule}

    cgr = route.route_cgr(reconcile_atom_mapping=reconcile_atom_mapping)
    rebuilt = Route.from_routecgr(cgr)
    assert format(rebuilt.target, "m") == format(target, "m")
    first, second, final = rebuilt.steps
    for original, recovered in zip(route, rebuilt, strict=True):
        assert sorted(format(m, "m") for m in recovered.reaction.reactants) == sorted(
            format(m, "m") for m in original.reaction.reactants
        )
        assert recovered.reaction.products == (recovered.product,)
        assert format(recovered.product, "m") == format(original.product, "m")
    assert any(first.product is m for m in final.reaction.reactants)
    assert any(second.product is m for m in final.reaction.reactants)

    # The raw reaction decoder still exposes the full product sides.
    raw = reactions_from_route_cgr(cgr)
    assert any(set(m) == {3} for m in raw[1].products)
    assert any(set(m) == {1} for m in raw[2].products)


def test_from_routecgr_rebuilds_disconnected_salt_target():
    target = smiles("[CH3:4][NH3+:5].[Cl-:12]")
    reaction = ReactionContainer(
        [smiles("[CH3:4][NH2:5]"), smiles("[ClH:12]")], [target]
    )
    cgr = Route((Step(reaction, target),)).route_cgr()

    assert len(reactions_from_route_cgr(cgr)[0].products) == 2
    rebuilt = Route.from_routecgr(cgr)
    assert rebuilt.steps[-1].reaction.products == (rebuilt.target,)
    assert format(rebuilt.target, "m") == format(target, "m")


def test_from_routecgr_reads_unambiguous_legacy_graphs():
    single = Route.from_reactions([smiles("[CH2:4]=[CH2:5]>>[CH3:4][CH3:5]")])
    multiple = Route.from_reactions([smiles("[CH3:4][Br:1]>>[CH4:4].[BrH:1]")])
    single_cgr, multiple_cgr = single.route_cgr(), multiple.route_cgr()
    for cgr in (single_cgr, multiple_cgr):
        for _, atom in cgr.atoms():
            if hasattr(atom, "route_target_atom"):
                del atom.route_target_atom

    assert format(Route.from_routecgr(single_cgr).target, "m") == format(
        single.target, "m"
    )
    with pytest.raises(ValueError, match="target"):
        Route.from_routecgr(multiple_cgr)


def test_from_routecgr_target_survives_copy_remap_and_pickle():
    reaction = smiles("[CH3:4][Br:1]>>[BrH:1].[CH4:4]")
    route = Route((Step(reaction, reaction.products[1]),))
    cgr = route.route_cgr()
    remapped = cgr.copy()
    remapped.remap({1: 11, 4: 14})
    rebuilt = Route.from_routecgr(pickle.loads(pickle.dumps(remapped)))
    assert format(rebuilt.target, "m") == "[CH4:14]"
    assert format(Route.from_routecgr(cgr).target, "m") == "[CH4:4]"


def test_compose_route_cgr_preserves_formed_then_broken_bond():
    """Preserved transient bonds are marked as DynamicBond(None, None)."""
    routes = {
        1: {
            0: smiles("[CH3:1].[CH3:2][Cl:3]>>[CH3:1][CH3:2].[ClH:3]"),
            1: smiles("[CH3:1][CH3:2]>>[CH4:1]"),
        }
    }

    default_cgr = Route.from_reactions(tuple(routes[1].values())).route_cgr(
        preserve_transient_bonds=False
    )
    transient_cgr = Route.from_reactions(tuple(routes[1].values())).route_cgr(
        preserve_transient_bonds=True
    )

    assert isinstance(default_cgr, RouteCGRContainer)
    assert isinstance(transient_cgr, RouteCGRContainer)
    assert default_cgr.get_bond(1, 2) is None
    assert transient_cgr.connected_components == [{1, 2, 3}]
    assert str(compose_sb_cgr(transient_cgr)) == str(compose_sb_cgr(default_cgr))

    bond = transient_cgr.bond(1, 2)
    assert isinstance(bond, DynamicBond)
    assert bond.order is None
    assert bond.p_order is None
    assert bond.route_order == 1
    assert bond.route_step_order == {1, 2}
    assert transient_cgr.atom(1).route_order == {1, 2}
    assert transient_cgr.atom(2).route_order == {1, 2}
    assert transient_cgr.atom(1).route_step_order == {1, 2}
    assert transient_cgr.atom(2).route_step_order == {1, 2}

    batch_cgr = compose_all_route_cgrs(
        {1: Route.from_reactions(tuple(routes[1].values()))},
        preserve_transient_bonds=True,
    )[1]
    assert isinstance(batch_cgr, RouteCGRContainer)
    batch_bond = batch_cgr.bond(1, 2)
    assert batch_bond.order is None
    assert batch_bond.p_order is None


def test_compose_route_cgr_preserves_transient_bonds_by_default():
    routes = {
        1: {
            0: smiles("[CH3:1].[CH3:2][Cl:3]>>[CH3:1][CH3:2].[ClH:3]"),
            1: smiles("[CH3:1][CH3:2]>>[CH4:1]"),
        }
    }

    route_cgr = Route.from_reactions(tuple(routes[1].values())).route_cgr()

    assert isinstance(route_cgr, RouteCGRContainer)
    bond = route_cgr.bond(1, 2)
    assert bond.order is None
    assert bond.p_order is None


@pytest.mark.parametrize(
    "reconcile_atom_mapping", [True, False], ids=["reconciled", "direct"]
)
def test_convergent_route_cgr_numbers_reactions_in_route_step_order(
    reconcile_atom_mapping,
):
    left = smiles("[CH4:1].[CH3:2][Cl:10]>>[CH3:1][CH3:2].[ClH:10]")
    right = smiles("[CH4:3].[CH3:4][Br:11]>>[CH3:3][CH3:4].[BrH:11]")
    coupling = smiles("[CH3:1][CH3:2].[CH3:3][CH3:4]>>[CH3:1][CH2:2][CH2:3][CH3:4]")

    # Supply the right preparation first. The coupling consumes the left branch first.
    route = Route.from_reactions([right, left, coupling])
    expected = [format(step.reaction, "m") for step in route.steps]
    assert expected == [format(reaction, "m") for reaction in (left, right, coupling)]
    if not reconcile_atom_mapping:
        for step in route.steps:
            for molecule in step.reaction.molecules():
                molecule.meta[ATOM_ORIGINS_META] = {n: n for n in molecule}

    route_cgr = route.route_cgr(reconcile_atom_mapping=reconcile_atom_mapping)
    restored = reactions_from_route_cgr(route_cgr)
    assert {i: format(r, "m") for i, r in restored.items()} == dict(enumerate(expected))

    assert route_cgr.bond(2, 3).route_order == 1
    assert route_cgr.bond(1, 2).route_order == 2
    assert route_cgr.bond(3, 4).route_order == 2
    assert route_cgr.bond(2, 3).route_step_order == {3}
    assert route_cgr.bond(1, 2).route_step_order == {1}
    assert route_cgr.bond(3, 4).route_step_order == {2}
    assert route_cgr.atom(2).route_order == {1, 2}
    assert route_cgr.atom(3).route_order == {1, 2}
    assert route_cgr.atom(2).route_step_order == {1, 3}
    assert route_cgr.atom(3).route_step_order == {2, 3}


def test_compose_route_cgr_route_order_covers_all_final_dynamic_bonds():
    routes = {
        1: {
            0: smiles("[CH3:1].[CH3:2][Cl:10]>>[CH3:1][CH3:2].[ClH:10]"),
            1: smiles("[CH3:1][CH3:2].[CH3:3][Cl:11]>>[CH3:1][CH2:2][CH3:3].[ClH:11]"),
        }
    }

    route_cgr = Route.from_reactions(tuple(routes[1].values())).route_cgr()

    dynamic_bonds = [
        (atom1, atom2, bond)
        for atom1, atom2, bond in route_cgr.bonds()
        if bond.order != bond.p_order
    ]
    assert dynamic_bonds
    assert any(bond.order is None for _, _, bond in dynamic_bonds)
    assert all(isinstance(bond, RouteDynamicBond) for _, _, bond in dynamic_bonds)
    assert all(bond.route_order is not None for _, _, bond in dynamic_bonds)
    assert all(bond.route_step_order for _, _, bond in dynamic_bonds)


def test_compose_sb_cgr_syncs_copied_atom_state_after_charge_reduction():
    routes = {
        1: {
            0: smiles("[NH3+:1][CH3:2]>>[NH2:1][CH3:2]"),
        }
    }

    route_cgr = Route.from_reactions(tuple(routes[1].values())).route_cgr()
    sb_cgr = compose_sb_cgr(route_cgr)

    for atom_num, atom in sb_cgr.atoms():
        assert atom.charge == sb_cgr._charges[atom_num]
        assert atom.p_charge == sb_cgr._p_charges[atom_num]
        assert atom.is_radical == sb_cgr._radicals[atom_num]
        assert atom.p_is_radical == sb_cgr._p_radicals[atom_num]
    assert sb_cgr.atom(1).charge == 0
    assert "+" not in str(sb_cgr)


def test_compose_sb_cgr_preserves_product_side_charge_delta():
    routes = {
        1: {
            0: smiles("[NH2:1][CH3:2]>>[NH3+:1][CH3:2]"),
        }
    }

    route_cgr = Route.from_reactions(tuple(routes[1].values())).route_cgr()
    sb_cgr = compose_sb_cgr(route_cgr)

    assert sb_cgr._charges[1] == 0
    assert sb_cgr._p_charges[1] == 1
    assert sb_cgr.atom(1).charge == 0
    assert sb_cgr.atom(1).p_charge == 1
    assert ">+" in str(sb_cgr)


def test_compose_sb_cgr_preserves_unchanged_charged_atoms_with_charge_delta():
    routes = {
        1: {
            0: smiles("[O-:1][CH2:2][NH2:3]>>[O-:1][CH2:2][NH3+:3]"),
        }
    }

    route_cgr = Route.from_reactions(tuple(routes[1].values())).route_cgr()
    sb_cgr = compose_sb_cgr(route_cgr)

    assert sb_cgr._charges[1] == -1
    assert sb_cgr._p_charges[1] == -1
    assert sb_cgr.atom(1).charge == -1
    assert sb_cgr.atom(1).p_charge == -1
    assert sb_cgr._charges[3] == 0
    assert sb_cgr._p_charges[3] == 1
    assert "O0>-" not in str(sb_cgr)


def _reaction_atom_maps(reaction):
    return {
        "reactants": sorted(sorted(molecule) for molecule in reaction.reactants),
        "products": sorted(sorted(molecule) for molecule in reaction.products),
    }


def test_route_cgr_has_native_deconvolution_labels_without_payload_attributes():
    routes = {
        1: {
            0: smiles("[CH3:1].[CH3:2][Cl:3]>>[CH3:1][CH3:2].[ClH:3]"),
        }
    }

    route_cgr = Route.from_reactions(tuple(routes[1].values())).route_cgr()

    assert not hasattr(route_cgr, "route_reconstruction_schema")
    assert not hasattr(route_cgr, "route_reaction_smiles")
    assert not hasattr(route_cgr, "route_reaction_metadata")
    assert not hasattr(route_cgr, "route_json")
    assert any(
        getattr(atom, "route_atom_step_states", None)
        for atom in (atom for _, atom in route_cgr.atoms())
    )
    assert any(
        getattr(bond, "route_bond_step_states", None)
        for _, _, bond in route_cgr.bonds()
    )


def test_single_step_route_cgr_deconvolves_to_mapped_reaction():
    reaction = smiles("[CH3:1].[CH3:2][Cl:3]>>[CH3:1][CH3:2].[ClH:3]")
    routes = {1: {0: reaction}}

    route_cgr = Route.from_reactions(tuple(routes[1].values())).route_cgr()
    restored = routes_dict_from_route_cgrs({1: route_cgr})

    expected = ReactionContainer.from_cgr(reaction.compose())
    assert set(restored[1]) == {0}
    assert _reaction_atom_maps(restored[1][0]) == _reaction_atom_maps(expected)


def test_raw_deconvolution_preserves_aromatic_n_hydrogens_per_side_and_step():
    chloropyrazole = "[nH:1]1[n:2][c:3]([Cl:6])[cH:4][cH:5]1"
    intermediate = "[n:1]1[nH:2][cH:3][cH:4][cH:5]1"
    target = "[nH:1]1[n:2][cH:3][cH:4][cH:5]1"
    route = Route.from_reactions(
        [
            smiles(f"{chloropyrazole}>>{intermediate}"),
            smiles(f"{intermediate}>>{target}"),
        ]
    )
    result = build_route_cgr(route, include_reactions=True)
    assert result.ok
    cgr = result.cgr
    assert len(cgr.atom(3).route_atom_step_states[1]) == 4  # aromatic carbon
    restored = reactions_from_route_cgr(cgr)
    for step, reaction in restored.items():
        assert format(result.reactions_dict[step], "m") == format(reaction, "m")

    def nitrogen_hydrogens(side):
        ring = next(mol for mol in side if mol.has_atom(1))
        return ring.atom(1).implicit_hydrogens, ring.atom(2).implicit_hydrogens

    assert nitrogen_hydrogens(restored[0].reactants) == (1, 0)
    assert nitrogen_hydrogens(restored[0].products) == (0, 1)
    assert nitrogen_hydrogens(restored[1].reactants) == (0, 1)
    assert nitrogen_hydrogens(restored[1].products) == (1, 0)
    assert any(format(m, "m") == "[ClH:6]" for m in restored[0].products)

    rebuilt = Route.from_routecgr(cgr)
    assert len(rebuilt.steps[0].reaction.products) == 1
    assert nitrogen_hydrogens([rebuilt.target]) == (1, 0)


def test_raw_deconvolution_reads_legacy_four_field_atom_states():
    reaction = smiles(
        "[nH:1]1[n:2][cH:3][cH:4][cH:5]1>>[n:1]1[nH:2][cH:3][cH:4][cH:5]1"
    )
    route_cgr = Route.from_reactions([reaction]).route_cgr()
    for _, atom in route_cgr.atoms():
        atom.route_atom_step_states[1] = atom.route_atom_step_states[1][:4]

    restored = reactions_from_route_cgr(route_cgr)[0]
    legacy = ReactionContainer.from_cgr(reaction.compose())
    assert format(restored, "m") == format(legacy, "m")


def test_multi_step_route_cgr_deconvolves_composed_reaction_atom_maps(
    imported_route,
):
    composed = build_route_cgr(
        imported_route,
        preserve_transient_bonds=True,
        include_reactions=True,
    )

    restored_routes = routes_dict_from_route_cgrs({38: composed.cgr})

    assert set(restored_routes[38]) == set(composed.reactions_dict)
    assert all(
        _reaction_atom_maps(composed.reactions_dict[step_id])
        == _reaction_atom_maps(restored_routes[38][step_id])
        for step_id in composed.reactions_dict
    )


def test_transient_route_cgr_deconvolves_formed_then_broken_bond():
    routes = {
        1: {
            0: smiles("[CH3:1].[CH3:2][Cl:3]>>[CH3:1][CH3:2].[ClH:3]"),
            1: smiles("[CH3:1][CH3:2]>>[CH4:1]"),
        }
    }

    composed = build_route_cgr(
        Route.from_reactions(tuple(routes[1].values())),
        preserve_transient_bonds=True,
        include_reactions=True,
    )
    restored_routes = routes_dict_from_route_cgrs({1: composed.cgr})

    assert set(restored_routes[1]) == {0, 1}
    assert all(
        _reaction_atom_maps(composed.reactions_dict[step_id])
        == _reaction_atom_maps(restored_routes[1][step_id])
        for step_id in composed.reactions_dict
    )


def test_convergent_route_cgr_deconvolution_preserves_chronological_steps():
    routes = {
        1: {
            0: smiles("[CH3:1].[CH3:2][Cl:10]>>[CH3:1][CH3:2].[ClH:10]"),
            1: smiles("[CH3:3].[CH3:4][Cl:11]>>[CH3:3][CH3:4].[ClH:11]"),
            2: smiles(
                "[CH3:1][CH3:2].[CH3:3][CH3:4]>>[CH3:1][CH2:2][CH2:3][CH3:4].[ClH:12]"
            ),
        }
    }

    composed = build_route_cgr(
        Route.from_reactions(tuple(routes[1].values())), include_reactions=True
    )
    restored_routes = routes_dict_from_route_cgrs({1: composed.cgr})

    assert list(restored_routes[1]) == [0, 1, 2]
    assert all(
        _reaction_atom_maps(composed.reactions_dict[step_id])
        == _reaction_atom_maps(restored_routes[1][step_id])
        for step_id in composed.reactions_dict
    )
