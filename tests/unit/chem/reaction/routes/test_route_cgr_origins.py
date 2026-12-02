"""Origin-verified direct RouteCGR composition."""

import pytest
from chython import smiles

from synplan.chem.reaction.reactor import ATOM_ORIGINS_META
from synplan.chem.reaction.routes.representation import (
    route_cgr,
    route_cgrs_equal,
    routes_dict_from_route_cgrs,
)
from synplan.chem.reaction.routes.representation.container import RouteCGRContainer
from synplan.chem.reaction.routes.representation.route_cgr import build_route_cgr
from synplan.chem.reaction.routes.route import Route


def _native_routes(*, collision: bool = False):
    chlorine_map = 2 if collision else 3
    bromine_map = 3 if collision else 4
    routes = {
        1: {
            0: smiles(f"[CH3:2][Br:{bromine_map}]>>[CH4:2]"),
            1: smiles(f"[CH3:1][Cl:{chlorine_map}]>>[CH4:1]"),
            2: smiles("[CH4:1].[CH4:2]>>[CH3:1][CH3:2]"),
        }
    }
    for reaction in routes[1].values():
        for molecule in (*reaction.reactants, *reaction.products):
            origins = {}
            for atom_map, atom in molecule.atoms():
                if collision and atom_map == 2 and atom.atomic_number == 17:
                    origins[atom_map] = 3
                else:
                    origins[atom_map] = atom_map
            molecule.meta[ATOM_ORIGINS_META] = origins
    return routes


def test_direct_fold_matches_legacy_and_deconvolves():
    routes = _native_routes()
    direct = build_route_cgr(
        Route.from_reactions(tuple(routes[1].values())),
        include_reactions=True,
        reconcile_atom_mapping=False,
    )
    legacy = build_route_cgr(
        Route.from_reactions(tuple(routes[1].values())),
        include_reactions=True,
        reconcile_atom_mapping=True,
    )

    assert direct.ok and legacy.ok
    assert route_cgrs_equal(direct.cgr, legacy.cgr)
    restored = routes_dict_from_route_cgrs({1: direct.cgr})[1]
    assert list(restored) == [0, 1, 2]


def test_direct_fold_rejects_same_element_or_element_agnostic_map_collision():
    routes = {
        1: {
            0: smiles("[CH3:2][CH3:4]>>[CH4:2]"),
            # This branch introduces a different carbon as map 2. Element-only
            # CGR checks cannot distinguish it from the map-2 carbon above.
            1: smiles("[CH3:1][CH3:2]>>[CH4:1]"),
            2: smiles("[CH4:1].[CH4:2]>>[CH3:1][CH3:2]"),
        }
    }
    for step, reaction in routes[1].items():
        for molecule in (*reaction.reactants, *reaction.products):
            origins = {atom_map: atom_map for atom_map in molecule}
            if step == 1 and molecule in reaction.reactants and 2 in set(molecule):
                origins[2] = 3
            molecule.meta[ATOM_ORIGINS_META] = origins
    result = build_route_cgr(
        Route.from_reactions(tuple(routes[1].values())), reconcile_atom_mapping=False
    )

    assert not result.ok
    assert result.diagnostic.exception_type == "ValueError"
    assert "atom map 2 refers to origins" in result.diagnostic.message


def test_strict_direct_fold_rejects_missing_origins():
    routes = _native_routes()
    routes[1][1].reactants[0].meta.pop(ATOM_ORIGINS_META)

    result = build_route_cgr(
        Route.from_reactions(tuple(routes[1].values())), reconcile_atom_mapping=False
    )

    assert not result.ok
    assert "requires atom-origin metadata" in result.diagnostic.message


def test_automatic_native_route_never_calls_legacy_reconciliation(monkeypatch):
    routes = _native_routes()

    def legacy_should_not_run(*args, **kwargs):
        raise AssertionError("native route entered legacy reconciliation")

    monkeypatch.setattr(
        "synplan.chem.reaction.routes.representation.route_cgr._aligned_reactions",
        legacy_should_not_run,
    )
    result = build_route_cgr(Route.from_reactions(tuple(routes[1].values())))

    assert result.ok
    assert isinstance(result.cgr, RouteCGRContainer)


def test_automatic_native_route_extracts_and_validates_once(monkeypatch):
    routes = _native_routes()
    calls = {"validate": 0}
    original_validate = route_cgr._validate_atom_origins

    def counted_validate(*args, **kwargs):
        calls["validate"] += 1
        return original_validate(*args, **kwargs)

    monkeypatch.setattr(route_cgr, "_validate_atom_origins", counted_validate)

    result = build_route_cgr(Route.from_reactions(tuple(routes[1].values())))

    assert result.ok
    assert calls == {"validate": 1}


def test_automatic_direct_failure_warns_and_falls_back_once(caplog):
    routes = _native_routes(collision=True)

    with caplog.at_level(
        "WARNING",
        logger="synplan.chem.reaction.routes.representation.route_cgr",
    ):
        result = build_route_cgr(Route.from_reactions(tuple(routes[1].values())))

    assert result.ok
    fallback_records = [
        record for record in caplog.records if "falling back" in record.message
    ]
    assert len(fallback_records) == 1


def test_depth_three_convergence_keeps_independent_carbons():
    def pathway(second_carbon):
        reactions = [
            smiles("[CH3:7][CH3:1]>>[CH4:1]"),
            smiles("[CH4:1].[CH3:5][I:6]>>[CH3:1][CH3:5]"),
            smiles(f"[CH3:{second_carbon}][NH2:2]>>[NH3:2]"),
            smiles("[CH3:1][CH3:5].[NH3:2]>>[CH3:1][CH2:5][NH2:2]"),
        ]
        return Route.from_reactions(reactions)

    legacy = pathway(7)
    before = [format(s.reaction, "m") for s in legacy]
    native = pathway(8)
    for step in native:
        for molecule in step.reaction.molecules():
            molecule.meta[ATOM_ORIGINS_META] = {n: n for n in molecule}
    direct = native.route_cgr(reconcile_atom_mapping=False)
    aligned = legacy.route_cgr(reconcile_atom_mapping=True)
    assert len(aligned) == len(direct) == 6
    assert route_cgrs_equal(direct, aligned)
    assert [str(r) for r in routes_dict_from_route_cgrs({1: direct})[1].values()] == [
        str(r) for r in routes_dict_from_route_cgrs({1: aligned})[1].values()
    ]
    assert [format(s.reaction, "m") for s in legacy] == before


def test_import_aligns_designated_second_product_before_linking():
    # The producer's atom 1 is unrelated to the consumer's carbon 1.
    doc = {
        "type": "mol",
        "smiles": "COC",
        "children": [
            {
                "type": "reaction",
                "smiles": "[CH3:1][OH:2].[CH3:3][Br:4]>>[CH3:1][O:2][CH3:3]",
                "children": [
                    {
                        "type": "mol",
                        "smiles": "CO",
                        "children": [
                            {
                                "type": "reaction",
                                "smiles": "[CH3:9][O:8][CH3:1]>>[CH4:1].[CH3:9][OH:8]",
                            }
                        ],
                    },
                    {"type": "mol", "smiles": "CBr", "in_stock": True},
                ],
            }
        ],
    }
    route = Route.from_json(doc)
    producer, consumer = route.steps
    assert producer.product is producer.reaction.products[1]
    assert producer.product is consumer.reaction.reactants[0]
    assert set(producer.product) == {1, 2}
    assert set(producer.reaction.products[0]).isdisjoint(producer.product)
    assert producer.reaction.reactants[0].has_bond(1, 2)
    assert build_route_cgr(route, reconcile_atom_mapping=True).ok


def test_marked_route_with_lost_metadata_falls_back_once(caplog):
    from dataclasses import replace

    from synplan.chem.reaction.reactor import ROUTE_ATOM_MAPPING_CONTRACT

    route = Route.from_reactions(tuple(_native_routes()[1].values()))
    route = replace(route, atom_mapping_contract=ROUTE_ATOM_MAPPING_CONTRACT)
    route.steps[0].reaction.reactants[0].meta.pop(ATOM_ORIGINS_META)
    assert not build_route_cgr(route, reconcile_atom_mapping=False).ok
    assert build_route_cgr(route).ok
    assert sum("falling back" in message for message in caplog.messages) == 1


def test_batch_keeps_failed_id_and_strict_diagnostic(caplog):
    from synplan.chem.reaction.routes.representation import compose_all_route_cgrs

    native = Route.from_reactions(tuple(_native_routes()[1].values()))
    imported = Route.from_json(native.to_json())
    results = compose_all_route_cgrs(
        {200: imported, 17: native}, reconcile_atom_mapping=False
    )
    assert list(results) == [200, 17]
    assert results[200] is None
    assert route_cgrs_equal(results[17], native.route_cgr())
    assert any("Route 200" in msg and "atom-origin" in msg for msg in caplog.messages)


def test_two_occurrences_of_one_intermediate_keep_their_own_feeders():
    route = Route.from_reactions(
        [
            smiles("[CH3:1][F:3]>>[CH4:1]"),
            smiles("[CH3:2][Cl:3]>>[CH4:2]"),
            smiles("[CH4:1].[CH4:2]>>[CH3:1][CH3:2]"),
        ]
    )
    restored = Route.from_json(route.to_json(reconcile_atom_mapping=True))
    left, right, coupling = restored.steps
    assert left.product is coupling.reaction.reactants[0]
    assert right.product is coupling.reaction.reactants[1]
    assert left.product == right.product and left.product is not right.product
    assert len(restored.route_cgr()) == 4


def test_csv_import_preserves_ids_and_local_correspondence(tmp_path):
    from synplan.chem.reaction.routes.io import read_routes_csv, write_routes_csv

    steps = {
        0: smiles("[CH3:9][O:8][CH3:1]>>[CH4:1].[CH3:9][OH:8]"),
        1: smiles("[CH3:1][OH:2].[CH3:3][Br:4]>>[CH3:1][O:2][CH3:3]"),
    }
    path = tmp_path / "routes.csv"
    write_routes_csv({37: steps}, path)
    routes = read_routes_csv(path, as_routes=True)
    assert list(routes) == [37]
    first, last = routes[37].steps
    assert first.product is last.reaction.reactants[0]
    assert set(first.product) == {1, 2}
    (byproduct,) = (mol for mol in first.reaction.products if mol is not first.product)
    assert set(first.product).isdisjoint(byproduct)
    assert len(routes[37].route_cgr()) == 5


def test_flat_route_with_indistinguishable_consumer_slots_reports_ambiguity():
    with pytest.raises(ValueError, match="Ambiguous consuming step"):
        Route.from_reactions(
            [
                smiles("[CH3:9][Cl:8]>>[CH4:9]"),
                smiles("[CH4:1].[CH4:2]>>[CH3:1][CH3:2]"),
            ]
        )
