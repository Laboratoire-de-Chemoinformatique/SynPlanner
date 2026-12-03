from __future__ import annotations

import csv
import json

import pytest
from chython import smiles

from synplan.chem.reaction.routes.clustering.subclustering import (
    post_process_subcluster,
)
from synplan.chem.reaction.routes.contracts import (
    RouteExportError,
)
from synplan.chem.reaction.routes.io import (
    build_route_trees,
    make_dict,
    make_json,
    read_routes_csv,
    write_routes_csv,
    write_routes_json,
)
from synplan.chem.reaction.routes.representation import (
    build_route_cgr,
)
from synplan.chem.reaction.routes.representation.state import bond_key
from synplan.chem.reaction.routes.route import Route


def _routes():
    return {1: {0: smiles("[CH3:1].[CH3:2][Cl:3]>>[CH3:1][CH3:2].[ClH:3]")}}


def test_build_route_cgr_exposes_typed_result_and_legacy_adapter():
    result = build_route_cgr(
        Route.from_reactions(tuple(_routes()[1].values())), include_reactions=True
    )

    assert result.ok
    assert result.cgr is not None
    assert result.reactions_dict is not None
    assert result.as_legacy_dict(include_reactions=True)["cgr"] == result.cgr
    assert Route.from_reactions(tuple(_routes()[1].values())).route_cgr() == result.cgr


@pytest.mark.parametrize("old_input", [object(), _routes()])
def test_builder_requires_a_detached_route(old_input):
    with pytest.raises(TypeError, match="requires a Route"):
        build_route_cgr(old_input)


def test_route_tree_diagnostics_and_strict_mode(monkeypatch, tmp_path):
    import synplan.chem.reaction.routes.io.json as route_io

    monkeypatch.setattr(route_io, "_make_json_v1", lambda *args, **kwargs: {})
    routes = _routes()

    result = build_route_trees(routes)
    assert result.routes == {}
    assert result.diagnostics[0].route_id == 1

    output = tmp_path / "routes.json"
    with pytest.raises(RouteExportError):
        write_routes_json(routes, output, strict=True)
    assert not output.exists()


def test_route_json_and_csv_preserve_reaction_metadata(tmp_path):
    reaction = _routes()[1][0]
    reaction.meta["source"] = "unit-test"
    routes = {1: {0: reaction}}

    route_tree = make_json(routes)
    reaction_node = route_tree[1]["children"][0]
    assert reaction_node["meta"] == {"source": "unit-test"}
    restored = make_dict(route_tree)
    assert restored[1][0].meta["source"] == "unit-test"

    csv_path = tmp_path / "routes.csv"
    write_routes_csv(routes, csv_path)
    with csv_path.open(newline="") as file:
        row = next(csv.DictReader(file))
    assert json.loads(row["meta"]) == {"source": "unit-test"}
    assert read_routes_csv(csv_path)[1][0].meta["source"] == "unit-test"


def test_route_csv_preserves_legacy_non_json_metadata(tmp_path):
    csv_path = tmp_path / "legacy.csv"
    csv_path.write_text(
        'route_id,step_id,smiles,meta\n1,0,"[CH3:1]>>[CH4:1]",legacy-note\n'
    )

    reaction = read_routes_csv(csv_path)[1][0]
    assert reaction.meta["legacy_csv_meta"] == "legacy-note"


def test_bond_key_is_order_independent_and_shared():
    assert bond_key(7, 3) == (3, 7)
    assert bond_key(3, 7) == (3, 7)


def test_post_process_subcluster_does_not_mutate_completed_mapping():
    subgroup = {"post_processed": True, "routes_data": {}}

    result = post_process_subcluster(subgroup)

    assert result == subgroup
    assert result is not subgroup


def test_route_composition_does_not_hide_coding_errors(monkeypatch):
    def broken(*args, **kwargs):
        raise AttributeError("broken implementation")

    monkeypatch.setattr(
        "synplan.chem.reaction.routes.representation.route_cgr._fold_route", broken
    )
    with pytest.raises(AttributeError, match="broken implementation"):
        build_route_cgr(Route.from_reactions(tuple(_routes()[1].values())))
