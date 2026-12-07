"""Plain route export reads steps directly. Reconciled export uses the route fold."""

from chython import smiles

from synplan.chem.reaction.routes.route import Route


def test_plain_export_never_calls_composition(monkeypatch):
    reaction = smiles("[CH3:1][Br:3]>>[CH4:1]")
    route = Route.from_reactions([reaction])

    def unexpected(*args, **kwargs):
        raise AssertionError("plain export composed a RouteCGR")

    monkeypatch.setattr(
        "synplan.chem.reaction.routes.route.build_route_cgr", unexpected
    )
    assert format(route.reactions_dict[0], "m") == format(reaction, "m")
    assert route.to_json()["children"][0]["type"] == "reaction"


def test_reconciled_export_keeps_verbatim_steps_available():
    reaction = smiles("[CH3:1][Br:3]>>[CH4:1]")
    route = Route.from_reactions([reaction])
    before = route.to_json()
    aligned = route.to_json(reconcile_atom_mapping=True)
    assert Route.from_json(aligned).target == route.target
    assert before["children"][0]["smiles"] != aligned["children"][0]["smiles"]
    assert route.to_json() == before
