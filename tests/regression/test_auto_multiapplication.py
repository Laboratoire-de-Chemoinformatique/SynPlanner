"""Site selection, search boundaries and application counts for automatic RMA."""

import json
import pickle

import pytest
from chython import smiles, synthon_smiles
from pydantic import ValidationError

from synplan.chem.mapping import BoundedQuery, MappingBudgetExceeded
from synplan.chem.reaction import CanonicalRetroReactor, Reaction, apply_reaction_rule
from synplan.chem.reaction.routes.io.json import make_json
from synplan.chem.reaction.routes.representation.deconvolution import (
    reactions_from_route_cgr,
)
from synplan.chem.reaction.routes.representation.route_cgr import build_route_cgr
from synplan.chem.reaction.routes.route import Route, Step
from synplan.chem.reaction.routes.stereo_io import read_stereo_route
from synplan.chem.utils import mol_from_smiles
from synplan.mcts.config import TreeConfig
from synplan.mcts.evaluation import RandomEvaluationStrategy
from synplan.mcts.record import read_search_record, write_search_record
from synplan.mcts.tree import Tree

A = "[C:1](-[O:2]-[Si:6](-[C:5])(-[C:7])-[C:8])(=[C:3])-[C:4]>>[C:5]-[Si:6](-[C:7])(-[C:8])-[Cl:9].[C:1](=[O:2])(-[C:3])-[C:4]"
B = "[C:1](=[O:2])(-[C:3]-[C:12]-[C:10](=[O:9])-[C:11])-[C:4]>>[C:5]-[Si:6](-[C:7])(-[C:8])-[O:9]-[C:10](-[C:11])=[C:12].[C:13]-[Si:14](-[C:15])(-[C:16])-[O:2]-[C:1](-[C:4])=[C:3]"
BA = "[C:1](=[O:2])(-[C:3]-[C:7]-[C:5](=[O:6])-[C:8])-[C:4]>>[C:5](=[O:6])(-[C:7])-[C:8].[C:1](=[O:2])(-[C:3])-[C:4]"
C = "[C:1]-[c:2]:1:[c:3]:[c:4]:[c:5](-[C:6]):[o:7]:1>>[C:1]-[C:2](-[C:3]-[C:4]-[C:5](-[C:6])=[O:7])=[O:8]"
D = ">>".join(reversed(C.split(">>")))
E = "[C:1]-[c:2]:1:[c:4]:[c:5]:[c:6](-[C:8]):[n:9]:1>>[C:1]-[C:2](=[O:3])-[C:4]-[C:5]-[C:6](=[O:7])-[C:8].[N:9]"
M = "C1=C2C(C3NC(C(C4NC(=CC=4)C(C)(C)C(N2)=C1)(C)C)=CC=3)(C)C"


def linear(rings=3, *, opened=False):
    motif = "C(=O)CCC(=O)" if opened else "c1ccc(o1)"
    return mol_from_smiles(
        "CC(=O)C(C)(C)" + (motif + "C(C)(C)") * rings + "C(C)=O", clean2d=False
    )


def reactor(smarts):
    return CanonicalRetroReactor.from_smarts(smarts, automorphism_filter=False)


def auto(molecule, smarts=C, limit=5, budget=100_000, diagnostics=None):
    return list(
        apply_reaction_rule(
            molecule,
            reactor(smarts),
            multirule="auto",
            with_counts=True,
            top_reactions_num=limit,
            max_mapping_work=budget,
            diagnostics=[] if diagnostics is None else diagnostics,
        )
    )


def outcome_keys(outcomes):
    return {tuple(sorted(map(str, products))) for products, _ in outcomes}


def tree_for(
    target,
    mode,
    *,
    priority=True,
    direction="retro",
    rules=(C,),
    stock_size=3,
    pruning=False,
):
    class Policy:
        def predict_reaction_rules(self, precursor, reaction_rules):
            if not priority:
                yield 1.0, reaction_rules[0], 0

    return Tree(
        target,
        TreeConfig(
            priority_rule_multiapplication=mode,
            use_priority=priority,
            min_mol_size=0,
            silent=True,
            direction=direction,
            enable_pruning=pruning,
        ),
        [reactor(C)],
        {str(linear(stock_size, opened=True))},
        Policy(),
        RandomEvaluationStrategy(),
        priority_rules={"custom": [reactor(rule) for rule in rules]}
        if priority
        else None,
    )


def test_config_roundtrip(tmp_path):
    assert TreeConfig().priority_rule_multiapplication is False
    for mode in (False, True, "auto"):
        config = TreeConfig(priority_rule_multiapplication=mode)
        path = tmp_path / "tree.yaml"
        config.to_yaml(path)
        assert TreeConfig.from_yaml(path).priority_rule_multiapplication == mode
    with pytest.raises(ValidationError):
        TreeConfig(priority_rule_multiapplication="sometimes")


@pytest.mark.parametrize("mode", [False, True, "auto"])
def test_application_counts_are_opt_in(mode):
    target, rule = linear(), reactor(C)
    products = list(apply_reaction_rule(target, rule, multirule=mode))
    counted = list(apply_reaction_rule(target, rule, multirule=mode, with_counts=True))
    assert products and all(isinstance(group, list) for group in products)
    assert products == [group for group, _ in counted]
    assert [n for _, n in counted if n is not None] == ([3] if mode == "auto" else [])


@pytest.mark.parametrize(("mode", "count"), [(False, 2), (True, 5), ("auto", 3)])
def test_priority_modes_and_policy_isolation(mode, count):
    for priority in (True, False):
        tree = tree_for(linear(), mode, priority=priority)
        tree._expand_node(1)
        assert len(tree.children[1]) == (count if priority else 2)
        assert sum(
            bool(tree.nodes[i].rma_applications) for i in tree.children[1]
        ) == int(priority and mode == "auto")


@pytest.mark.parametrize("mode", [False, "auto"])
def test_priority_opening_rejects_labelled_synthons(mode):
    target = synthon_smiles("[CH3_nuc]c1ccc(CCc2ccc(C)o2)o1")
    tree = tree_for(target, mode)
    with pytest.raises(TypeError, match="labelled synthon"):
        tree._expand_node(1)
    assert not tree.children[1]


def test_forward_direction_never_enables_auto():
    tree = tree_for(linear(), "auto", direction="forward")
    tree._expand_node(1)
    assert len(tree.children[1]) == 2


@pytest.mark.parametrize(("rings", "count"), [(1, 1), (2, 2), (3, 3), (4, 3), (5, 4)])
def test_original_sites_before_structural_dedup(rings, count):
    target = linear(rings)
    rule = reactor(C)
    assert (
        len(list(rule._patterns[0].get_mapping(target, automorphism_filter=False)))
        == 2 * rings
    )
    results = auto(target)
    assert len(results) == count
    assert outcome_keys(results) == {
        *((str(p[0]),) for p in apply_reaction_rule(target, rule)),
        (str(linear(rings, opened=True)),),
    }
    if rings == 1:
        assert results[0][1] is None
        return
    (product,), applications = results[-1]
    assert applications == rings
    added = set(product) - set(target)
    assert len(added) == rings
    assert all(product.atom(i).atomic_number == 8 for i in added)
    assert all(not h for _, h in results[:-1])


@pytest.mark.parametrize("smarts", [B, BA])
def test_skeletal_cuts_remain_separate(smarts):
    opened = linear(opened=True)
    original = {n for n, atom in opened.atoms() if atom.atomic_number == 6}
    cuts = auto(opened, smarts)
    assert all(h is None for _, h in cuts)
    assert {
        tuple(sorted(len(original.intersection(mol)) for mol in products))
        for products, _ in cuts
    } == {(7, 21), (14, 14)}


@pytest.mark.parametrize(
    ("rule", "substrate"),
    [
        (A, "C=C(O[Si](C)(C)C)C(C)(C)C(=C)O[Si](C)(C)C"),
        (D, str(linear(opened=True))),
        (E, M),
    ],
)
def test_other_priority_rules_keep_single_site_outcomes(rule, substrate):
    target = mol_from_smiles(substrate, clean2d=False)
    singles = list(apply_reaction_rule(target, reactor(rule)))
    assert singles and auto(target, rule) == [(products, None) for products in singles]


def test_cyclic_ba_can_cut_backbone_without_splitting():
    opened = mol_from_smiles(M, clean2d=False)
    for opening in range(3):
        products, applications = auto(opened, E)[0]
        assert applications is None and len(products) == 2
        opened = max(products, key=len)
        if opening == 0:
            cuts = auto(opened, BA)
            assert cuts and all(len(ps) == 1 and h is None for ps, h in cuts)
    assert len(opened.sssr) == 1


@pytest.mark.parametrize("limit", [1, 2, 5])
def test_orientation_and_atom_numbering_do_not_change_chemistry(monkeypatch, limit):
    target = linear()
    expected = outcome_keys(auto(target, limit=limit))
    mapping = {n: 100 - n for n in target}
    target.remap(mapping)
    assert outcome_keys(auto(target, limit=limit)) == expected
    original = BoundedQuery.get_mapping

    def backwards(*args, **kwargs):
        yield from reversed(list(original(*args, **kwargs)))

    monkeypatch.setattr(BoundedQuery, "get_mapping", backwards)
    assert outcome_keys(auto(target, limit=limit)) == expected


def test_repeated_aliphatic_opening_and_overlapping_centers():
    rule = "[C:1]1-[CH2:2]-[O:3]-1>>[C:1]-[C:2]-[O:3]"
    independent = auto(smiles("C1OC1C2OC2"), rule)
    assert independent[-1][1] == 2
    # Both openings at the spiro atom would edit the same carbon.
    overlap = auto(smiles("C1OC12CO2"), rule)
    assert overlap and all(h is None for _, h in overlap)


def test_new_site_requires_a_later_search_step():
    rule = "[C:4](-[OH:5])-[C:1]1-[C:2]-[O:3]-1>>[C:4](-[O:5])-[C:1]-[C:2]-[O:3]"
    target = smiles("OCC1OC1C2OC2")
    # Opening the first epoxide supplies the OH needed by the second.
    (((first,), applications),) = auto(target, rule)
    assert applications is None and len(first.sssr) == 1
    (((last,), applications),) = auto(first, rule)
    assert applications is None and not last.sssr
    assert (
        len(
            list(
                apply_reaction_rule(target, reactor(rule), multirule=True, rm_dup=True)
            )
        )
        == 2
    )


def test_charge_change_at_shared_context_prevents_grouping():
    rule = "[N:4]-[C:2]1-[C:3]-[O:1]-1>>[N+:4]-[C:2]-[C:3]-[O:1]"
    results = auto(smiles("CN(C1CO1)C2CO2"), rule)
    assert results and all(h is None for _, h in results)


@pytest.mark.parametrize("filter_matches", [True, False])
def test_ambiguous_regioisomers_are_never_combined(filter_matches):
    target = smiles("O1CC1CC2CO2")
    rule = CanonicalRetroReactor.from_smarts(
        "[O:1]1-[C:2]-[C:3]-1>>[O:1]-[C:2]-[C:3]-[Cl:4]",
        automorphism_filter=filter_matches,
    )
    expected = list(apply_reaction_rule(target, rule))
    actual = list(apply_reaction_rule(target, rule, multirule="auto", with_counts=True))
    assert expected and actual == [(ps, None) for ps in expected]


def test_incomplete_validation_suppresses_grouped_result(monkeypatch, caplog):
    original = BoundedQuery.get_mapping

    def fail_on_replay(*args, **kwargs):
        if kwargs.get("searching_scope"):
            raise MappingBudgetExceeded("validation")
        yield from original(*args, **kwargs)

    monkeypatch.setattr(BoundedQuery, "get_mapping", fail_on_replay)
    diagnostics = []
    outcomes = auto(linear(), diagnostics=diagnostics)
    assert len(outcomes) == 2 and all(h is None for _, h in outcomes)
    assert diagnostics == [
        {"reason": "mapping_budget_exceeded", "detail": "validation"}
    ]

    # A caller can stop after the first valid single.
    next(apply_reaction_rule(linear(), reactor(C), multirule="auto"))
    assert "Incomplete rule application: validation" in caplog.text

    tree = tree_for(linear(), "auto")
    tree._expand_node(1)
    assert tree.stats.stereo_incomplete_assessments == 1
    assert len(tree.stereo_diagnostics) == 1
    assert tree.stereo_diagnostics[0]["reason"] == "mapping_budget_exceeded"


def test_budget_interruption_keeps_discovered_singles(monkeypatch):
    diagnostics = []
    assert not auto(linear(), budget=1, diagnostics=diagnostics)
    assert diagnostics[0]["reason"] == "mapping_budget_exceeded"
    original = BoundedQuery.get_mapping

    def interrupted(*args, **kwargs):
        yield next(original(*args, **kwargs))
        raise MappingBudgetExceeded("partial")

    monkeypatch.setattr(BoundedQuery, "get_mapping", interrupted)
    observed = auto(linear(), diagnostics=diagnostics)
    assert len(observed) == 1 and observed[0][1] is None
    assert diagnostics[-1]["detail"] == "partial"


def test_small_cap_keeps_a_single_and_reserves_one_grouped_slot():
    singles = auto(linear(), limit=1)
    assert len(singles) == 1 and singles[0][1] is None
    limited = auto(linear(), limit=2)
    assert len(limited) == 2 and limited[0][1] is None
    assert limited[1][1] == 3


def test_stereo_fallback_preserves_normal_outcomes():
    target = smiles("C[C@H](F)C1OC1C2OC2")
    rule = "[C:1]1-[CH2:2]-[O:3]-1>>[C:1]-[C:2]-[O:3]"
    singles = list(apply_reaction_rule(target, reactor(rule)))
    assert singles and auto(target, rule) == [(p, None) for p in singles]


def assert_count(reaction, count=3):
    assert "rma" not in reaction.meta
    assert reaction.meta["rma_applications"] == count
    # Each opening breaks one ring bond in retro, hence forms one in synthesis.
    assert sum(b.order is None for _, _, b in reaction.compose().bonds()) == count


def test_grouped_step_count_survives_route_roundtrip_and_remap():
    tree = tree_for(linear(), "auto")
    tree._expand_node(1)
    winner = next(i for i in tree.children[1] if tree.nodes[i].rma_applications)
    route = Route.from_tree(tree, winner)
    assert len(route.steps) == 1
    assert_count(route.steps[0].reaction)
    for reconcile in (False, True):
        saved = json.loads(json.dumps(route.to_json(reconcile_atom_mapping=reconcile)))
        assert_count(Route.from_json(saved).steps[0].reaction)
    graph = route.route_cgr()
    assert not hasattr(graph, "route_stereo_steps")
    assert graph.route_rma_steps == {0: 3}
    shifted = graph.remap({n: n + 100 for n in graph}, copy=True)
    recovered = reactions_from_route_cgr(shifted)[0]
    assert min(recovered.products[0]) > 100
    assert_count(recovered)
    assert_count(route.steps[0].reaction)


def test_grouped_step_reconstructs_when_a_furan_is_reopened():
    middle = linear(2)
    outcomes = auto(middle)
    (opened,), applications = outcomes[-1]
    (reopened,), _ = outcomes[0]
    grouped = Reaction([opened], [middle], meta={"rma_applications": applications})
    later = Reaction([middle], [reopened])
    route = Route(steps=(Step(grouped, middle), Step(later, reopened)))
    restored = reactions_from_route_cgr(route.route_cgr())
    assert_count(restored[0], count=2)
    assert restored[1].products[0] == reopened

    reduced = route.route_cgr(preserve_transient_bonds=False)
    assert len(list(reduced.bonds())) < len(list(route.route_cgr().bonds()))


def test_reconciled_grouped_export_preserves_pyrrole_hydrogen():
    target = mol_from_smiles("Cc1ccc(CCc2ccc(Cc3ccc[nH]3)o2)o1", clean2d=False)
    (opened,), applications = auto(target)[-1]
    step = Step(
        Reaction([opened], [target], meta={"rma_applications": applications}), target
    )
    data = Route(steps=(step,)).to_json(reconcile_atom_mapping=True)
    restored = Route.from_json(data)
    assert restored.target == target
    assert_count(restored.steps[0].reaction, count=2)


def test_remapping_mixed_route_keeps_rma_out_of_stereo_snapshots():
    middle = linear(2)
    (opened,), applications = auto(middle)[-1]
    grouped = Reaction([opened], [middle], meta={"rma_applications": applications})
    chiral = smiles("[CH3:140][C@H:141]([F:142])[OH:143]")
    product = smiles("[CH3:140][C@@H:141]([F:142])[OH:143]")
    reaction = Reaction([middle, chiral], [product])
    graph = build_route_cgr({0: {0: grouped, 1: reaction}}, 0).cgr
    shifted = graph.copy()
    shifted.remap({n: n + 200 for n in graph})
    restored = reactions_from_route_cgr(shifted)
    assert_count(restored[0], count=2)
    assert restored[1].products[0] == product
    assert shifted.route_rma_steps == {0: 2}
    assert all(
        "rma_applications" not in entry["metadata"]
        for entry in shifted.route_stereo_steps.values()
    )
    assert_count(reactions_from_route_cgr(graph)[0], count=2)


def test_grouped_count_survives_mapped_reader_and_pickle():
    target = linear()
    target.remap({n: n + 500 for n in target})
    tree = tree_for(target, "auto")
    tree._expand_node(1)
    winner = next(i for i in tree.children[1] if tree.nodes[i].rma_applications)
    route = Route.from_tree(tree, winner)
    data = route.to_json()
    mapped, _ = read_stereo_route(data)
    for restored in (Route.from_json(data), mapped, pickle.loads(pickle.dumps(route))):
        assert_count(restored.steps[0].reaction)
        assert "rma" not in restored.to_json()["children"][0]["meta"]
        assert restored.route_cgr().route_rma_steps == {0: 3}


def test_grouped_step_reconciles_reused_oxygen_id():
    # A later step uses one of the local oxygen IDs for chlorine.
    middle = linear(2)
    (opened,), applications = auto(middle)[-1]
    chlorine = min(set(opened) - set(middle))
    target = middle.copy()
    target.add_atom("Cl", n=chlorine)
    methyl = next(n for n, a in middle.atoms() if a.implicit_hydrogens == 3)
    target.add_bond(methyl, chlorine, 1)
    target.fix_structure()
    route = Route(
        steps=(
            Step(
                Reaction([opened], [middle], meta={"rma_applications": applications}),
                middle,
            ),
            Step(Reaction([middle, smiles(f"[ClH:{chlorine}]")], [target]), target),
        )
    )
    restored = Route.from_json(route.to_json(reconcile_atom_mapping=True))
    assert_count(restored.steps[0].reaction, count=2)
    assert_count(route.steps[0].reaction, count=2)


@pytest.mark.parametrize("pruning", [False, True])
def test_two_symmetric_grouped_branches_keep_separate_maps(pruning, tmp_path):
    # Open the middle ring of L5, cut it 3+3, then open both remaining
    # rings in each half. Force a sibling O to own the would-be next O ID.
    target = linear(5)
    target.remap({28: 35, 35: 28, 29: 43, 43: 29})
    tree = tree_for(target, "auto", rules=(C, BA), stock_size=2, pruning=pruning)
    tree._expand_node(1)
    tree.expanded_nodes.add(1)
    arm = "c1ccc(o1)C(C)(C)" * 2
    middle = mol_from_smiles(
        "CC(=O)C(C)(C)" + arm + "C(=O)CCC(=O)C(C)(C)" + arm + "C(C)=O", clean2d=False
    )
    single = next(
        i
        for i in tree.children[1]
        if tree.nodes[i].new_precursors[0].molecule == middle
    )
    tree._expand_node(single)
    tree.expanded_nodes.add(single)
    node = next(
        i for i in tree.children[single] if len(tree.nodes[i].new_precursors) == 2
    )
    for arm_index in range(2):
        if pruning and arm_index == 1:
            tree._replay_continuations()
        else:
            tree._expand_node(node)
            tree.expanded_nodes.add(node)
        node = next(i for i in tree.children[node] if tree.nodes[i].rma_applications)
    if pruning:
        assert node in tree.winning_nodes
    route = Route.from_tree(tree, node)
    assert route.solved
    if pruning:
        restored = read_search_record(
            write_search_record(tree, tmp_path / "tree.json.gz")
        )
        restored_route = Route.from_tree(restored, node)
        assert restored_route.to_json() == route.to_json()
    sidecar = make_json({node: route.reactions_dict}, tree=tree)[node]
    for data in (route.to_json(), route.to_json(reconcile_atom_mapping=True), sidecar):
        restored = Route.from_json(data)
        groups = [s for s in restored.steps if "rma_applications" in s.reaction.meta]
        assert len(groups) == len({s.origin.tree_node_id for s in groups}) == 2
        left, right = (s.reaction.reactants[0] for s in groups)
        assert left == right and set(left).isdisjoint(right)
        for step in groups:
            assert_count(step.reaction, count=2)
