"""Memory limits and lifetime of the live pruning data."""

import csv
import json
import pickle
from weakref import ref

import pytest
from chython import smiles
from test_continuation_reuse import DIAMOND, FixedValue, FixturePolicy, fixture_tree

from synplan.chem.stereo import has_stereo_groups, stereo_requirements
from synplan.mcts import search
from synplan.mcts.config import TreeConfig
from synplan.mcts.outcome_cache import RuleOutcomeCache, copy_molecule
from synplan.mcts.record import read_search_record, write_search_record
from synplan.mcts.tree import Tree


def test_budget_round_trip_and_nonnegative():
    config = TreeConfig(rule_outcome_cache_budget_mb=8)
    assert TreeConfig.from_dict(config.to_dict()).rule_outcome_cache_budget_mb == 8
    with pytest.raises(ValueError):
        TreeConfig(rule_outcome_cache_budget_mb=-1)


@pytest.mark.parametrize(
    "text",
    ["C[C@@H](F)Cl", "C/C=C/C(=O)O", "CC=[C@]=CC", "C[C@H](O)[C@H](N)C(=O)O |&1:1,3|"],
)
def test_compaction_preserves_mapped_stereo_and_key(text):
    molecule = smiles(text)
    molecule.remap({1: 41})
    molecule.atom(41).xy = (-1.25, 2.5)
    molecule.meta["rule_key"] = "policy:17"
    key = RuleOutcomeCache.molecule_key(molecule)
    assert key is not None
    expected = format(molecule, "m")
    compact = copy_molecule(molecule)
    assert compact.meta == molecule.meta
    assert format(compact, "m") == expected
    assert stereo_requirements(compact) == stereo_requirements(molecule)
    assert has_stereo_groups(compact) == has_stereo_groups(molecule)
    assert RuleOutcomeCache.molecule_key(compact) == key
    restored = pickle.loads(pickle.dumps(key))
    assert {key: 1}[restored] == 1
    compact.atom(41).xy.x = 2.5
    assert molecule.atom(41).xy.x == -1.25


def test_zero_budget_retains_replay_when_paused_and_resumed(monkeypatch):
    def unexpected(*args):
        pytest.fail("A disabled cache should not prepare a substrate key")

    monkeypatch.setattr(RuleOutcomeCache, "molecule_key", unexpected)
    tree = fixture_tree(DIAMOND, rule_outcome_cache_budget_mb=0, max_iterations=3)
    tree.run()
    assert tree.curr_iteration == 3
    assert tree._outcome_cache.peak_bytes == 0
    assert tree._continuations is not None
    tree.config.max_iterations = 4
    tree.run()
    assert len(tree.winning_nodes) == 2
    assert tree.stats.continuation_routes_found == 1
    assert [i for i, _ in tree.stats.routes_found_at] == [4, 4]
    assert tree.stats.rule_outcome_cache_hits == 0
    assert tree.stats.tree_rule_applications > 0


def test_nodes_share_their_rule_key_with_their_own_precursors():
    tree = fixture_tree(DIAMOND).run()
    assert tree.stats.continuation_routes_found == 1
    for node_id in tree.winning_nodes:
        node = tree.nodes[node_id]
        assert node.rule_key == f"{node.rule_source}:{node.rule_id}"
        for precursor in node.new_precursors:
            assert precursor.molecule.meta["rule_key"] is node.rule_key


def test_leaf_children_are_mutable_independent_and_addressable():
    tree = fixture_tree(DIAMOND)
    tree._expand_node(1)
    tree.newickify()
    tree.to_stats_dict()
    for children in (tree.children, tree.redundant_children):
        assert set(children) == set(tree.nodes)
        assert children[2] == children[3] == set()
        children[2].add(47)
        assert children.get(2) == {47}
        assert children[3] == set()
        with pytest.raises(KeyError):
            children[400]


def test_finalization_drops_only_search_state(tmp_path):
    tree = fixture_tree(DIAMOND).run()
    before = [route.to_json() for route in tree.routes()]
    outcomes, index = ref(tree._outcome_cache), ref(tree._continuations)
    counters = tree._outcome_cache.statistics()
    tree._release_pruning()
    assert outcomes() is index() is None
    assert tree.to_stats_dict()["rule_outcome_cache"] == counters
    assert [route.to_json() for route in tree.routes()] == before
    restored = read_search_record(write_search_record(tree, tmp_path / "tree.json.gz"))
    assert [route.to_json() for route in restored.routes()] == before


@pytest.mark.parametrize("fail_first", [False, True])
def test_multiple_cli_targets_release_pruning_before_export(
    tmp_path, monkeypatch, fail_first
):
    policy = FixturePolicy({8: [(4,)], 9: [(5,)]})
    stock = {str(smiles("CCCC")), str(smiles("CCCCC"))}
    monkeypatch.setattr(search, "load_building_blocks", lambda *a, **k: stock)
    monkeypatch.setattr(search, "load_reaction_rules", lambda *a, **k: policy.rules)
    monkeypatch.setattr(search, "load_policy_function", lambda *a, **k: policy)
    monkeypatch.setattr(
        search, "load_evaluation_function", lambda *a, **k: FixedValue()
    )
    monkeypatch.setattr(search, "routes_report_html", lambda *a, **k: None)
    indices = []
    original = Tree.run

    def observe(tree):
        assert all(obj() is None for obj in indices)
        indices.extend([ref(tree._continuations), ref(tree._outcome_cache)])
        if fail_first and len(indices) == 2:
            next(iter(tree))
            raise RuntimeError("interrupted target")
        return original(tree)

    monkeypatch.setattr(Tree, "run", observe)
    original_extract = search.extract_routes

    def extract(tree):
        assert all(obj() is None for obj in indices)
        return original_extract(tree)

    monkeypatch.setattr(search, "extract_routes", extract)
    targets = tmp_path / "two.smi"
    targets.write_text("CCCCCCCC\nCCCCCCCCC\n")
    output = tmp_path / "results"
    search.run_search(
        targets_path=str(targets),
        search_config=dict(enable_pruning=True, max_iterations=3, min_mol_size=0),
        policy_config=None,
        evaluation_config=None,
        reaction_rules_path="unused",
        building_blocks_path="unused",
        results_root=str(output),
        export_routes=True,
    )
    assert len(indices) == 4 and all(obj() is None for obj in indices)
    with (output / "tree_search_stats.csv").open() as stream:
        counts = [row["num_routes"] for row in csv.DictReader(stream)]
        assert counts == (["1"] if fail_first else ["1", "1"])
    assert len(json.loads((output / "extracted_routes.json").read_text())) == 2
