"""Use real UCT, stock checks and route export on deterministic search graphs."""

from types import SimpleNamespace

from chython import smiles

from synplan.chem.precursor import Precursor
from synplan.mcts.config import TreeConfig
from synplan.mcts.continuation import ContinuationIndex
from synplan.mcts.evaluation import EvaluationStrategy
from synplan.mcts.tree import Tree


class FixtureRule:
    def __init__(self, sizes):
        self.sizes = sizes

    def __call__(self, molecule):
        products = []
        numbers = iter(sorted(molecule))
        for size in self.sizes:
            fragment = smiles("C" * size)
            fragment.remap(dict(zip(fragment, numbers, strict=False)))
            products.append(fragment)
        yield SimpleNamespace(products=products, reactants=[molecule])


class FixturePolicy:
    def __init__(self, graph):
        self.by_size = {}
        self.rules = []
        for size, options in graph.items():
            choices = []
            for products in options:
                rule = FixtureRule(products)
                choices.append((1 / len(options), rule, len(self.rules)))
                self.rules.append(rule)
            self.by_size[size] = choices

    def predict_reaction_rules(self, precursor, reaction_rules):
        yield from self.by_size.get(len(precursor.molecule), ())


class FixedValue(EvaluationStrategy):
    def _evaluate_node(self, node, node_id, nodes):
        return 0.0


def fixture_tree(graph, *, pruning=True, stock=(4,), **config):
    policy = FixturePolicy(graph)
    options = dict(min_mol_size=0, max_depth=5, max_iterations=20, silent=True)
    options.update(config)
    return Tree(
        smiles("C" * next(iter(graph))),
        TreeConfig(enable_pruning=pruning, **options),
        policy.rules,
        {str(smiles("C" * n)) for n in stock},
        policy,
        FixedValue(),
    )


def path(tree, node_id):
    return tuple(
        len(tree.nodes[i].new_precursors[0].molecule)
        for i in tree.route_node_ids(node_id)
    )


DIAMOND = {14: [(13,), (12,)], 13: [(7,)], 12: [(7,)], 7: [(4,)]}


def test_diamond_reports_both_routes_during_donor_iteration():
    baseline = fixture_tree(DIAMOND, pruning=False).run()
    tree = fixture_tree(DIAMOND)
    iteration, node_ids = next(
        (i, ids) for i, (solved, ids) in enumerate(tree, 1) if solved
    )
    assert iteration == 4
    assert set(node_ids) == set(tree.winning_nodes)
    assert {path(tree, n) for n in node_ids} == {(14, 13, 7, 4), (14, 12, 7, 4)}
    assert [i for i, t in baseline.stats.routes_found_at] == [4, 5]
    assert [i for i, t in tree.stats.routes_found_at] == [4, 4]
    assert len(tree.routes()) == 2
    assert tree.stats.continuation_routes_found == 1
    replayed = next(n for n in node_ids if path(tree, n)[1] == 12)
    assert tree.nodes[tree.parents[replayed]].visit == 0
    assert tree.parents[replayed] not in tree.expanded_nodes
    tree.run()
    assert len(tree.nodes) == len(baseline.nodes)
    assert len(tree.winning_nodes) == 2


def test_shared_proof_can_solve_first_target_while_donor_owes_sibling():
    graph = {**DIAMOND, 13: [(7, 6)]}
    tree = fixture_tree(graph, stop_at_first=True).run()
    baseline = fixture_tree(graph, pruning=False, stop_at_first=True).run()
    assert [path(tree, n) for n in tree.winning_nodes] == [(14, 12, 7, 4)]
    assert tree.stats.first_solution_iteration < baseline.stats.first_solution_iteration
    assert any(
        [len(p.molecule) for p in n.precursors_to_expand] == [6]
        for n in tree.nodes.values()
    )


def test_new_occurrence_receives_preexisting_proof():
    tree = fixture_tree(DIAMOND)
    for node_id in (1, 2, 4):
        tree._expand_node(node_id)
        tree.expanded_nodes.add(node_id)
        tree._replay_continuations()
    assert len(tree.nodes) == 5
    tree._expand_node(3)
    tree.expanded_nodes.add(3)
    tree._replay_continuations()
    assert [path(tree, n) for n in tree.winning_nodes] == [(14, 12, 7, 4)]


def test_replay_filters_unrelated_outcomes_without_losing_them_at_expansion():
    # The higher-ranked 7 -> 6 is ungrounded. Only 7 -> 4 should replay.
    tree = fixture_tree({**DIAMOND, 7: [(6,), (4,)]})
    tree._expand_node(1)
    left, right = sorted(tree.children[1])
    tree._expand_node(left)
    tree._expand_node(right)
    (donor,) = tree.children[left]
    (receiver,) = tree.children[right]
    tree._expand_node(donor)
    tree._replay_continuations()
    (winner,) = tree.winning_nodes
    assert tree.children[receiver] == {winner}
    assert path(tree, winner)[-1] == 4

    tree._expand_node(receiver)
    assert winner in tree.children[receiver]
    assert sorted(path(tree, n)[-1] for n in tree.children[receiver]) == [4, 6]


def test_unpurchased_small_endpoints_do_not_publish_continuations():
    tree = fixture_tree(DIAMOND, stock=(), min_mol_size=4).run()
    assert len(tree.winning_nodes) == 2
    assert tree.stats.continuations_published == 0
    assert tree.stats.continuation_routes_found == 0


def test_sibling_work_consumes_receiver_depth_budget():
    graph = {**DIAMOND, 12: [(7, 5)], 5: [(4,)]}
    tree = fixture_tree(graph, max_depth=3).run()
    assert [path(tree, n) for n in tree.winning_nodes] == [(14, 13, 7, 4)]
    assert tree.stats.continuation_replay_rejections >= 1
    assert max(n.depth for n in tree.nodes.values()) == 3


def test_replay_preserves_distinct_receiver_atom_maps():
    # M has IDs 1..7 under A, and 6..12 under B. B owes a purchased fragment first.
    graph = {**DIAMOND, 12: [(5, 7)]}
    tree = fixture_tree(graph, stock=(4, 5)).run()
    assert tree.stats.continuation_routes_found == 1
    leaves = {path(tree, n)[1]: n for n in tree.winning_nodes}
    for branch, first_atom in ((13, 1), (12, 6)):
        step = tree.synthesis_route(leaves[branch])[0]
        assert sorted(step.products[0]) == list(range(first_atom, first_atom + 7))
        assert sorted(step.reactants[0]) == list(range(first_atom, first_atom + 4))


def test_receiver_retains_its_own_stereo_proposal_after_audit(monkeypatch):
    tree = fixture_tree(DIAMOND)
    original_audit = tree.audit_terminal_stereo

    def audit(node_id):
        original_audit(node_id)
        if path(tree, node_id)[1] == 12:
            node = tree.nodes[node_id]
            node.stereo_obligations = node.stereo_obligations.extend(
                [
                    {
                        "reason": "mapping_or_representation_unresolved",
                        "detail": "fixture",
                    }
                ]
            )

    monkeypatch.setattr(tree, "audit_terminal_stereo", audit)
    tree.run()
    assert [path(tree, n) for n in tree.winning_nodes] == [(14, 13, 7, 4)]
    assert [path(tree, n) for n in tree.proposal_nodes] == [(14, 12, 7, 4)]
    assert tree.stats.continuation_routes_found == 0


def test_replay_respects_node_budget_and_never_partially_closes_a_route():
    tree = fixture_tree(DIAMOND, max_tree_size=6).run()
    assert len(tree.nodes) <= 6
    assert all(tree.nodes[n].is_solved() for n in tree.winning_nodes)


def test_receiver_assigns_overlapping_outcome_to_its_first_admitted_rule():
    graph = {**DIAMOND, 7: [(4,), (4,)]}
    for pruning in (False, True):
        tree = fixture_tree(graph, pruning=pruning)
        policy = tree.expansion_function
        ordinary_predict = policy.predict_reaction_rules

        def predict(precursor, rules, ordinary_predict=ordinary_predict):
            choices = list(ordinary_predict(precursor, rules))
            if len(precursor) == 7 and len(precursor.prev_precursors[1]) == 12:
                choices.reverse()
            return iter(choices)

        policy.predict_reaction_rules = predict
        tree.run()
        leaves = {path(tree, n)[1]: tree.nodes[n] for n in tree.winning_nodes}
        assert leaves[13].rule_id == policy.by_size[7][0][2]
        assert leaves[12].rule_id == policy.by_size[7][1][2]
        assert leaves[13].policy_rank == leaves[12].policy_rank == 1
        assert len(tree.winning_nodes) == 2


def test_both_occurrences_of_an_identical_precursor_are_resolved():
    tree = fixture_tree({14: [(7, 7)], 7: [(4,)]}).run()
    assert len(tree.routes()) == 1
    assert [
        len(r.reactants[0]) for r in tree.synthesis_route(tree.winning_nodes[0])
    ] == [4, 4, 7]
    reactions = tree.synthesis_route(tree.winning_nodes[0])
    assert set(reactions[0].products[0]).isdisjoint(reactions[1].products[0])
    assert len(tree.route_node_ids(tree.winning_nodes[0])) == 4


def test_shorter_and_ancestry_compatible_proofs_notify_existing_receivers_again():
    index = ContinuationIndex(5, lambda: False)

    def precursor(size):
        return Precursor(smiles("C" * size))

    def observe(size, product, *, stock=False):
        parent = SimpleNamespace(curr_precursor=precursor(size), next_precursor=())
        inputs = (precursor(product),)
        child = SimpleNamespace(
            stereo_obligations=(),
            new_precursors=inputs,
            rma_applications=None,
            precursors_to_expand=() if stock else inputs,
        )
        index.observe(
            parent, child, SimpleNamespace(rule_source="policy", rule_id=product)
        )

    head = precursor(10)
    head.prev_precursors = [head, precursor(6)]
    receiver = SimpleNamespace(
        curr_precursor=head, depth=2, next_precursor=(), is_terminal=lambda: False
    )
    index.register(1, receiver)
    # 10 -> 8 -> 6 -> stock is blocked by the receiving lineage.
    observe(10, 8)
    observe(8, 6)
    observe(6, 4, stock=True)
    receiver_id, outcome = index.pop()
    assert receiver_id == 1
    assert not index.fits(receiver, outcome, node_id=1)
    # 10 -> 8 -> 7 -> stock has the same length and a different valid lineage.
    observe(8, 7)
    observe(7, 4, stock=True)
    assert index.pop() == (1, outcome)
    assert index.fits(receiver, outcome, node_id=1)
    receiver.depth = 3
    assert not index.fits(receiver, outcome, node_id=1)
    # A shorter subproof must improve the *already published* 10 -> 8 edge.
    observe(8, 4, stock=True)
    assert index.pop() == (1, outcome)
    assert index.fits(receiver, outcome, node_id=1)


def test_grounding_stores_each_reaction_once_with_many_independent_or_choices():
    index = ContinuationIndex(8, lambda: False)

    def atom_chain(n):
        return Precursor(smiles("C" * n))

    def observe(head, inputs, rule, *, stock):
        parent = SimpleNamespace(curr_precursor=head, next_precursor=())
        child = SimpleNamespace(
            stereo_obligations=(),
            new_precursors=inputs,
            rma_applications=None,
            precursors_to_expand=() if stock else inputs,
        )
        return index.observe(
            parent, child, SimpleNamespace(rule_source="policy", rule_id=rule)
        )

    root = atom_chain(45)
    parts = tuple(atom_chain(n) for n in range(31, 38))
    for n, part in enumerate(parts):
        for i in range(4):
            leaf = atom_chain(1 + 4 * n + i)
            assert observe(part, (leaf,), i, stock=True) == 1
    # 4**7 possible combined witnesses share one grounded AND reaction.
    assert observe(root, parts, 42, stock=False) == 1
    assert len(index.costs) == 29
    (outcome,) = index.choices[str(root.molecule)]
    assert index.costs[outcome] == 8
    receiver = SimpleNamespace(curr_precursor=root, depth=0, next_precursor=())
    assert index.fits(receiver, outcome, node_id=1)


def test_fifo_jobs_carry_over_between_selections_without_starving_late_receivers():
    prefixes = range(26, 51)
    graph = {
        51: [(n,) for n in prefixes],
        **{n: [(25,)] for n in prefixes},
        25: [(20,)],
    }
    tree = fixture_tree(graph, stock=(20,))
    tree._expand_node(1)
    receiving = []
    for node_id in sorted(tree.children[1]):
        tree._expand_node(node_id)
        (receiver,) = tree.children[node_id]
        receiving.append(receiver)
    tree._expand_node(receiving[0])
    before = 0
    per_service = []
    while tree._continuations.pending:
        tree._replay_continuations()
        count = tree.stats.continuation_replay_attempts
        per_service.append(count - before)
        before = count
    assert per_service == [10, 10, 4]
    assert [tree.parents[n] for n in tree.winning_nodes] == receiving[1:]
