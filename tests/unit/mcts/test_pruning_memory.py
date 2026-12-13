"""Memory limits and lifetime of the live pruning data."""

import pytest
from test_continuation_reuse import DIAMOND, fixture_tree

from synplan.mcts.config import TreeConfig
from synplan.mcts.outcome_cache import RuleOutcomeCache


def test_budget_round_trip_and_nonnegative():
    config = TreeConfig(rule_outcome_cache_budget_mb=8)
    assert TreeConfig.from_dict(config.to_dict()).rule_outcome_cache_budget_mb == 8
    with pytest.raises(ValueError):
        TreeConfig(rule_outcome_cache_budget_mb=-1)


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
