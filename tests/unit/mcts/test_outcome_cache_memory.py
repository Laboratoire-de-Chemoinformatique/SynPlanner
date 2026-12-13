"""Budgeted outcomes preserve native enumeration, ownership and diagnostics."""

import pytest
from chython import smiles
from chython.reactor import Reactor

from synplan.mcts import outcome_cache
from synplan.mcts.outcome_cache import OwnedProducts, RuleOutcomeCache


def rule():
    return Reactor.from_smarts("[C:1]>>[C:1]")


def run(cache, substrate, reactor, function, **kwargs):
    return cache.apply(
        substrate,
        reactor,
        top_reactions_num=5,
        multirule=False,
        rm_dup=False,
        max_mapping_work=100_000,
        diagnostics=[],
        apply_rule=function,
        **kwargs,
    )


def empty(*args, **kwargs):
    return iter(())


def test_lru_reserves_room_for_staging_and_keeps_most_recent_entry():
    target = smiles("C")
    rules = [rule() for _ in range(10)]
    probe = RuleOutcomeCache(budget_mb=None)
    list(run(probe, target, rules[0], empty))
    size = probe.current_bytes
    cache = RuleOutcomeCache(budget_mb=8 * size / 1024**2)
    for item in rules[:8]:
        list(run(cache, target, item, empty))
    assert cache.current_bytes == cache.peak_bytes == cache.budget_bytes
    list(run(cache, target, rules[0], empty))
    list(run(cache, target, rules[8], empty))
    list(run(cache, target, rules[0], empty))
    assert cache.hits == 2 and cache.evictions == 1
    list(run(cache, target, rules[1], empty))
    assert cache.evictions == 2
    assert cache.peak_staged_bytes == size and cache.staged_bytes == 0
    assert cache.peak_bytes == cache.budget_bytes


def test_abandon_oversized_snapshot_before_copying_continue_native_stream(monkeypatch):
    graphs = [smiles("C"), smiles("CC"), smiles("CCC")]
    graphs[1].meta["audit"] = {"source": [b"x" * 10_000]}
    copies = []
    original = outcome_cache._copy_products

    def counted(products, *args):
        copies.append(len(products[0]))
        return original(products, *args)

    def products(*args, **kwargs):
        for i, graph in enumerate(graphs):
            yield [graph], i + 1

    monkeypatch.setattr(outcome_cache, "_copy_products", counted)
    cache, target, reactor = RuleOutcomeCache(budget_mb=32 / 1024), smiles("C"), rule()
    for _ in range(2):
        stream = run(cache, target, reactor, products)
        first, count = next(stream)
        assert count == 1 and first[0] is graphs[0] and cache.staged_bytes > 0
        second, count = next(stream)
        assert count == 2 and second[0] is graphs[1] and cache.staged_bytes == 0
        assert list(stream) == [([graphs[2]], 3)]
    assert copies == [1, 1]
    assert (
        cache.current_bytes == 0 and cache.peak_staged_bytes <= cache.budget_bytes // 8
    )
    assert (cache.oversized, cache.bypasses, cache.reactor_calls) == (2, 2, 2)
    assert cache.hits == cache.incomplete == 0


def test_zero_budget_bypasses_keys_and_snapshots(monkeypatch):
    def unexpected(*args):
        pytest.fail("disabled cache attempted to prepare a key or a private copy")

    monkeypatch.setattr(RuleOutcomeCache, "molecule_key", unexpected)
    monkeypatch.setattr(outcome_cache, "_copy_products", unexpected)
    target = smiles("C")

    def one(*args, **kwargs):
        yield [target], None

    cache = RuleOutcomeCache(budget_mb=0)
    assert list(run(cache, target, rule(), one)) == [([target], None)]
    assert (cache.bypasses, cache.misses, cache.peak_bytes) == (1, 0, 0)


def test_hit_is_owned_and_interleaved_abandoned_miss_releases_its_stage():
    cache, target, reactor = RuleOutcomeCache(), smiles("C"), rule()
    target.meta["rule_key"] = ["initial"]

    def one(*args, **kwargs):
        yield [target], None

    first = run(cache, target, reactor, one)
    assert type(next(first)[0]) is list
    held = cache.staged_bytes
    list(run(cache, target, reactor, one))
    assert cache.current_bytes == held and cache.staged_bytes == held
    first.close()
    assert cache.staged_bytes == 0 and cache.incomplete == 1
    hit = next(run(cache, target, reactor, one))[0]
    assert isinstance(hit, OwnedProducts) and hit[0] is not target
    hit[0].meta["rule_key"].append("local")
    again = list(run(cache, target, reactor, one))
    assert again[0][0][0].meta["rule_key"] == ["initial"]
    assert cache.peak_bytes == 2 * held


def test_entry_limit_preserves_empty_result_and_bypasses_large_keys():
    target, reactor = smiles("C"), rule()
    probe = RuleOutcomeCache(budget_mb=None)
    list(run(probe, target, reactor, empty))
    size = probe.current_bytes
    small = RuleOutcomeCache(budget_mb=(8 * size - 1) / 1024**2)
    list(run(small, target, reactor, empty))
    assert small.current_bytes == small.peak_bytes == 0
    assert (small.oversized, small.bypasses, small.misses) == (1, 1, 1)
    exact = RuleOutcomeCache(budget_mb=8 * size / 1024**2)
    for _ in range(2):
        list(run(exact, target, reactor, empty))
    assert (exact.hits, exact.current_bytes) == (1, size)


@pytest.mark.parametrize("native", [True, False])
def test_coordinate_edits_do_not_escape_an_occurrence(native):
    from chython.containers import MoleculeContainer

    product = smiles("CC") if native else MoleculeContainer()
    if not native:
        product.add_atom("C")
        product.add_atom("C")
        product.add_bond(1, 2, 1)
    product.atom(1).xy = (1.25, -2.0)
    product.atom(2).xy = (0.0, 0.0)

    def products(*args, **kwargs):
        yield [product], None

    target, reactor, cache = smiles("CC"), rule(), RuleOutcomeCache()
    list(run(cache, target, reactor, products))
    product.atom(1).xy.x = 99
    copied = next(run(cache, target, reactor, products))[0][0]
    assert tuple(copied.atom(1).xy) == (1.25, -2.0)
    copied.atom(1).xy.y = 42
    copied.atom(2).xy.x = 10
    other = next(run(cache, target, reactor, products))[0][0]
    assert tuple(other.atom(1).xy) == (1.25, -2.0)
    assert tuple(other.atom(2).xy) == (0.0, 0.0)
    assert cache.hits == 2


@pytest.mark.parametrize("budget", [-1, float("nan"), float("inf")])
def test_invalid_byte_budgets_are_rejected(budget):
    with pytest.raises(ValueError, match="budget_mb"):
        RuleOutcomeCache(budget_mb=budget)
