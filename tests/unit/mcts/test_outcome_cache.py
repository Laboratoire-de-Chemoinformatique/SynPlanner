"""The raw cache must behave like reapplying a rule to the receiving molecule."""

import pytest
from chython import smiles
from chython.reactor import Reactor

from synplan.chem.reaction import CanonicalRetroReactor, apply_reaction_rule
from synplan.mcts.outcome_cache import RuleOutcomeCache

OPEN_RING = "[C:1]1-[CH2:2]-[O:3]-1>>[C:1]-[C:2]-[O:3]"


def apply(cache, molecule, rule, **overrides):
    kwargs = dict(
        top_reactions_num=5,
        multirule=False,
        rm_dup=False,
        max_mapping_work=100_000,
        diagnostics=[],
    )
    kwargs.update(overrides)
    return list(cache.apply(molecule, rule, **kwargs))


def mapped(outcomes):
    return [
        ([format(product, "m") for product in products], count)
        for products, count in outcomes
    ]


@pytest.mark.parametrize("reactor_type", [Reactor, CanonicalRetroReactor])
def test_complete_and_empty_enumerations_are_reused(reactor_type):
    cache = RuleOutcomeCache()
    rule = reactor_type.from_smarts(OPEN_RING)
    target = smiles("C1OC1C2OC2")
    expected = mapped(apply(cache, target, rule))
    assert expected
    assert mapped(apply(cache, target.copy(), rule)) == expected
    methane = smiles("C")
    assert apply(cache, methane, rule) == []
    assert apply(cache, methane.copy(), rule) == []
    assert (cache.reactor_calls, cache.hits, cache.incomplete) == (2, 2, 0)


def test_auto_group_replays_order_multiplicity_and_count():
    cache = RuleOutcomeCache()
    rule = CanonicalRetroReactor.from_smarts(OPEN_RING, automorphism_filter=False)
    target = smiles("C1OC1C2OC2")
    auto = mapped(apply(cache, target, rule, multirule="auto"))
    assert auto[-1][1] == 2
    assert mapped(apply(cache, target.copy(), rule, multirule="auto")) == auto
    single = apply(cache, target, rule, multirule=False)
    assert single and all(count is None for products, count in single)
    capped = apply(cache, target, rule, multirule="auto", top_reactions_num=1)
    assert len(capped) == 1 and capped[0][1] is None
    legacy = mapped(apply(cache, target, rule, multirule=True, rm_dup=True))
    assert legacy == mapped(apply(cache, target, rule, multirule=True, rm_dup=True))
    assert (cache.hits, cache.reactor_calls) == (2, 4)


def test_cache_key_includes_atom_numbers_stereo_and_traversal_order():
    key = RuleOutcomeCache.molecule_key
    target = smiles("C[C@@H](F)Cl")
    mirror = smiles("C[C@H](F)Cl")
    isotopic = smiles("[13CH3][C@@H](F)Cl")
    assert len({key(target), key(mirror), key(isotopic)}) == 3
    relabelled = target.copy()
    relabelled.remap({1: 9})
    assert key(relabelled) != key(target)
    forward = smiles("[CH3:1][CH2:2][CH3:3]")
    reversed_input = smiles("[CH3:3][CH2:2][CH3:1]")
    assert forward == reversed_input
    assert key(reversed_input) != key(forward)
    annotated = target.copy()
    annotated.meta.update(rule_key="priority:2", policy_rank=3)
    assert key(annotated) == key(target)
    annotated.meta["custom_input"] = True
    assert key(annotated) is None


def test_each_consumer_owns_its_mapped_products_and_nested_metadata():
    cache = RuleOutcomeCache()
    molecule = smiles("C1OC1")
    rule = CanonicalRetroReactor.from_smarts(OPEN_RING)

    def tagged_rule(*args, **kwargs):
        for products, count in apply_reaction_rule(*args, **kwargs):
            products[0].meta["notes"] = ["original"]
            yield products, count

    first = apply(cache, molecule, rule, apply_rule=tagged_rule)
    expected = mapped(first)
    first[0][0][0].remap({1: 42})
    first[0][0][0].meta["notes"].append("first")
    second = apply(cache, molecule, rule, apply_rule=tagged_rule)
    assert mapped(second) == expected
    second[0][0][0].meta["notes"].append("second")
    third = apply(cache, molecule, rule, apply_rule=tagged_rule)
    assert third[0][0][0].meta["notes"] == ["original"]
    assert cache.reactor_calls == 1


def test_budget_diagnostics_retry_and_a_larger_budget_can_succeed():
    cache = RuleOutcomeCache()
    target = smiles("C1OC1C2OC2")
    rule = CanonicalRetroReactor.from_smarts(OPEN_RING)
    for _ in range(2):
        diagnostics = []
        assert not apply(
            cache, target, rule, max_mapping_work=1, diagnostics=diagnostics
        )
        assert diagnostics[0]["reason"] == "mapping_budget_exceeded"
    assert apply(cache, target, rule)
    assert (cache.hits, cache.reactor_calls, cache.incomplete) == (0, 3, 2)


def test_abandoned_or_failed_enumeration_is_never_reused():
    cache = RuleOutcomeCache()
    target = smiles("C1OC1C2OC2")
    rule = CanonicalRetroReactor.from_smarts(OPEN_RING)
    kwargs = dict(
        top_reactions_num=5,
        multirule=False,
        rm_dup=False,
        max_mapping_work=100_000,
        diagnostics=[],
    )
    stream = cache.apply(target, rule, **kwargs)
    next(stream)
    stream.close()

    def broken(*args, **opts):
        yield from apply_reaction_rule(*args, **opts)
        raise RuntimeError("interrupted")

    for _ in range(2):
        with pytest.raises(RuntimeError, match="interrupted"):
            apply(cache, target, rule, apply_rule=broken)
    assert apply(cache, target, rule)
    assert (cache.hits, cache.reactor_calls, cache.incomplete) == (0, 4, 3)


def test_lru_capacity_and_custom_rule_bypass():
    cache = RuleOutcomeCache(maxsize=1)
    rule = CanonicalRetroReactor.from_smarts(OPEN_RING)
    a, b = smiles("CC"), smiles("CCC")
    for target in (a, b, a):
        assert not apply(cache, target, rule)
    assert (cache.hits, cache.misses) == (0, 3)
    custom_calls = []

    def custom(*args):
        custom_calls.append(1)
        return []

    for _ in range(2):
        assert not apply(cache, a, custom)
    assert len(custom_calls) == cache.bypasses == 2
