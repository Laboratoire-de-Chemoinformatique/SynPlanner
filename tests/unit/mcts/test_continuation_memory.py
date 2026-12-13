"""Lifetime and FIFO contracts for the tree-local continuation index."""

import weakref
from types import SimpleNamespace

from chython import smiles

from synplan.chem.precursor import Precursor
from synplan.mcts.continuation import ContinuationIndex, ReactionOutcome


def _receiver(text):
    head = Precursor(smiles(text))
    head.prev_precursors = [head]
    return SimpleNamespace(
        curr_precursor=head, depth=0, next_precursor=(), is_terminal=lambda: False
    )


def _observe(index, receiver, fragments, rule_id, *, stock=True):
    inputs = tuple(Precursor(smiles(text)) for text in fragments)
    child = SimpleNamespace(
        stereo_obligations=(),
        new_precursors=inputs,
        precursors_to_expand=() if stock else inputs,
        rma_applications=None,
    )
    return index.observe(
        receiver, child, SimpleNamespace(rule_source="test", rule_id=rule_id)
    )


def test_compact_ids_keep_stale_jobs_in_fifo_and_collect_inactive_buckets():
    index = ContinuationIndex(5, lambda: False)
    first, second = _receiver("CCCC"), _receiver("CCCC")
    index.register(1, first)
    index.register(2, second)
    # First encounter the inputs in the opposite order to canonical spelling.
    index.register(3, _receiver("O"))
    assert _observe(index, first, ["O", "C"], 1) == 1
    assert _observe(index, second, ["C", "O"], 1) == 0
    assert len(index._moves) == 1
    assert len(index._molecule_ids) == 3
    assert not index._positions
    index.expanding(1)
    assert index.pop() is None
    product = str(first.curr_precursor.molecule)
    outcome = ReactionOutcome(product, "test", 1, ("C", "O"), None)
    assert index.pop() == (2, outcome)
    assert dict(index.costs) == {outcome: 1}
    assert dict(index.requirements) == {outcome: ()}
    assert dict(index.best_cost) == {product: 1}
    assert dict(index.choices) == {product: [outcome]}
    index.expanding(2)
    index.expanding(3)
    assert not index.occurrences and not index._positions and not index.pending


def test_recursive_receiver_scratch_is_released_without_cyclic_gc():
    index = ContinuationIndex(5, lambda: False)
    root, child = _receiver("CCCC"), _receiver("CCC")
    assert _observe(index, root, ["CCC"], 1, stock=False) == 0
    assert _observe(index, child, ["C"], 2) == 2
    (move,) = index.choices[str(root.curr_precursor.molecule)]
    assert index.fits(root, move, node_id=3)
    root.curr_precursor.prev_precursors.append(child.curr_precursor)
    assert not index.fits(root, move, node_id=3)
    # Local memo and closures must not keep the entire completed index alive.
    reference = weakref.ref(index)
    del index
    assert reference() is None
