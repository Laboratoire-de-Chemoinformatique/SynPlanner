"""Apply ranked rules to a local occurrence during expansion and continuation replay."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from chython.containers import MoleculeContainer

from synplan.chem.precursor import Precursor
from synplan.chem.reaction import apply_reaction_rule
from synplan.chem.reaction.rules import POLICY_SOURCE_NAME
from synplan.mcts.continuation import ReactionOutcome
from synplan.mcts.node import Node
from synplan.mcts.outcome_cache import copy_molecule

if TYPE_CHECKING:
    from synplan.mcts.tree import Tree, _RuleCandidate


# Stale FIFO jobs count towards this limit so a single selection stays bounded.
_REPLAY_JOBS_PER_SELECTION = 10


@dataclass(slots=True)
class ExpansionContext:
    """State shared by all candidate rules at one occurrence."""

    node_id: int
    parent: Node
    previous_precursors: list[Precursor]
    seen_products: set
    molecule_key: tuple | None = None

    @classmethod
    def for_node(cls, tree: "Tree", node_id: int, seen_products: set):
        parent = tree.nodes[node_id]
        precursor = parent.curr_precursor
        cache = tree._outcome_cache
        key = (
            cache.molecule_key(precursor.molecule) if cache and cache.enabled else None
        )
        return cls(node_id, parent, precursor.prev_precursors, seen_products, key)

    def _outcomes(self, tree: "Tree", candidate: "_RuleCandidate", diagnostics: list):
        """Cache only the raw chemistry, before checking the receiving route."""
        mode = (
            candidate.rule_source != POLICY_SOURCE_NAME
            and tree.config.priority_rule_multiapplication
        )
        if mode == "auto" and tree.config.direction != "retro":
            mode = False
        options = dict(
            top_reactions_num=tree.config.max_reaction_outcomes,
            multirule=mode,
            rm_dup=mode is True,
            max_mapping_work=tree.config.max_mapping_work,
            diagnostics=diagnostics,
        )
        molecule = self.parent.curr_precursor.molecule
        cache = tree._outcome_cache
        if cache is None:
            tree.stats.tree_rule_applications += 1
            yield from apply_reaction_rule(
                molecule, candidate.rule, with_counts=True, **options
            )
            return
        try:
            yield from cache.apply(
                molecule,
                candidate.rule,
                molecule_key=self.molecule_key,
                apply_rule=apply_reaction_rule,
                **options,
            )
        finally:
            tree.stats.tree_rule_applications = cache.reactor_calls
            tree.stats.rule_outcome_cache_hits = cache.hits

    def apply(
        self,
        tree: "Tree",
        candidate: "_RuleCandidate",
        *,
        required: tuple[str, ...] | None = None,
    ) -> bool:
        """Admit all ordinary outcomes or the first locally valid replay match."""
        diagnostics = []
        accepted = False
        for products, count in self._outcomes(tree, candidate, diagnostics):
            if tree._continuations is not None and tree._sharing_limit_reached():
                break
            if required is not None and tuple(sorted(map(str, products))) != required:
                continue
            if tree._add_child_if_new(
                self, products, candidate, rma_applications=count
            ):
                accepted = True
                if required is not None:
                    break
        for diagnostic in diagnostics:
            tree.stereo_diagnostics.append(
                {
                    "node": self.node_id,
                    "rule_key": tree._make_rule_key(
                        candidate.rule_source, candidate.rule_id
                    ),
                    **diagnostic,
                }
            )
            tree.stats.stereo_incomplete_assessments += 1
        return accepted

    def record_child(
        self, tree: "Tree", child_id: int, child: Node, candidate: "_RuleCandidate"
    ):
        """Publish the checked child before dropping temporary Chython atom views."""
        index = tree._continuations
        index.register(child_id, child)
        tree.stats.continuations_published += index.observe(
            self.parent, child, candidate
        )
        # Keep each Precursor shared by the queue, ancestry and route records.
        for precursor in child.new_precursors:
            if type(precursor.molecule) is MoleculeContainer:
                precursor.molecule = copy_molecule(precursor.molecule)


def record_query_diagnostics(tree: "Tree", node_id: int):
    molecule = tree.nodes[node_id].curr_precursor.molecule
    for diagnostic in molecule.meta.pop("query_assessment_diagnostics", ()):
        tree.stereo_diagnostics.append({"node": node_id, **diagnostic})
        tree.stats.stereo_incomplete_assessments += 1


def replay_continuations(tree: "Tree") -> None:
    """Process a bounded FIFO batch after selection and before reporting winners."""
    index = tree._continuations
    for _ in range(_REPLAY_JOBS_PER_SELECTION):
        if not index.pending or tree._sharing_limit_reached():
            break
        if tree.stop_at_first and tree.found_a_route:
            break
        job = index.pop()
        if job is None:
            continue
        node_id, outcome = job
        tree.stats.continuation_replay_attempts += 1
        try:
            accepted = index.fits(
                tree.nodes[node_id], outcome, node_id=node_id
            ) and _replay_step(tree, node_id, outcome)
        finally:
            record_query_diagnostics(tree, node_id)
        if accepted:
            tree.stats.continuation_replay_successes += 1
        else:
            tree.stats.continuation_replay_rejections += 1


def _replay_step(tree: "Tree", node_id: int, outcome: ReactionOutcome) -> bool:
    # First verify that the donor rule is admissible under the receiver's policy.
    candidates = []
    for candidate in tree._iter_rules(tree.nodes[node_id]):
        candidates.append(candidate)
        if (candidate.rule_source, candidate.rule_id) == (
            outcome.rule_source,
            outcome.rule_id,
        ):
            break
    else:
        return False

    seen = tree._continuations.replayed_products.setdefault(node_id, set())
    context = ExpansionContext.for_node(tree, node_id, seen)
    # A higher-ranked rule can produce the same multiset. The first locally
    # accepted outcome owns that child, just as in full expansion.
    for candidate in candidates:
        if tree._sharing_limit_reached():
            return False
        child_id = tree.curr_tree_size
        if context.apply(tree, candidate, required=outcome.precursors):
            if tree.nodes[child_id].is_solved():
                tree.winning_nodes.append(child_id)
                tree.found_a_route = True
                tree.stats.continuation_routes_found += 1
            return True
    return False
