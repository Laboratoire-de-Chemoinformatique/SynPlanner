"""Share finite, stock-backed reaction continuations between UCT occurrences."""

from collections import defaultdict, deque
from dataclasses import dataclass

from synplan.chem.stereo import has_stereo_groups


@dataclass(frozen=True, slots=True)
class ReactionOutcome:
    """Unmapped chemistry and provenance. Atom maps are regenerated at the receiver."""

    product: str
    rule_source: str
    rule_id: int
    precursors: tuple[str, ...]
    applications: int | None


@dataclass(frozen=True, slots=True, eq=False)
class Continuation:
    outcome: ReactionOutcome
    inputs: tuple["Continuation", ...]
    steps: int
    molecules: frozenset[str]


def _insert_alternative(alternatives, candidate):
    """Keep distinct tradeoffs in reaction count and blocked ancestor molecules."""
    if any(
        p.steps <= candidate.steps and p.molecules <= candidate.molecules
        for p in alternatives
    ):
        return False
    alternatives[:] = [
        p
        for p in alternatives
        if not (candidate.steps <= p.steps and candidate.molecules <= p.molecules)
    ]
    alternatives.append(candidate)
    return True


class ContinuationIndex:
    """An AND/OR proof index alongside an ordinary occurrence tree.

    A rule is justified when each nonstock input has a finite known synthesis.
    Indexing the reaction separately from the parent's FIFO queue lets a solved
    intermediate help another branch even while its donor still owes a sibling.
    """

    def __init__(self, max_depth, limit_reached):
        self.max_depth = max_depth
        self.limit_reached = limit_reached
        self.occurrences = defaultdict(dict)
        self.proofs = defaultdict(dict)
        self.requirements = {}
        self.dependents = defaultdict(list)
        self.pending = deque()
        self.queued = set()
        self.changes = defaultdict(list)
        self.latest_change = {}
        self.cursor = {}
        self.applied = defaultdict(set)
        self.replayed_products = {}

    def register(self, node_id, node):
        if node.is_terminal() or has_stereo_groups(node.curr_precursor.molecule):
            return
        product = str(node.curr_precursor.molecule)
        self.occurrences[product][node_id] = None
        self.cursor[node_id] = (product, 0)
        if self.proofs.get(product):
            self._schedule(node_id)

    def _schedule(self, node_id):
        if node_id not in self.queued:
            self.pending.append(node_id)
            self.queued.add(node_id)

    def pop(self):
        node_id = self.pending.popleft()
        self.queued.remove(node_id)
        if node_id not in self.cursor:
            return None
        product, cursor = self.cursor[node_id]
        moves = self.changes[product]
        while cursor < len(moves):
            move = moves[cursor]
            cursor += 1
            if self.latest_change[move] == cursor and move not in self.applied.get(
                node_id, ()
            ):
                self.cursor[node_id] = product, cursor
                if cursor < len(moves):
                    self._schedule(node_id)
                return node_id, move
        self.cursor[node_id] = product, cursor
        return None

    def expanding(self, node_id):
        # A normal expansion enumerates every local candidate. Further
        # notifications belong at its child occurrences.
        if node_id in self.cursor:
            product, _ = self.cursor.pop(node_id)
            self.occurrences[product].pop(node_id)
        self.applied.pop(node_id, None)
        return self.replayed_products.pop(node_id, set())

    def fits(self, node, outcome):
        # All descendants of the head inherit its lineage. A sibling already in
        # the queue still costs at least one separate reaction in this tree.
        ancestors = {str(p.molecule) for p in node.curr_precursor.prev_precursors[1:]}
        remaining = self.max_depth - node.depth - len(node.next_precursor)
        return any(
            p.steps <= remaining and ancestors.isdisjoint(p.molecules)
            for p in self.proofs[outcome.product][outcome]
        )

    def observe(self, parent, child, candidate):
        """Return the number of new proofs, including consequences upstream."""
        if child.stereo_obligations or has_stereo_groups(
            parent.curr_precursor.molecule
        ):
            return 0
        if any(
            has_stereo_groups(p.molecule) or p.molecule.meta.get("assumed_trivial")
            for p in child.new_precursors
        ):
            return 0
        outcome = ReactionOutcome(
            str(parent.curr_precursor.molecule),
            candidate.rule_source,
            candidate.rule_id,
            tuple(sorted(str(p.molecule) for p in child.new_precursors)),
            child.rma_applications,
        )
        if outcome in self.requirements:
            return 0

        # Only the appended tail was produced by this reaction. Earlier queue
        # entries belong to the receiving route and must never enter its proof.
        new_inputs = child.precursors_to_expand[len(parent.next_precursor) :]
        inputs = tuple(str(p.molecule) for p in new_inputs)
        self.requirements[outcome] = inputs
        for key in dict.fromkeys(inputs):
            self.dependents[key].append(outcome)

        count = 0
        available = {outcome: None}
        while available and not self.limit_reached():
            move, _ = available.popitem()
            alternatives = self.proofs.get(move.product, {}).get(move, [])
            improvements = sum(
                _insert_alternative(alternatives, p) for p in self._derive(move)
            )
            if improvements:
                count += improvements
                self.proofs[move.product][move] = alternatives
                self.changes[move.product].append(move)
                self.latest_change[move] = len(self.changes[move.product])
                for node_id in self.occurrences.get(move.product, ()):
                    self._schedule(node_id)
                for upstream in self.dependents.get(move.product, ()):
                    available[upstream] = None
        return count

    def _derive(self, move):
        """Build depth-bounded, acyclic witnesses for every required occurrence."""
        inputs = self.requirements[move]
        if len(inputs) + 1 > self.max_depth or move.product in move.precursors:
            return ()
        molecules = frozenset((move.product, *move.precursors))
        partial = [Continuation(move, (), 1, molecules)]
        for i, key in enumerate(inputs):
            choices = []
            for proofs in self.proofs.get(key, {}).values():
                for proof in proofs:
                    if move.product not in proof.molecules:
                        _insert_alternative(choices, proof)
            combined = []
            for prefix in partial:
                if self.limit_reached():
                    return ()
                for proof in choices:
                    steps = prefix.steps + proof.steps
                    if steps + len(inputs) - i - 1 <= self.max_depth:
                        _insert_alternative(
                            combined,
                            Continuation(
                                move,
                                (*prefix.inputs, proof),
                                steps,
                                prefix.molecules | proof.molecules,
                            ),
                        )
            if not combined:
                return ()
            partial = combined
        return partial
