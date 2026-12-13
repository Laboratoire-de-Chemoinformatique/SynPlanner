"""Share finite, stock-backed reaction continuations between UCT occurrences."""

from collections import defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache

from synplan.chem.stereo import has_stereo_groups


@dataclass(frozen=True, slots=True)
class ReactionOutcome:
    """Unmapped chemistry and provenance. Atom maps are regenerated at the receiver."""

    product: str
    rule_source: str
    rule_id: int
    precursors: tuple[str, ...]
    applications: int | None


class ContinuationIndex:
    """Ground observed AND reactions by costs, then check ancestry at each receiver.

    Each move has one cost: one reaction plus the cheapest cost of every
    nonstock precursor occurrence. Alternate syntheses remain separate OR
    choices. No combinations of child witnesses are constructed or stored.
    """

    def __init__(self, max_depth, limit_reached):
        self.max_depth = max_depth
        self.limit_reached = limit_reached
        self.occurrences = defaultdict(dict)
        self.requirements = {}
        self.dependents = defaultdict(list)
        self.costs = {}
        self.best_cost = {}
        self.choices = defaultdict(list)
        self.pending = deque()
        self.queued = set()
        self.cursor = {}
        self.replayed_products = {}
        self.blocked_by = defaultdict(dict)
        self.watching = defaultdict(dict)

    def register(self, node_id, node):
        if node.is_terminal() or has_stereo_groups(node.curr_precursor.molecule):
            return
        product = str(node.curr_precursor.molecule)
        self.occurrences[product][node_id] = None
        self.cursor[node_id] = product, 0
        if self.choices.get(product):
            self._schedule(node_id)

    def _schedule(self, node_id, move=None):
        job = (node_id, move)
        if job not in self.queued:
            self.pending.append(job)
            self.queued.add(job)

    def pop(self):
        node_id, retry = job = self.pending.popleft()
        self.queued.remove(job)
        if node_id not in self.cursor:
            return None
        if retry is not None:
            return job if retry in self.watching.get(node_id, ()) else None
        product, cursor = self.cursor[node_id]
        choices = self.choices[product]
        move = choices[cursor]
        cursor += 1
        self.cursor[node_id] = product, cursor
        if cursor < len(choices):
            self._schedule(node_id)
        return node_id, move

    def _forget(self, node_id, move):
        waiting = self.watching.get(node_id)
        if waiting and move in waiting:
            for product in waiting.pop(move):
                self.blocked_by[product].pop((node_id, move), None)
                if not self.blocked_by[product]:
                    del self.blocked_by[product]
            if not waiting:
                del self.watching[node_id]

    def expanding(self, node_id):
        # A normal expansion enumerates every local candidate. Further
        # notifications belong at its child occurrences.
        if node_id in self.cursor:
            product, _ = self.cursor.pop(node_id)
            self.occurrences[product].pop(node_id)
        for move in tuple(self.watching.get(node_id, ())):
            self._forget(node_id, move)
        return self.replayed_products.pop(node_id, set())

    def fits(self, node, outcome, *, node_id):
        """Check exact finite AND/OR feasibility under this occurrence's ancestry."""
        self._forget(node_id, outcome)
        budget = self.max_depth - node.depth - len(node.next_precursor)
        ancestors = frozenset(
            str(p.molecule) for p in node.curr_precursor.prev_precursors[1:]
        )
        watched = set()
        infinity = self.max_depth + 1

        @lru_cache(maxsize=256)
        def cheapest(product, blocked, remaining):
            watched.add(product)
            lower = self.best_cost[product]
            best = infinity
            for move in self.choices[product]:
                if self.limit_reached():
                    break
                if self.costs[move] < best and self.costs[move] <= remaining:
                    best = min(best, use(move, blocked, min(remaining, best - 1)))
                    if best == lower:
                        break
            return best

        def use(move, blocked, remaining):
            if move.product in blocked or not blocked.isdisjoint(move.precursors):
                return infinity
            watched.add(move.product)
            lower = self.costs[move]
            if lower > remaining:
                return infinity
            # A descendant inherits only its own product lineage. Independent
            # siblings may share molecules, and each requires its own steps.
            blocked = blocked | {move.product}
            slack = remaining - lower
            used = 1
            for key in self.requirements[move]:
                cost = cheapest(key, blocked, self.best_cost[key] + slack)
                if cost == infinity:
                    return infinity
                used += cost
                slack -= cost - self.best_cost[key]
            return used

        if use(outcome, ancestors, budget) <= budget:
            return True
        if watched and not self.limit_reached():
            # A new equally short OR alternative need not change any upstream
            # minimum. Wake the exact rejected job when any choice it consulted
            # becomes newly grounded or cheaper.
            self.watching[node_id][outcome] = watched
            for product in watched:
                self.blocked_by[product][node_id, outcome] = None
        return False

    def observe(self, parent, child, candidate):
        """Record one checked move and count newly grounded or cheaper reactions."""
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
        if outcome in self.requirements or outcome.product in outcome.precursors:
            return 0

        # Earlier FIFO siblings belong to the receiving route, not this reaction.
        new_inputs = child.precursors_to_expand[len(parent.next_precursor) :]
        inputs = tuple(str(p.molecule) for p in new_inputs)
        self.requirements[outcome] = inputs
        for key in dict.fromkeys(inputs):
            self.dependents[key].append(outcome)

        changes = 0
        pending = {outcome: None}
        while pending and not self.limit_reached():
            move, _ = pending.popitem()
            required = self.requirements[move]
            if any(key not in self.best_cost for key in required):
                continue
            cost = 1 + sum(self.best_cost[key] for key in required)
            old = self.costs.get(move, self.max_depth + 1)
            if cost >= old:
                continue
            changes += 1
            product = move.product
            if move not in self.costs:
                self.choices[product].append(move)
                for receiver in self.occurrences.get(product, ()):
                    self._schedule(receiver)
            self.costs[move] = cost
            for job in self.blocked_by.get(product, ()):
                self._schedule(*job)
            if cost < self.best_cost.get(product, self.max_depth + 1):
                self.best_cost[product] = cost
                pending.update(dict.fromkeys(self.dependents.get(product, ())))
        return changes
