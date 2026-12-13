"""Share finite, stock-backed reaction continuations between UCT occurrences."""

from collections import defaultdict, deque
from collections.abc import Mapping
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


class _ReactionMap(Mapping):
    """Expose the chemistry-keyed inspection API without duplicating indexed data."""

    def __init__(self, index, values, *, requirement_names=False):
        self.index = index
        self.values_by_id = values
        self.requirement_names = requirement_names

    def __len__(self):
        return len(self.values_by_id)

    def __iter__(self):
        ids = (
            range(len(self.values_by_id))
            if self.requirement_names
            else self.values_by_id
        )
        return (self.index._outcome(move) for move in ids)

    def __getitem__(self, outcome):
        value = self.values_by_id[self.index._move_id(outcome)]
        if self.requirement_names:
            return tuple(self.index._names[i] for i in value)
        return value


class _MoleculeMap(Mapping):
    """Expose per-molecule inspection using canonical SMILES keys."""

    def __init__(self, index, values, *, decode_choices=False):
        self.index = index
        self.values_by_id = values
        self.decode_choices = decode_choices

    def __len__(self):
        return len(self.values_by_id)

    def __iter__(self):
        return (self.index._names[key] for key in self.values_by_id)

    def __getitem__(self, name):
        key = self.index._molecule_ids[name]
        if key not in self.values_by_id:
            raise KeyError(name)
        value = self.values_by_id[key]
        return (
            [self.index._outcome(move) for move in value]
            if self.decode_choices
            else value
        )


class ContinuationIndex:
    """Ground observed AND reactions by costs, then check ancestry at each receiver.

    Each move has one cost: one reaction plus the cheapest cost of every
    nonstock precursor occurrence. Alternate syntheses remain separate OR
    choices. No combinations of child witnesses are constructed or stored.
    """

    def __init__(self, max_depth, limit_reached):
        self.max_depth = max_depth
        self.limit_reached = limit_reached
        self._molecule_ids = {}
        self._names = []
        self._move_ids = {}
        self._moves = []
        self._requirements = []
        self._costs = {}
        self._best_cost = {}
        self._choices = defaultdict(list)
        self.occurrences = defaultdict(dict)
        self.dependents = defaultdict(list)
        self.pending = deque()
        self.queued = set()
        self.cursor = {}
        self._positions = {}
        self.replayed_products = {}
        self.blocked_by = defaultdict(dict)
        self.watching = defaultdict(dict)

    @property
    def requirements(self):
        return _ReactionMap(self, self._requirements, requirement_names=True)

    @property
    def costs(self):
        return _ReactionMap(self, self._costs)

    @property
    def best_cost(self):
        return _MoleculeMap(self, self._best_cost)

    @property
    def choices(self):
        return _MoleculeMap(self, self._choices, decode_choices=True)

    def _molecule_id(self, name):
        key = self._molecule_ids.get(name)
        if key is None:
            key = len(self._names)
            self._molecule_ids[name] = key
            self._names.append(name)
        return key

    def _outcome(self, move):
        product, source, rule, precursors, applications = self._moves[move]
        return ReactionOutcome(
            self._names[product],
            source,
            rule,
            tuple(self._names[i] for i in precursors),
            applications,
        )

    def _move_id(self, outcome):
        return self._move_ids[
            (
                self._molecule_ids[outcome.product],
                outcome.rule_source,
                outcome.rule_id,
                tuple(self._molecule_ids[p] for p in outcome.precursors),
                outcome.applications,
            )
        ]

    def register(self, node_id, node):
        if node.is_terminal() or has_stereo_groups(node.curr_precursor.molecule):
            return
        product = self._molecule_id(str(node.curr_precursor.molecule))
        self.occurrences[product][node_id] = None
        # Most occurrences never service a move; their initial position is implicit.
        self.cursor[node_id] = product
        if self._choices.get(product):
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
            if retry in self.watching.get(node_id, ()):
                return node_id, self._outcome(retry)
            return None
        choices = self._choices[self.cursor[node_id]]
        position = self._positions.get(node_id, 0)
        move = choices[position]
        self._positions[node_id] = position + 1
        if position + 1 < len(choices):
            self._schedule(node_id)
        return node_id, self._outcome(move)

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
        # Stale FIFO jobs still consume their slot when eventually popped.
        if node_id in self.cursor:
            product = self.cursor.pop(node_id)
            bucket = self.occurrences[product]
            del bucket[node_id]
            if not bucket:
                del self.occurrences[product]
            self._positions.pop(node_id, None)
        for move in tuple(self.watching.get(node_id, ())):
            self._forget(node_id, move)
        return self.replayed_products.pop(node_id, set())

    def fits(self, node, outcome, *, node_id):
        """Check exact finite AND/OR feasibility under this occurrence's ancestry."""
        move_id = self._move_id(outcome)
        self._forget(node_id, move_id)
        budget = self.max_depth - node.depth - len(node.next_precursor)
        # An absent molecule cannot occur in any currently indexed move.
        ancestors = frozenset(
            key
            for p in node.curr_precursor.prev_precursors[1:]
            if (key := self._molecule_ids.get(str(p.molecule))) is not None
        )
        watched = set()
        infinity = self.max_depth + 1

        @lru_cache(maxsize=256)
        def cheapest(product, blocked, remaining):
            watched.add(product)
            lower = self._best_cost[product]
            best = infinity
            for move in self._choices[product]:
                if self.limit_reached():
                    break
                if self._costs[move] < best and self._costs[move] <= remaining:
                    best = min(best, use(move, blocked, min(remaining, best - 1)))
                    if best == lower:
                        break
            return best

        def use(move, blocked, remaining):
            product, _, _, precursors, _ = self._moves[move]
            if product in blocked or not blocked.isdisjoint(precursors):
                return infinity
            watched.add(product)
            lower = self._costs[move]
            if lower > remaining:
                return infinity
            blocked = blocked | {product}
            slack = remaining - lower
            used = 1
            for key in self._requirements[move]:
                cost = cheapest(key, blocked, self._best_cost[key] + slack)
                if cost == infinity:
                    return infinity
                used += cost
                slack -= cost - self._best_cost[key]
            return used

        try:
            if use(move_id, ancestors, budget) <= budget:
                return True
            if watched and not self.limit_reached():
                self.watching[node_id][move_id] = watched
                for product in watched:
                    self.blocked_by[product][node_id, move_id] = None
            return False
        finally:
            # Release the two recursive closures and their memo/lineage keys
            # immediately, including when chemistry evaluation raises.
            cheapest.cache_clear()
            del use, cheapest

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
        product_name = str(parent.curr_precursor.molecule)
        precursor_names = sorted(str(p.molecule) for p in child.new_precursors)
        if product_name in precursor_names:
            return 0
        # Sorting by the original spelling is necessary for the public ordered
        # outcome. IDs are assigned in encounter order and have no chemical rank.
        signature = (
            self._molecule_id(product_name),
            candidate.rule_source,
            candidate.rule_id,
            tuple(self._molecule_id(p) for p in precursor_names),
            child.rma_applications,
        )
        if signature in self._move_ids:
            return 0
        move = len(self._moves)
        self._move_ids[signature] = move
        self._moves.append(signature)

        # Earlier FIFO siblings belong to the receiving route, not this reaction.
        new_inputs = child.precursors_to_expand[len(parent.next_precursor) :]
        inputs = tuple(self._molecule_id(str(p.molecule)) for p in new_inputs)
        # Single-input moves, and multisets already in canonical order, can
        # share their existing tuple without changing FIFO requirement order.
        if inputs == signature[3]:
            inputs = signature[3]
        self._requirements.append(inputs)
        for key in dict.fromkeys(inputs):
            self.dependents[key].append(move)

        changes = 0
        pending = {move: None}
        while pending and not self.limit_reached():
            move, _ = pending.popitem()
            required = self._requirements[move]
            if any(key not in self._best_cost for key in required):
                continue
            cost = 1 + sum(self._best_cost[key] for key in required)
            old = self._costs.get(move, self.max_depth + 1)
            if cost >= old:
                continue
            changes += 1
            product = self._moves[move][0]
            if move not in self._costs:
                self._choices[product].append(move)
                for receiver in self.occurrences.get(product, ()):
                    self._schedule(receiver)
            self._costs[move] = cost
            for job in self.blocked_by.get(product, ()):
                self._schedule(*job)
            if cost < self._best_cost.get(product, self.max_depth + 1):
                self._best_cost[product] = cost
                pending.update(dict.fromkeys(self.dependents.get(product, ())))
        return changes
