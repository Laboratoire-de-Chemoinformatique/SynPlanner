.. _pruning:

Sharing intermediates in UCT
============================

Two routes can reach the same molecule while owing different precursors. In
1.8.3, retrosynthetic UCT can reuse the work done on that molecule. Enable
both forms of reuse for a single target tree with this configuration.

.. code-block:: yaml

    tree:
      algorithm: uct
      enable_pruning: true
      rule_outcome_cache_budget_mb: 64

A. Cached rule outcomes
-----------------------

The first cache records what a rule produced on a particular mapped
molecule under particular application settings. It stores the ordered
outcomes of the chemistry call, including the number of sites in a grouped
priority-rule application. A complete call with no outcomes can also save a
repeat call. Incomplete mapping work cannot establish an empty result.
The tree retains up to 1,024 completed entries, evicting the least recently
used entry when either the count or the memory budget would be exceeded.
Custom reactors and molecules carrying unsupported metadata run directly.
Rollout simulations use their usual policy and chemistry calls.

Matching the unmapped molecule name is insufficient for this cache. Atom
numbers and mapping order can affect which outcome a bounded rule application
returns. On a hit, the receiving occurrence gets its own products and runs the
ordinary child checks, including ancestry, stock compatibility and stereo.
An outcome rejected on one path can still be admissible on another.

B. Stock-grounded continuations
-------------------------------

The second index records a reaction once every required precursor is either
in stock or has a finite known synthesis ending in stock. Repeated copies of
a precursor count separately. It associates the intermediate with the rule,
the precursor multiset and its known cost in reaction steps. A discovery
queues the occurrences already waiting for that intermediate. Occurrences
created later can look it up when they reach the same molecule. A shorter
synthesis, or one that avoids a previously blocking ancestor, can make a
previously rejected continuation usable. Publication requires actual stock at
the leaves. An assumed-trivial fragment can still terminate an ordinary search
route.

For example, suppose two prefixes reach X. The first owes only X. The second
has the pending queue ``[X, Y]``. The first prefix discovers ``X → P + Q``,
where Q is in stock and the search has found a stock synthesis for P. The
second prefix checks the X reaction against its own atom mapping, rule
settings, ancestry and remaining depth. If accepted, its queue becomes
``[Y, P]``. Y is still the next decision. Once P reaches the head of the queue,
it can use its own continuation. The same information can travel in the other
direction if the occurrence that discovers X's reaction still owes Y.

Each accepted step creates or follows an ordinary child under the receiving
parent. When overlapping templates give the same precursor multiset, the
receiver tries its own candidates in local priority order. Its chosen step
carries its own rule provenance, atom maps and grouped-application count.
A completed prefix reaches the usual terminal and stereo checks and is
available through the live route API and saved search record. A rejected
continuation leaves the receiver eligible for ordinary expansion. Visits,
priors and backed-up rewards belong to the occurrences on their respective
search paths. Receiving a continuation does not count as another UCT sample.

The tree processes waiting occurrences in FIFO order after an ordinary UCT
selection. Each iteration examines at most ten queue entries, including
entries made stale by ordinary expansion. Excess work carries over.
This keeps a discovery with thousands of possible recipients from consuming
the rest of the search in one selection. The configured depth, node and time
limits also apply to replay. A route counts only after all of its receiving
steps have been materialized and checked.

This differs from Syntheseus's unique-molecule AND/OR graph. In that graph a
molecule has one node and its parents can all see a change in its solved
status. Here the shared entry describes chemistry that another occurrence can
try. Only the receiver can establish what that chemistry means for its whole
queue and route. See the `Syntheseus 0.8.0 AND/OR graph implementation
<https://github.com/microsoft/syntheseus/blob/v0.8.0/syntheseus/search/graph/and_or.py>`_.

Memory during search
--------------------

The rule cache, continuation index and search nodes have different lifetimes.

* **Rule outcomes (A).** ``rule_outcome_cache_budget_mb`` gives the estimated
  per-tree payload budget in MiB. Both retained results and snapshots under
  construction count toward the budget. The estimate charges each entry for
  its mapped key, product atoms and bonds, and nested metadata. Several rules
  can share one key, so the estimate can exceed the physical storage used.
  The cache reserves room before copying each result.
* **Continuations (B).** Each tree assigns local integer IDs to molecules and
  reactions. Waiting lists, dependency links and replay jobs refer to those
  IDs. Expanding a receiver removes its subscriptions. Temporary feasibility
  calculations are discarded after each check. Discovered reactions stay
  available because a later occurrence may need them. Ten jobs per iteration
  limits replay work. The queue can contain more than ten jobs.
* **Search nodes.** Each accepted child keeps its own mapped chemistry and
  route history. After the checks, the tree stores a fresh copy of the
  checked graph to release temporary Python atom and bond objects. Full
  nodes remain available for route reconstruction, including children
  created by replay.

At the default budget of 64 MiB one enumeration can use up to 8 MiB.
If another product would take the entry over that limit, the cache drops
the entire pending snapshot. The search still receives every product in
order. A later request can recompute the chemistry. Eviction or bypass
can therefore increase rule calls and change how many iterations fit a
wall-clock limit. Set the budget to zero to run B alone while keeping
``enable_pruning: true``.

The budget applies only to A. Total resident memory also includes the
policy, stock, live tree, B, transient reactor work and route exports.
Measure worker peaks separately from the estimated cache size when choosing
the number of concurrent targets. The CLI releases both pruning structures
before exporting a completed target and when a search fails. The Python
``Tree.run()`` API retains the structures so callers can resume the search.

Reading the statistics
----------------------

``num_iter`` counts outer search iterations. A continuation can produce
several decisions or complete more than one route in a single iteration.
``total_rules_tried`` measures ordinary rule candidates considered during
expansion. ``tree_rule_applications`` and ``rollout_rule_applications`` count
actual calls to the chemistry routine in the tree and evaluator, respectively.
One grouped application can invoke the underlying reactor multiple times.

``rule_outcome_cache_hits`` counts calls served by the one-step cache.
The ``rule_outcome_cache`` field in ``Tree.to_stats_dict()``, saved search
records and CLI statistics reports the cache state at the end of search.
It includes ``entries``, ``misses``, ``evictions``, ``bypasses``, ``oversized``,
``incomplete``, ``budget_bytes``, ``current_bytes``, ``peak_bytes`` and
``peak_staged_bytes``. An oversized enumeration is both a miss and a bypass.
The peak includes retained and staged payloads. The staged peak measures
only snapshots being assembled.

``continuations_published`` counts newly grounded reactions and decreases in
their known reaction-step cost.
``continuation_replay_attempts``, ``continuation_replay_successes`` and
``continuation_replay_rejections`` describe replay at a receiving occurrence.
``continuation_routes_found`` counts route discoveries during replay. Multiple
winning occurrences can still describe the same chemical route. For comparing
searches, report the discovery iteration of each distinct route together with
the rule applications and elapsed time.
