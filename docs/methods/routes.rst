.. _routes_methods:

======
Routes
======

.. _route_as_a_graph:

A route as a graph
==================

A reaction condenses into a **CGR**: one graph holding reactants and products at
once, where every bond carries what it was and what it became. A whole route
condenses the same way, into a **RouteCGR** — a single graph of the entire
synthesis, with each bond additionally carrying which step changed it.

Writing a route as one graph is what makes it *comparable*. A graph can be
hashed, so routes are deduplicated through a dictionary rather than compared
pairwise, and near-identical ones share a bucket. Reducing the RouteCGR to the
bonds the synthesis actually forms or breaks gives the **SB-CGR**, which groups
routes by strategy rather than by spelling.

Step order and identity
-----------------------

Step order is part of a route's identity, and ``route_cgr_hash()`` keeps it.
That is the key to deduplicate on: the sequence of a synthesis is usually part
of what the synthesis is, so two routes making the same disconnections in a
different order are two routes to run, not one written twice.

``route_cgr_hash_without_route_order()`` drops the order and answers a narrower
question — whether two routes are the same *set* of disconnections however they
were sequenced. Use it only once you have decided the sequence does not matter
for the question you are asking. ``route_order_variant_sets()`` names the groups
that differ solely in step order, so you can check whether the distinction
arises in your route set before committing to an answer.

A single search does not hand you duplicates. Measured on a celecoxib search,
all 330 winning routes were distinct — by ordered steps, by step set, and by
RouteCGR hash alike — and none differed from another only in step order.
Deduplication earns its keep where route sets meet: two searches on one target,
a search against a literature set, the output of two tools. Composition costs
milliseconds per route; hashing costs over a second, so budget for the set size
you actually have.

.. _route_cgr_deconvolution:

RouteCGR Deconvolution
======================

Each detached route builds a RouteCGR with the per-step labels needed for
deconvolution::

    from synplan.chem.reaction.routes.route import Route

    route = tree.routes()[0]
    cgr = route.route_cgr()
    restored = Route.from_routecgr(cgr)

The constructor keeps each whole product fragment containing at least one atom
of the designated target. For example, an intermediate bearing a protecting
group stays intact, while detached chloride is omitted from the products. All
reactants of retained steps are kept. To inspect every decoded product,
including leaving groups, use ``reactions_from_route_cgr(cgr)`` instead.
Newly composed graphs store known implicit hydrogen counts on aromatic
nitrogens separately for each side of each step. This preserves the mapped
hydrogen site during raw deconvolution. To recover this information for an
older graph without these counts or a source snapshot, recompose the route.
Older graphs with multiple final products and no target markers must be
recomposed from the source route to identify the intended target.

The default verifies native atom origins before direct composition. Routes
with local step numbering use route-level reconciliation. Pass
``reconcile_atom_mapping=False`` to require verified native origins, or
``True`` to force reconciliation.

Deconvolution reconstructs ``ReactionContainer`` steps from labels stored on
RouteCGR atoms and bonds. It does not promise exact planning-tree JSON, sibling
ordering, UI metadata, or the original formatted mapped reaction SMILES. Those
are serialization concerns outside the bare RouteCGR representation.

For tests and debugging, ``build_route_cgr(route, include_reactions=True)``
can also return the composed per-step reactions eagerly, but this is deliberately
not the default hot path.

For generated planning routes, ``scripts/route_cgr_roundtrip.py`` can be used as
a developer check. It composes winning routes with ``preserve_transient_bonds``
enabled and verifies side-wise atom-map preservation for the reconstructed
reaction steps. Generated benchmark data and round-trip result folders are
local artifacts and should not be committed.


Typed Route APIs
================

``build_route_cgr(route)`` returns a ``RouteCGRBuildResult`` with the graph
or a diagnostic. For batches, pass ``{route_id: route}`` to
``compose_all_route_cgrs`` to retain the source IDs.

For route serialization, ``build_route_trees()`` returns a ``RouteExportResult``
with all skipped-route diagnostics. ``make_json()`` retains the existing v1
dict/list output, while ``strict=True`` on ``build_route_trees()`` or
``write_routes_json()`` raises before writing an incomplete export.
