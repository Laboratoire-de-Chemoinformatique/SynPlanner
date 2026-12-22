import json
import logging
from collections import defaultdict, deque
from functools import lru_cache
from itertools import chain
from typing import TYPE_CHECKING, Any, NamedTuple

from synplan.chem.building_blocks import BuildingBlockCatalogue
from synplan.chem.precursor import is_purchasable
from synplan.chem.reaction.routes.contracts import (
    RouteDiagnostic,
    RouteExportError,
    RouteExportResult,
)
from synplan.chem.reaction.routes.io.metadata import (
    restore_reaction_metadata,
)
from synplan.chem.stereo import parse_smiles_preserving_stereo as read_smiles
from synplan.chem.utils import mapped_smiles, molecule_key, normalise

if TYPE_CHECKING:
    from chython.containers import MoleculeContainer, ReactionContainer

    from synplan.chem.reaction.routes.contracts import RouteNode
    from synplan.mcts.tree import Tree

logger = logging.getLogger(__name__)


def route_tree_has_null_node(node) -> bool:
    """Return True if the assembled route tree contains a ``None`` node.

    ``build_mol_node`` returns ``None`` when a route is malformed (e.g. a node
    holding more than one molecule). Such a ``None`` ends up either as the route
    root or nested in a ``children`` list, which would serialize to a JSON
    ``null`` child and corrupt the route.
    """
    return node is None or any(
        route_tree_has_null_node(child) for child in node.get("children", ())
    )


def _purchasable(smiles: str, molecule, stock, fallback: bool):
    """``Precursor.is_building_block`` on an already-serialised molecule.

    Without a stock the caller gets the old positional answer, so an export that never
    had a catalogue to consult keeps meaning what it used to.
    """
    if stock is None:
        return fallback
    return is_purchasable(molecule, stock, key=smiles)


def parse_reaction_node(node):
    reaction = read_smiles(node["smiles"])
    restore_reaction_metadata(reaction, node.get("meta"))
    return reaction


def _collect_reactions(tree):
    """Read reaction nodes in postorder, assigning consecutive step IDs."""

    def recurse(node):
        if not isinstance(node, dict):
            return
        for child in node.get("children", []) or []:
            yield from recurse(child)
        if node.get("type") == "reaction":
            yield parse_reaction_node(node)

    return dict(enumerate(recurse(tree)))


#: Per-step rule metadata keys ``_make_json_v1`` writes onto a reaction node.
_STEP_META_KEYS = ("step_id", "tree_node_id", "rule_id", "rule_source", "rule_key")


@lru_cache(maxsize=4096)
def _file_key(smiles: str) -> str:
    """The canonical SMILES of a molecule that is already in a file.

    Files outlive canonicalisers: a string an older one wrote has to be read and
    written again, or the same molecule ends up under two names. A node whose
    SMILES will not parse keeps its own string -- it then matches nothing, which
    is what an unreadable node deserves.

    Memoised: one file writes the same building block into hundreds of routes,
    and re-reading a string to arrive at the same string is the definition of a
    no-op. String in, string out -- nothing shared across the cache is mutable.
    """
    try:
        return molecule_key(read_smiles(smiles))
    except Exception as error:  # unparseable node: keep the file's own string
        logger.warning("Route molecule %s could not be re-read: %s", smiles, error)
        return smiles


def _canonicalise(reaction) -> int:
    """Rewrite ``reaction``'s molecules the way a file writes them, counting failures.

    The reader normalises with the same function the writer keys by, so a route
    written and read back comes out spelled as it went in. A molecule chython
    cannot prepare survives exactly as the file wrote it -- readable, drawable,
    and counted.
    """
    kept = 0
    for attribute in ("_reactants", "_products"):
        normalised = []
        for mol in getattr(reaction, attribute):
            standard = normalise(mol)
            kept += standard is None
            normalised.append(mol if standard is None else standard)
        setattr(reaction, attribute, tuple(normalised))
    return kept


class RouteRead(NamedTuple):
    """What one v1 route tree holds, as objects.

    :param steps: One ``(reaction, product, metadata)`` per reaction node,
        deepest first.
    :param unresolved: The leaves the file does not call purchasable, by
        identity -- each one a reactant of a step in ``steps``.
    :param uncanonical: How many molecules were kept as the file wrote them
        because chython could not canonicalise them.
    """

    steps: tuple[tuple["ReactionContainer", "MoleculeContainer", dict[str, Any]], ...]
    unresolved: tuple["MoleculeContainer", ...]
    uncanonical: int


class RouteTreeReader:
    """Read linked route molecules while retaining stock and canonicalisation state."""

    def __init__(self):
        self.steps = []
        self.unresolved = []
        self.uncanonical = 0

    def link(self, reaction, child_nodes):
        """Match each reactant occurrence to its own molecule node."""
        nodes = defaultdict(deque)
        for node in child_nodes:
            if isinstance(node, dict):
                nodes[_file_key(node["smiles"])].append(node)
        reactants = [
            self.link_reactant(reactant, nodes[_file_key(str(reactant))])
            for reactant in reaction.reactants
        ]
        if any(nodes.values()):
            raise ValueError(
                "inconsistent stereo or molecule identity in route children"
            )
        reaction._reactants = tuple(reactants)

    def link_reactant(self, reactant, matches):
        """Read one corresponding child, retaining its exact stock verdict."""
        if not matches:
            self.unresolved.append(reactant)
            return reactant
        node = matches.popleft()
        made = self.molecule(node)
        if made is not None:
            reactant = made
        elif not node.get("in_stock") and not node.get("assumed_trivial"):
            self.unresolved.append(reactant)
        if node.get("selected_stock"):
            reactant.meta["selected_stock"] = dict(node["selected_stock"])
        if node.get("assumed_trivial"):
            reactant.meta["assumed_trivial"] = node["assumed_trivial"]
        return reactant

    def product_of(self, reaction, node):
        """Select the product named by the file, including achiral identity."""
        key = _file_key(node["smiles"])
        product = next((p for p in reaction.products if _file_key(str(p)) == key), None)
        if product is None:
            raise ValueError(
                "inconsistent stereo or molecule identity in route product"
            )
        return product

    def molecule(self, node):
        """The molecule this node stands for, or None when the file made none."""
        if not isinstance(node, dict):
            return None
        children = node.get("children") or ()
        source = next(
            (
                c
                for c in children
                if isinstance(c, dict) and c.get("type") == "reaction"
            ),
            None,
        )
        if source is None:  # a leaf: its molecule is the reactant the parent holds
            return None

        reaction = parse_reaction_node(source)
        self.uncanonical += _canonicalise(reaction)
        self.link(reaction, source.get("children") or ())

        product = self.product_of(reaction, node)
        self.steps.append(
            (reaction, product, {k: source[k] for k in _STEP_META_KEYS if k in source})
        )
        return product


def read_route_tree(route_json) -> RouteRead:
    """Read one v1 route tree into molecules, steps and stock verdicts.

    A step's product is the very object the consuming reaction holds as a
    reactant, so a route read from a file is the same object graph the search
    hands out and the two behave alike. Unlike :func:`make_dict` this keeps the
    molecule nodes, so the exported ``in_stock`` verdicts survive.

    Every molecule is canonicalised on the way in: the file may come from an
    older SynPlanner or another tool, and one spelling per molecule is what makes
    the rest of this -- and of :class:`~synplan.chem.reaction.routes.route.Route`
    -- a lookup rather than a guess. Canonicalisation keeps atom mapping.
    """
    reader = RouteTreeReader()
    reader.molecule(route_json)
    if reader.uncanonical:
        logger.warning(
            "%d route molecule(s) could not be canonicalised and were read as the "
            "file wrote them",
            reader.uncanonical,
        )
    return RouteRead(tuple(reader.steps), tuple(reader.unresolved), reader.uncanonical)


def route_tree(target, source_of, purchasable, step_fields) -> "RouteNode | None":
    """Unfold a route into one v1 JSON tree, starting from the molecule it makes.

    ``source_of(molecule, consumer)`` answers the only question the callers
    answer differently: which step makes this molecule, and which of that step's
    products it is. ``None`` means nothing makes it -- a starting material. A
    step with no usable product gives ``None`` back in its place, which the drop
    guard in :func:`make_json` reports.

    :param purchasable: ``(molecule, key, is_leaf) -> bool``.
    :param step_fields: ``step_id -> (mapped_smiles, extra node keys)``.
    """

    def mol_node(molecule, consumer):
        source = source_of(molecule, consumer)
        if source is None:
            key = molecule_key(molecule)
            leaf = {
                "type": "mol",
                "smiles": key,
                "in_stock": not molecule.meta.get("assumed_trivial", False)
                and purchasable(molecule, key, True),
            }
            if "assumed_trivial" in molecule.meta:
                leaf["assumed_trivial"] = molecule.meta["assumed_trivial"]
            if "selected_stock" in molecule.meta:
                leaf["selected_stock"] = dict(molecule.meta["selected_stock"])
            return leaf
        step_id, reaction, product = source
        if product is None:
            return None
        key = molecule_key(product)
        return {
            "type": "mol",
            "smiles": key,
            "children": [reaction_node(step_id, reaction)],
            "in_stock": purchasable(product, key, False),
        }

    def reaction_node(step_id, reaction):
        smiles, extra = step_fields(step_id)
        return {
            "type": "reaction",
            "smiles": smiles,
            # a reaction SMILES does not keep its container's molecule order, so
            # the reader pairs children with reactants by key rather than by
            # position; writing them in that order is what makes the file stable
            "children": sorted(
                (mol_node(molecule, step_id) for molecule in reaction.reactants),
                key=lambda child: (child or {}).get("smiles", ""),
            ),
            **extra,
        }

    return mol_node(target, None)


def make_dict(routes_json):
    """
    routes_json : dict or list of tree-dicts as produced by make_json()

    Returns a dict mapping each route index (0, 1, …) to a sub-dict
    of {new_step_id: ReactionContainer}, where the step IDs run
    from the earliest reaction (0) up to the final (max).
    """
    routes_dict = {}

    # Normalize to iterable of (route_idx, tree)
    if isinstance(routes_json, dict):
        items = ((int(k), v) for k, v in routes_json.items())
    else:
        items = enumerate(routes_json)

    for route_idx, tree in items:
        try:
            routes_dict[int(route_idx)] = _collect_reactions(tree)
        except Exception as e:
            logger.warning("Error processing route %s: %s", route_idx, e)

    return routes_dict


def read_routes_json(file_path="routes.json", to_dict=False, *, as_routes=False):
    """Read a v1 routes file: raw trees, ``{route: {step: Reaction}}``, or routes.

    :param to_dict: Hand back the legacy ``{route_id: {step_id: Reaction}}``.
    :param as_routes: Hand back :class:`~synplan.chem.reaction.routes.route.Route`
        objects -- the file's own steps and stock verdicts, with no search behind
        them.
    """
    if to_dict and as_routes:
        raise ValueError("read_routes_json returns one shape: to_dict or as_routes")
    with open(file_path) as file:
        routes_json = json.load(file)
    if to_dict:
        return make_dict(routes_json)
    if as_routes:
        # local: Route is built on this module, so it cannot be imported at the top
        from synplan.chem.reaction.routes.route import Route

        trees = routes_json.values() if isinstance(routes_json, dict) else routes_json
        return [Route.from_json(route_tree) for route_tree in trees]
    return routes_json


class RouteProducers:
    """Index the products of a legacy route and resolve their consumers."""

    def __init__(self, steps):
        self.steps = steps
        self.target = steps[max(steps)].products[0]
        self.target_atoms = set(self.target)
        self.products = {}
        for step_id, reaction in steps.items():
            for product in reaction.products:
                self.products.setdefault(molecule_key(product), []).append(step_id)

    def source_of(self, molecule, consumer):
        """Find the earlier step that supplies this reactant occurrence."""
        prior = [
            producer
            for producer in self.products.get(molecule_key(molecule), ())
            if consumer is None or producer < consumer
        ]
        if not prior:
            return None
        if consumer is not None and len(prior) > 1:
            return self.resolve_duplicate(molecule, consumer, prior)
        step_id = max(prior)
        reaction = self.steps[step_id]
        # Prefer molecule identity, then a product sharing mapped target atoms.
        candidates = chain(
            (p for p in reaction.products if p == molecule),
            (p for p in reaction.products if self.target_atoms & set(p)),
        )
        product = next(candidates, None)
        return step_id, reaction, product

    def resolve_duplicate(self, molecule, consumer, prior):
        """Resolve a repeated intermediate or report an ambiguous producer."""
        matches = self.match_occurrence(molecule, consumer, prior)
        if len(matches) == 1:
            sid, product = matches[0]
            return sid, self.steps[sid], product
        logger.warning(
            "Ambiguous producers %s for %s at step %s",
            prior,
            molecule,
            consumer,
        )
        return None, None, None

    def match_occurrence(self, molecule, consumer, prior):
        """Resolve equal intermediates by object identity then atom-map occurrence."""
        # A symmetric coupling can consume two copies of the same
        # intermediate. A shared product object identifies its branch.
        linked = []
        mapped = defaultdict(list)
        for sid in dict.fromkeys(prior):
            for product in self.steps[sid].products:
                if product is molecule:
                    linked.append((sid, product))
                elif product == molecule:
                    mapped[frozenset(product)].append((sid, product))

        matches = linked or mapped.get(frozenset(molecule), [])
        return matches or self.match_remaining_occurrence(molecule, consumer, mapped)

    def match_remaining_occurrence(self, molecule, consumer, mapped):
        # Independently parsed steps can share atom maps. With local
        # numbering we need one unmatched reactant and one product left.
        siblings = [
            frozenset(m) for m in self.steps[consumer].reactants if m == molecule
        ]
        if sum(ids not in mapped for ids in siblings) != 1:
            return []
        return [match for ids in mapped.keys() - set(siblings) for match in mapped[ids]]


def reaction_fields(reaction, route_metadata, step_id):
    """Serialize a reaction and merge per-step metadata over reaction metadata."""
    extra = {}
    metadata = dict(reaction.meta)
    if metadata:
        extra["meta"] = metadata
    if route_metadata and step_id in route_metadata:
        fields = dict(route_metadata[step_id])
        metadata.update(fields.pop("meta", {}))
        extra.update(fields)
        if metadata:
            extra["meta"] = metadata
    return mapped_smiles(reaction), extra


def attach_tree_metadata(tree_node, tree, route_id):
    """Attach the search's route assessment, provenance and stereo verdict."""
    assessed_route = getattr(tree, "assessed_routes", {}).get(route_id)
    if assessed_route is not None and assessed_route.assessment is not None:
        from copy import deepcopy
        from dataclasses import asdict

        from synplan.chem.reaction.routes.route import Route

        tree_node["assessment"] = deepcopy(assessed_route.assessment)
        tree_node["provenance"] = asdict(Route.from_tree(tree, route_id).provenance)
    summary = getattr(getattr(tree, "nodes", {}).get(route_id), "stereo_summary", None)
    if summary:
        tree_node["stereo"] = summary
        tree_node["stereo_status"] = summary["stereo_status"]
        tree_node["connectivity_solved"] = tree.nodes[route_id].is_terminal()
        tree_node["selectivity_evidence_status"] = summary[
            "selectivity_evidence_status"
        ]


class RouteTreeExporter:
    """Build v1 nodes with consistent stock and rule metadata from a search."""

    def __init__(self, tree, route_metadata, building_blocks):
        self.tree = tree
        self.route_metadata = route_metadata
        self.building_blocks = building_blocks
        if tree is not None and building_blocks is None:
            self.building_blocks = getattr(tree, "building_blocks", None)

    def step_metadata(self, route_id):
        metadata = (
            self.route_metadata.get(route_id)
            if self.route_metadata is not None
            else None
        )
        if metadata is None and self.tree is not None:
            return self.tree.step_metadata(route_id)
        return metadata

    def purchasable(self, molecule, key, leaf):
        return _purchasable(key, molecule, self.building_blocks, leaf)

    def build(self, route_id, steps):
        metadata = self.step_metadata(route_id)
        try:
            producers = RouteProducers(steps)
        except Exception as error:
            logger.warning("Error processing route %s: %s", route_id, error)
            return None

        node = route_tree(
            producers.target,
            producers.source_of,
            self.purchasable,
            lambda step_id: reaction_fields(steps[step_id], metadata, step_id),
        )
        if node is not None and self.tree is not None:
            attach_tree_metadata(node, self.tree, route_id)
        if route_tree_has_null_node(node):
            logger.warning(
                "Dropping malformed route %s from export: route tree contains a "
                "null node (multiple molecules in one node / malformed route node).",
                route_id,
            )
            return None
        return node

    def valid_routes(self, routes_dict):
        for route_id, steps in routes_dict.items():
            if steps:
                node = self.build(route_id, steps)
                if node is not None:
                    yield route_id, node


def _make_json_v1(
    routes_dict,
    keep_ids=True,
    tree: "Tree | None" = None,
    route_metadata: dict[int, dict[int, dict[str, Any]]] | None = None,
    building_blocks: frozenset[str] | set[str] | BuildingBlockCatalogue | None = None,
):
    """Assemble legacy reaction maps into v1 route trees, skipping malformed routes.

    Explicit per-route step metadata overrides metadata derived from the tree.
    """
    exporter = RouteTreeExporter(tree, route_metadata, building_blocks)
    valid = exporter.valid_routes(routes_dict)
    if keep_ids:
        return {int(route_id): node for route_id, node in valid}
    return [node for _, node in valid]


def build_route_trees(
    routes_dict,
    keep_ids: bool = True,
    tree: "Tree | None" = None,
    route_metadata: dict[int, dict[int, dict[str, Any]]] | None = None,
    *,
    strict: bool = False,
    building_blocks: frozenset[str] | set[str] | BuildingBlockCatalogue | None = None,
    min_mol_size: int = 6,
) -> RouteExportResult:
    """Build v1 route trees with explicit diagnostics for skipped routes."""

    route_trees = _make_json_v1(
        routes_dict,
        keep_ids=True,
        tree=tree,
        route_metadata=route_metadata,
        building_blocks=building_blocks,
    )
    diagnostics = tuple(
        RouteDiagnostic(
            route_id=route_id,
            stage="route_tree_export",
            message="Route could not be represented as a valid v1 route tree",
        )
        for route_id, steps in routes_dict.items()
        if steps and int(route_id) not in route_trees
    )
    if strict and diagnostics:
        raise RouteExportError(diagnostics)
    routes = route_trees if keep_ids else list(route_trees.values())
    return RouteExportResult(routes=routes, diagnostics=diagnostics)


def make_json(
    routes_dict,
    keep_ids: bool = True,
    tree: "Tree | None" = None,
    route_metadata: dict[int, dict[int, dict[str, Any]]] | None = None,
    *,
    strict: bool = False,
    building_blocks: frozenset[str] | set[str] | BuildingBlockCatalogue | None = None,
    min_mol_size: int = 6,
):
    """Convert routes into v1 JSON trees.

    ``keep_ids=True`` returns a route-id mapping; ``False`` returns a list.
    Use :func:`build_route_trees` when callers need skipped-route diagnostics.
    """

    return build_route_trees(
        routes_dict,
        keep_ids=keep_ids,
        tree=tree,
        route_metadata=route_metadata,
        strict=strict,
        building_blocks=building_blocks,
    ).routes


def write_routes_json(
    routes,
    file_path,
    tree: "Tree | None" = None,
    route_metadata: dict[int, dict[int, dict[str, Any]]] | None = None,
    *,
    strict: bool = False,
) -> RouteExportResult:
    """Serialize v1 route trees and return export diagnostics.

    :param routes: An iterable of :class:`~synplan.chem.reaction.routes.route.Route`
        -- each writes itself, and the file keys them by position -- or the
        legacy ``{route_id: {step_id: Reaction}}`` mapping, whose keys are tree
        node ids when ``tree`` is given.
    :param tree: The search behind a *mapping* of routes, for per-step rule
        metadata. A ``Route`` already carries its own.
    """

    if isinstance(routes, dict):
        result = build_route_trees(
            routes,
            tree=tree,
            route_metadata=route_metadata,
            strict=strict,
        )
    else:
        if tree is not None or route_metadata is not None:
            raise TypeError(
                "tree= and route_metadata= describe the {route_id: {step_id: "
                "Reaction}} form; a Route already carries its step origins"
            )
        result = RouteExportResult(
            routes={index: route.to_json() for index, route in enumerate(routes)},
            diagnostics=(),
        )
    with open(file_path, "w") as f:
        json.dump(result.routes, f, indent=2)
    return result


__all__ = [
    "RouteRead",
    "build_route_trees",
    "make_dict",
    "make_json",
    "read_route_tree",
    "read_routes_json",
    "write_routes_json",
]
