"""One synthesis route, detached from the tree that found it.

Structure is carried by object identity: the product of one step *is* the
matching reactant of the next. Nothing here re-derives which step feeds which
from SMILES.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from enum import Enum
from math import fsum
from typing import TYPE_CHECKING, Any, Literal

from chython import inchi_key

from synplan.chem.building_blocks import (
    BuildingBlockCatalogue,
)
from synplan.chem.reaction.routes.io.json import read_route_tree, route_tree
from synplan.chem.reaction.routes.representation.route_cgr import build_route_cgr
from synplan.chem.reaction.routes.traversal import (
    linearise,
    root_step,
    steps_by_product,
)
from synplan.chem.utils import mapped_smiles, molecule_key
from synplan.utils.routedraw import (
    ARROW_DEFS,
    ROUTE_CSS,
    Layouts,
    Prices,
    draw_route,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from chython.containers import MoleculeContainer, ReactionContainer

    from synplan.chem.reaction.routes.contracts import RouteCGRBuildResult, RouteNode
    from synplan.chem.reaction.routes.representation.container import RouteCGRContainer
    from synplan.mcts.tree import Tree

__all__ = [
    "Conditions",
    "MoleculePosition",
    "Route",
    "RouteProvenance",
    "Step",
    "StepOrigin",
    "get_routes_by_id",
]


def get_routes_by_id(tree: Tree) -> dict[int, Route]:
    """Return winning routes keyed by terminal node ID, best search score first."""
    return {route.provenance.tree_node_id: route for route in tree.routes()}


class MoleculePosition(str, Enum):
    """Where a molecule sits in a route. Not whether it can be bought.

    Named for the molecule, because the prefix says what the value is about and
    because a bare ``Position`` would fight the step number, also a position.
    """

    TARGET = "target"
    INTERMEDIATE = "intermediate"
    LEAF = "leaf"

    __str__ = str.__str__


@dataclass(frozen=True)
class StepOrigin:
    """Where a step came from in the search.

    Named for the step, so an instance in hand says what it describes without
    any memory of where it was read from.
    """

    rule_key: str | None = None
    rule_source: str | None = None
    rule_id: int | None = None
    tree_node_id: int | None = None


@dataclass(frozen=True)
class Conditions:
    """Reaction conditions. ``source`` is mandatory so a prediction never reads
    as a literature value."""

    source: Literal["predicted", "literature", "manual"]


@dataclass(frozen=True)
class RouteProvenance:
    """The run that produced the route, not the route itself.

    Named for the route: bare ``Provenance`` did not say whether it described a
    step or the whole route, and it describes the run behind the whole route.

    :param uncanonical: How many molecules a file the route was read from spelled
        in a way chython cannot canonicalise. They are kept as written, so the
        route is whole; the count is what says the file was.
    """

    search_score: float | None = None
    tree_node_id: int | None = None
    uncanonical: int = 0
    policy_log_likelihood: float | None = None


@dataclass(frozen=True)
class Step:
    """One disconnection.

    :param reaction: The reaction as it is run in the lab.
    :param product: The molecule this step disconnects. One of
        ``reaction.products``, by identity -- never a copy, never a guess at
        which product the route cares about.
    :param forward_prediction: Optional stereo-free product-recovery annotation;
        kept on the step rather than in a potentially shared reaction container.
    """

    reaction: ReactionContainer
    product: MoleculeContainer
    origin: StepOrigin | None = None
    conditions: Conditions | None = None
    forward_prediction: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not any(self.product is mol for mol in self.reaction.products):
            raise ValueError(f"{self.product} is not a product of {self.reaction}")

    def __repr__(self) -> str:
        return f"<Step {self.reaction}>"


def _composition_error(result: RouteCGRBuildResult) -> ValueError:
    """A ValueError carrying the failed composition's ``RouteDiagnostic``."""

    error = ValueError(f"RouteCGR composition failed: {result.diagnostic.message}")
    error.diagnostic = result.diagnostic
    return error


def _leaves(steps: Sequence[Step]) -> tuple[MoleculeContainer, ...]:
    """Every reactant no step produces, in step order."""

    made = steps_by_product(steps)
    out, seen = [], set()
    for step in steps:
        for mol in step.reaction.reactants:
            if id(mol) not in made and id(mol) not in seen:
                seen.add(id(mol))
                out.append(mol)
    return tuple(out)


def _origin(metadata: dict[str, Any]) -> StepOrigin:
    return StepOrigin(
        rule_key=metadata.get("rule_key"),
        rule_source=metadata.get("rule_source"),
        rule_id=metadata.get("rule_id"),
        tree_node_id=metadata.get("tree_node_id"),
    )


@dataclass(frozen=True)
class Route:
    """A single retrosynthetic route: its steps, its verdict, and nothing else.

    Holds plain data only, so it outlives the :class:`~synplan.mcts.tree.Tree`
    that produced it and survives pickling. Detached it never re-decides which
    leaves are purchasable: whoever built it already knew.

    Construction re-linearises the steps (:func:`linearise`), so position is the
    single ordering: ``steps[i]`` is the disconnection carrying the disc numbered
    ``i + 1`` in the drawing, and ``steps[-1]`` cuts the target.

    :param steps: The route's steps, in any topological order.
    :param unresolved: :func:`molecule_key` of the leaves that are not
        purchasable -- the whole stored verdict. Empty on a solved route.
    :param provenance: Where the route came from -- the search run behind it, or
        what reading it out of a file turned up.
    :param assessment: Optional post-search route scores, separate from provenance.
    """

    steps: tuple[Step, ...]
    unresolved: frozenset[str] = frozenset()
    provenance: RouteProvenance | None = None
    stereo: dict[str, Any] | None = None
    assessment: dict[str, Any] | None = None
    atom_mapping_contract: str | None = None

    def __post_init__(self) -> None:
        if not self.steps:
            raise ValueError("a route needs at least one step")
        order = linearise(self.steps)
        object.__setattr__(self, "steps", tuple(self.steps[i] for i in order))
        object.__setattr__(self, "unresolved", frozenset(self.unresolved))

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------

    @classmethod
    def from_tree(cls, tree: Tree, node_id: int) -> Route:
        """Pull the route ending at ``node_id`` out of ``tree``.

        The node's ``precursors_to_expand`` is the search's own list of leaves it
        could not buy, so the verdict is read, not recomputed.

        :raises KeyError: if ``node_id`` is not in the tree.
        """

        if node_id not in tree.nodes:
            raise KeyError(node_id)
        assessed_route = getattr(tree, "assessed_routes", {}).get(node_id)
        metadata = tree.step_metadata(node_id)
        try:
            likelihood = tree.route_log_likelihood(node_id)
        except ValueError:
            # Old records and curated rules have no policy probability.
            likelihood = None
        reconstructed = getattr(tree.nodes[node_id], "reconstructed_route", None)
        steps = tuple(
            Step(
                reaction,
                reconstructed.steps[index].product
                if reconstructed is not None
                else reaction.products[0],
                _origin(metadata.get(index, {})),
                forward_prediction=deepcopy(
                    metadata.get(index, {}).get("meta", {}).get("forward_prediction")
                ),
            )
            for index, reaction in enumerate(tree.synthesis_route(node_id))
        )
        route = cls(
            steps=steps,
            atom_mapping_contract=getattr(tree, "atom_mapping_contract", None),
            unresolved=frozenset(
                molecule_key(precursor.molecule)
                for precursor in tree.nodes[node_id].precursors_to_expand
            ),
            provenance=RouteProvenance(
                search_score=tree.route_score(node_id),
                tree_node_id=node_id,
                policy_log_likelihood=likelihood,
            ),
            stereo=deepcopy(getattr(tree.nodes[node_id], "stereo_summary", None)),
            assessment=deepcopy(assessed_route.assessment)
            if assessed_route is not None
            else None,
        )
        if route.stereo is None:
            from synplan.chem.stereo_evidence import route_stereo_summary

            node = tree.nodes[node_id]
            from synplan.chem.stereo import has_stereo

            status = "pending"
            if node.is_terminal() and not any(
                has_stereo(m) for s in route for m in s.reaction.molecules()
            ):
                status = "fulfilled"
            if getattr(getattr(tree, "config", None), "stereo_mode", None) == "off":
                status = "not_assessed"
            route = replace(
                route,
                stereo=route_stereo_summary(
                    route,
                    original_target=getattr(tree, "original_target", route.target),
                    status=status,
                    obligations=getattr(node, "stereo_obligations", ()),
                ),
            )
        if getattr(getattr(tree, "config", None), "stereo_mode", None) == "off":
            route.stereo["search_mode"] = "off"
            route.stereo["basis"] = "connectivity_only"
        return route

    @classmethod
    def from_reactions(cls, reactions: Sequence[ReactionContainer]) -> Route:
        """Link a flat reaction sequence in synthetic order.

        A CSV has no designated target field, so the first product of its final
        step is the target. For other steps, the consuming reactant identifies
        the product. Atom-map overlap distinguishes repeated intermediates.
        """
        from synplan.chem.reaction.routes.io.json import align_linked_product

        steps = []
        available = []
        for original in reversed(reactions):
            reaction = original.copy()
            if steps:
                matches = [
                    (len(set(product) & set(consumer)), index, product)
                    for product in reaction.products
                    for index, consumer in enumerate(available)
                    if product == consumer
                ]
                if not matches:
                    raise ValueError(f"No consuming step for products of {reaction}")
                overlap, index, product = max(matches, key=lambda item: item[0])
                if sum(score == overlap for score, _, _ in matches) > 1:
                    raise ValueError(
                        f"Ambiguous consuming step for products of {reaction}"
                    )
                consumer = available.pop(index)
                align_linked_product(reaction, product, consumer)
                product = consumer
            else:
                product = reaction.products[0]
            steps.append(Step(reaction, product))
            available.extend(reaction.reactants)
        return cls(tuple(reversed(steps)))

    @classmethod
    def from_routecgr(cls, route_cgr: RouteCGRContainer) -> Route:
        """Recover the route leading to the designated target of a full RouteCGR.

        Keep whole product fragments containing at least one target atom and all
        reactants of those steps. Preparations contributing no target atom are
        omitted. The raw decoder retains all product fragments.

        Older RouteCGRs without target markers require a single final product.
        Search provenance and stock information are not encoded in the graph.
        """
        from chython.containers import ReactionContainer

        from synplan.chem.reaction.routes.representation.deconvolution import (
            reactions_from_route_cgr,
        )

        steps = reactions_from_route_cgr(route_cgr)
        final = steps[max(steps)]
        target_maps = {
            n
            for n, atom in route_cgr.atoms()
            if getattr(atom, "route_target_atom", False)
        }
        if not target_maps:
            if len(final.products) != 1:
                raise ValueError(
                    "RouteCGR has multiple final products and no designated target. "
                    "Recompose it from the original Route."
                )
            target_maps = set(final.products[0])

        reactions = []
        for reaction in steps.values():
            products = [
                mol for mol in reaction.products if not target_maps.isdisjoint(mol)
            ]
            if reaction is final:
                # The decoder may split a target salt into disconnected components.
                if {n for mol in products for n in mol} != target_maps:
                    raise ValueError(
                        "Final products disagree with the RouteCGR target atom maps."
                    )
                target = products[0]
                for fragment in products[1:]:
                    target = target.union(fragment)
                products = [target]
            if products:
                reactions.append(
                    ReactionContainer(reaction.reactants, products, reaction.reagents)
                )
        return cls.from_reactions(reactions)

    @classmethod
    def from_json(cls, route_json: RouteNode) -> Route:
        """Rebuild a route from one v1 JSON route tree.

        Each leaf carries the verdict of the molecule node it was read from, so
        the exported verdict is reproduced rather than re-decided against a stock
        the file does not carry. Optional root-level provenance and assessment
        survive round trips. Legacy files without provenance retain only what
        the read itself found out.
        """

        parsed = read_route_tree(route_json)
        provenance = route_json.get("provenance", {})
        steps = tuple(
            Step(
                reaction,
                product,
                _origin(metadata),
                forward_prediction=deepcopy(
                    reaction.meta.pop("forward_prediction", None)
                ),
            )
            for reaction, product, metadata in parsed.steps
        )
        return cls(
            steps=steps,
            unresolved=frozenset(molecule_key(mol) for mol in parsed.unresolved),
            provenance=RouteProvenance(
                search_score=provenance.get("search_score"),
                tree_node_id=provenance.get("tree_node_id"),
                policy_log_likelihood=provenance.get("policy_log_likelihood"),
                uncanonical=max(parsed.uncanonical, provenance.get("uncanonical", 0)),
            ),
            stereo=deepcopy(route_json.get("stereo")),
            assessment=deepcopy(route_json.get("assessment")),
        )

    # ------------------------------------------------------------------
    # what the route is
    # ------------------------------------------------------------------

    @property
    def target(self) -> MoleculeContainer:
        """The molecule the route makes: the product no step consumes."""

        return self.steps[root_step(self.steps)].product

    def leaves(self) -> tuple[MoleculeContainer, ...]:
        """The starting materials -- every reactant no step produces."""

        return _leaves(self.steps)

    def _place(
        self, key: str, spelling: Callable[[MoleculeContainer], str]
    ) -> MoleculePosition | None:
        """``key`` against every molecule of the route, written by ``spelling``."""

        if key == spelling(self.target):
            return MoleculePosition.TARGET
        if any(key == spelling(leaf) for leaf in self.leaves()):
            return MoleculePosition.LEAF
        if any(key == spelling(step.product) for step in self.steps):
            return MoleculePosition.INTERMEDIATE
        return None

    def position(self, mol: MoleculeContainer) -> MoleculePosition:
        """Where ``mol`` sits in this route. Whether it can be bought is
        :attr:`unresolved`.

        A route's own molecules are canonical, so the lookup is by spelling and
        costs nothing. Only a molecule spelled some other way is normalised
        (:func:`molecule_key`) and looked up a second time.

        :raises KeyError: if the molecule is not in this route.
        """

        found = self._place(str(mol), str)
        if found is not None:
            return found
        key = molecule_key(mol)
        found = self._place(key, molecule_key)
        if found is None:
            raise KeyError(key)
        return found

    @property
    def solved(self) -> bool:
        """True when no leaf is unresolved."""

        from synplan.chem.stereo import has_stereo

        if self.stereo is None:
            return not self.unresolved and not any(
                has_stereo(m) for s in self.steps for m in s.reaction.molecules()
            )
        return not self.unresolved and (
            self.stereo_status == "fulfilled"
            or (
                self.stereo_status == "not_assessed"
                and self.stereo.get("search_mode") == "off"
            )
        )

    @property
    def connectivity_solved(self) -> bool:
        return not self.unresolved

    @property
    def stereo_status(self) -> str:
        from synplan.chem.stereo_evidence import route_context

        if self.stereo is None:
            return "not_assessed"
        if self.stereo.get("context") != route_context(self):
            return "needs_reassessment"
        return self.stereo["stereo_status"]

    @property
    def reactions_dict(self) -> dict[int, ReactionContainer]:
        """``{step index: reaction}`` -- the shape every dict-driven route API takes.

        ``{0: route.reactions_dict}`` is a ``routes_dict``, so this is the one
        adapter to ``build_route_cgr``, ``cluster_routes``, ``write_routes_csv``
        and friends. A projection: it drops which product each step disconnects.
        """

        return {index: step.reaction for index, step in enumerate(self.steps)}

    def calculate_cost(
        self,
        building_blocks: BuildingBlockCatalogue,
    ) -> dict[str, Any]:
        """Price terminal materials against a vendor-aware catalogue.

        Every leaf uses an explicitly compatible full record from its InChIKey
        bucket, honoring the material selected by route verification. Opposite
        isomers cannot substitute cheaper prices. Prices are raw price per
        gram, one molar equivalent per leaf occurrence, and 100% yield at every
        step.

        The result is JSON-compatible. It is calculated from the detached route
        and the supplied immutable catalogue; neither is mutated or retained.
        """

        target = self.target.copy()
        grouped: dict[str, tuple[MoleculeContainer, int]] = {}
        for leaf in self.leaves():
            leaf = leaf.copy()
            key = inchi_key(leaf)
            if key in grouped:
                molecule, equivalents = grouped[key]
                grouped[key] = molecule, equivalents + 1
            else:
                grouped[key] = leaf, 1

        rows: list[dict[str, Any]] = []
        missing: list[str] = []
        unpriced: list[str] = []
        priced_per_mol: list[float] = []

        for leaf_key, (leaf, equivalents) in grouped.items():
            leaf_smiles = str(leaf)
            molecular_weight = float(leaf.molecular_mass)
            from synplan.chem.building_blocks.stereo import (
                compatible_records,
                matches_selected,
            )

            diagnostics = []
            candidates = compatible_records(
                leaf,
                building_blocks,
                inchikey=leaf_key,
                diagnostics=diagnostics,
                match_stereo=(self.stereo or {}).get("search_mode") != "off",
            )
            selected = leaf.meta.get("selected_stock")
            if selected:
                candidates = tuple(
                    c for c in candidates if matches_selected(c, selected)
                )
            offer = min(
                (
                    (
                        float(source["ppg"]),
                        source["vendor"],
                        block.inchikey,
                        block.smiles,
                    )
                    for block in candidates
                    for source in block.sources
                    if source.get("ppg")
                ),
                default=None,
            )

            row: dict[str, Any] = {
                "smiles": leaf_smiles,
                "leaf_inchikey": leaf_key,
                "selected_inchikey": None,
                "selected_smiles": None,
                "equivalents": equivalents,
                "molecular_weight": molecular_weight,
                "vendor": None,
                "price_per_gram": None,
                "contribution_per_mol": None,
                "contribution_per_gram": None,
                "status": "missing",
                "stereo_diagnostics": diagnostics,
            }
            if not candidates:
                missing.append(leaf_smiles)
                rows.append(row)
                continue
            if offer is None:
                row["status"] = "unpriced"
                unpriced.append(leaf_smiles)
                rows.append(row)
                continue

            price, vendor, selected_key, selected_smiles = offer
            contribution = equivalents * molecular_weight * price
            priced_per_mol.append(contribution)
            row.update(
                {
                    "selected_inchikey": selected_key,
                    "selected_smiles": selected_smiles,
                    "vendor": vendor,
                    "price_per_gram": price,
                    "contribution_per_mol": contribution,
                    "status": "priced",
                }
            )
            rows.append(row)

        target_weight = float(target.molecular_mass)
        priced_cost_per_mol = fsum(priced_per_mol)
        priced_cost_per_gram = (
            priced_cost_per_mol / target_weight if target_weight > 0.0 else None
        )
        for row in rows:
            contribution = row["contribution_per_mol"]
            if contribution is not None and target_weight > 0.0:
                row["contribution_per_gram"] = contribution / target_weight

        complete = not missing and not unpriced
        return {
            "complete": complete,
            "cost_per_mol": priced_cost_per_mol if complete else None,
            "cost_per_gram": priced_cost_per_gram if complete else None,
            "priced_cost_per_mol": priced_cost_per_mol,
            "priced_cost_per_gram": priced_cost_per_gram,
            "cost_units": {
                "catalogue_price": "raw_price_per_gram",
                "cost_per_mol": "raw_price_units_per_mol",
                "cost_per_gram": "raw_price_units_per_gram_of_target",
            },
            "leaves": rows,
            "missing_leaves": missing,
            "unpriced_leaves": unpriced,
        }

    def __iter__(self) -> Iterator[Step]:
        """Steps, the deepest one first."""

        return iter(self.steps)

    def __len__(self) -> int:
        """Number of steps."""

        return len(self.steps)

    def __repr__(self) -> str:
        unresolved = len(self.unresolved)
        state = "solved" if not unresolved else f"unsolved ({unresolved} unresolved)"
        provenance = self.provenance or RouteProvenance()
        score = (
            "no score"
            if provenance.search_score is None
            else f"score {provenance.search_score:.3f}"
        )
        node_id = "-" if provenance.tree_node_id is None else provenance.tree_node_id
        return f"<Route {node_id}: {len(self)} steps, {state}, {score}>"

    # ------------------------------------------------------------------
    # drawing
    # ------------------------------------------------------------------

    def svg(
        self,
        align: bool = True,
        standalone: bool = True,
        layouts: Layouts = None,
        prices: Prices = None,
    ) -> str:
        """Draw the route as an SVG.

        Unresolved leaves take routedraw's ``oos`` role, which is the red one.

        :param align: Give every precursor its product's orientation.
        :param standalone: Inline ``ROUTE_CSS`` and ``ARROW_DEFS``. Turn it off
            for a page that carries one copy of both itself.
        :param layouts: Shared base geometries, keeping targets consistent across
            cards. Precursor copies align to their own product when ``align=True``.
        :param prices: Pill label and click payload per leaf id, drawn under the
            leaf's box. See :func:`~synplan.utils.routedraw.draw_route`.
        """

        unresolved: tuple[MoleculeContainer, ...] = ()
        if self.unresolved:  # nothing is in an empty set: do not key the leaves
            unresolved = tuple(
                leaf for leaf in self.leaves() if molecule_key(leaf) in self.unresolved
            )
        svg = draw_route(
            self.steps, unresolved, align=align, layouts=layouts, prices=prices
        )
        if not standalone:
            return svg
        head = svg.index(">") + 1
        return f"{svg[:head]}<defs>{ARROW_DEFS}</defs><style>{ROUTE_CSS}</style>{svg[head:]}"

    def _repr_svg_(self) -> str:
        """Render in a notebook."""

        return self.svg()

    # ------------------------------------------------------------------
    # serialisation
    # ------------------------------------------------------------------

    def to_json(self, *, reconcile_atom_mapping: bool = False) -> RouteNode:
        """Serialise to one v1 JSON route tree.

        The file's nesting is the route's own structure, so a multi-product step
        writes the product the route actually disconnects. Round trip keeps the
        steps, the per-step :class:`StepOrigin` and the leaf ``in_stock`` flags, and
        therefore :attr:`solved`. Optional provenance and assessment are written
        on the root node; 2D coordinates are omitted. Nothing is modified.

        :param reconcile_atom_mapping: Renumber atoms consistently across steps
            before writing. Off by default because it costs a full RouteCGR
            composition; turn it on when the JSON will later be re-composed into
            a RouteCGR, or the per-step-local numbering fuses distinct atoms.
        """

        reactions = self.reconciled_reactions() if reconcile_atom_mapping else None
        return self._to_json(reactions)

    def reconciled_reactions(self):
        """Return aligned steps for mapped CSV or JSON export."""
        result = build_route_cgr(
            self, include_reactions=True, reconcile_atom_mapping=True
        )
        if not result.ok:
            raise _composition_error(result)
        return result.reactions_dict

    def _to_json(self, reactions):
        stock = frozenset(molecule_key(leaf) for leaf in self.leaves())
        stock -= self.unresolved
        target = self.target

        if reactions is not None:
            # Reconciled intermediates share route-wide atom IDs across steps.
            products = {}
            for index, step in enumerate(self.steps):
                composed = next(
                    (p for p in reactions[index].products if p == step.product), None
                )
                if composed is None:
                    raise ValueError(
                        f"step {index} no longer makes {step.product} after composition"
                    )
                products[index] = composed
            target = products[root_step(self.steps)]

            def source_of(mol: MoleculeContainer, consumer: int | None):
                for index in reversed(
                    range(len(self.steps) if consumer is None else consumer)
                ):
                    product = products[index]
                    if set(product) == set(mol) and product == mol:
                        return index, reactions[index], product
                return None
        else:
            reactions = self.reactions_dict
            made = steps_by_product(self.steps)

            def source_of(mol: MoleculeContainer, consumer: int | None):
                """Which step makes ``mol`` -- read off identity, never re-derived."""
                index = made.get(id(mol))
                return (
                    None if index is None else (index, self.steps[index].reaction, mol)
                )

        def step_fields(index: int) -> tuple[str, dict[str, Any]]:
            step = self.steps[index]
            extra: dict[str, Any] = {}
            metadata = dict(step.reaction.meta)
            if step.forward_prediction is not None:
                metadata["forward_prediction"] = deepcopy(step.forward_prediction)
            if metadata:
                extra["meta"] = metadata
            if step.origin is not None:
                extra["tree_node_id"] = step.origin.tree_node_id
                extra["rule_id"] = step.origin.rule_id
                extra["rule_source"] = step.origin.rule_source
                extra["rule_key"] = step.origin.rule_key
            extra["step_id"] = index
            return mapped_smiles(reactions[index]), extra

        result = route_tree(
            target, source_of, lambda mol, key, leaf: key in stock, step_fields
        )
        if result is not None:
            if self.provenance is not None:
                result["provenance"] = asdict(self.provenance)
            if self.assessment is not None:
                result["assessment"] = deepcopy(self.assessment)
        if result is not None and self.stereo is not None:
            stereo_status = self.stereo_status
            result["stereo"] = {
                **deepcopy(self.stereo),
                "stereo_status": stereo_status,
            }
            result["connectivity_solved"] = self.connectivity_solved
            result["stereo_status"] = stereo_status
            result["selectivity_evidence_status"] = self.stereo.get(
                "selectivity_evidence_status", "not_evaluated"
            )
        return result

    # ------------------------------------------------------------------
    # representation
    # ------------------------------------------------------------------

    def route_cgr(
        self,
        preserve_transient_bonds: bool = True,
        *,
        reconcile_atom_mapping: bool | None = None,
    ) -> RouteCGRContainer:
        """Compose the route's condensed graph.

        The container draws itself (``.depict()``), hashes (``route_cgr_hash``),
        reduces to a strategic-bond CGR (``compose_sb_cgr``) and pickles safely,
        so hold the result if you need it twice -- this does not cache.

        :raises ValueError: carrying the ``RouteDiagnostic`` when composition
            fails. Callers wanting the diagnostic without an exception call
            ``build_route_cgr`` themselves.
        """

        result = build_route_cgr(
            self,
            preserve_transient_bonds,
            reconcile_atom_mapping=reconcile_atom_mapping,
        )
        if not result.ok:
            raise _composition_error(result)
        return result.cgr
