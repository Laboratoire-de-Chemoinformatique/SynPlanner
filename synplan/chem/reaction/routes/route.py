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
from synplan.chem.reaction import Reaction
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
    RouteLayout,
    draw_route,
    draw_route_report_variants,
    draw_route_variants,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Reversible, Sequence

    from chython.containers import MoleculeContainer, ReactionContainer

    from synplan.chem.reaction.routes.contracts import RouteCGRBuildResult, RouteNode
    from synplan.chem.reaction.routes.representation.container import RouteCGRContainer
    from synplan.mcts.node import Node
    from synplan.mcts.tree import Tree

__all__ = [
    "Conditions",
    "MoleculePosition",
    "Route",
    "RouteProvenance",
    "Step",
    "StepOrigin",
]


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


def _search_reaction(before: Node, after: Node) -> Reaction:
    """Keep the reactor's molecule identities, coordinates and local evidence."""
    return Reaction(
        [x.molecule for x in after.new_precursors],
        [before.curr_precursor.molecule],
        meta={
            **after.rma_metadata(),
            "stereo_events": list(after.stereo_events),
            "stereo_obligations": list(after.stereo_obligations.local)
            if after.stereo_obligations is not before.stereo_obligations
            else [],
            "stereo_evidence": list(after.stereo_evidence),
            "selectivity_evidence_status": "not_evaluated",
        },
    )


def _synthesis_order(
    node_ids: Reversible[int], reconstructed: Route | None
) -> Iterator[tuple[int, Step | None]]:
    """Pair each source node with its saved chemistry, in legacy export order.

    A fresh search path runs backwards. A stereo reconstruction has already
    grouped the branches, so its origins, not path positions, identify nodes.
    """
    if reconstructed is None:
        for node_id in reversed(node_ids):
            yield node_id, None
    else:
        path = set(node_ids)
        for step in reconstructed.steps:
            source_id = step.origin.tree_node_id
            if source_id not in path:
                # Never borrow evidence from a sibling route in the same tree.
                raise KeyError(source_id)
            yield source_id, step


def tree_steps(tree: Tree, node_id: int) -> Iterator[Step]:
    """Bind chemistry and current node evidence *before* Route linearises them."""
    reconstructed = getattr(tree.nodes[node_id], "reconstructed_route", None)
    path = tree.route_node_ids(node_id)[1:]
    for source_id, saved in _synthesis_order(path, reconstructed):
        node = tree.nodes[source_id]
        reaction = (
            saved.reaction
            if saved is not None
            else _search_reaction(tree.nodes[tree.parents[source_id]], node)
        )
        yield Step(
            reaction,
            reaction.products[0],
            StepOrigin(node.rule_key, node.rule_source, node.rule_id, source_id),
            forward_prediction=deepcopy(node.forward_prediction),
        )


def tree_step_metadata(tree: Tree, node_id: int) -> dict[int, dict]:
    """Project the same order for dict exporters without constructing reactions."""
    details = tree.route_details(node_id).get("steps", [])
    by_node = {detail["node_id"]: detail for detail in details}
    reconstructed = getattr(tree.nodes[node_id], "reconstructed_route", None)
    result = {}
    for index, (source_id, _) in enumerate(_synthesis_order(by_node, reconstructed)):
        detail = by_node[source_id]
        fields = {
            "step_id": index,
            "tree_node_id": source_id,
            "rule_id": detail.get("rule_id"),
            "rule_source": detail.get("rule_source"),
            "rule_key": detail.get("rule_key"),
        }
        prediction = tree.nodes[source_id].forward_prediction
        if prediction is not None:
            fields["meta"] = {"forward_prediction": prediction}
        result[index] = fields
    # Legacy consumers also see the dict's insertion order, target first.
    return dict(reversed(result.items()))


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
        try:
            likelihood = tree.route_log_likelihood(node_id)
        except ValueError:
            # Old records and curated rules have no policy probability.
            likelihood = None
        route = cls(
            steps=tuple(tree_steps(tree, node_id)),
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
        *,
        layout: RouteLayout = "tree",
        compact: bool = True,
        collapse_identical_branches: bool = False,
        box_pad: float | None = None,
        row_gap: float | None = None,
        col_gap: float | None = None,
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
        :param layout: Draw a layered tree or wrap the route across snake rows.
        :param compact: Reduce padding/gaps and pack branches without shrinking molecules.
        :param collapse_identical_branches: Draw matching sibling precursor subtrees
            once and label their multiplicity. Applies to tree and snake layouts.
        :param box_pad: Optional pixel padding inside boxes, overriding the preset.
        :param row_gap: Optional pixel gap between subtrees, overriding the preset.
        :param col_gap: Optional pixel gap between columns, overriding the preset.
        """

        svg = draw_route(
            self.steps,
            self._unresolved_leaves(),
            align=align,
            layouts=layouts,
            prices=prices,
            layout=layout,
            compact=compact,
            collapse_identical_branches=collapse_identical_branches,
            box_pad=box_pad,
            row_gap=row_gap,
            col_gap=col_gap,
        )
        return self._svg_document(svg, standalone)

    def svg_variants(
        self,
        align: bool = True,
        standalone: bool = True,
        layouts: Layouts = None,
        prices: Prices = None,
        *,
        collapse_identical_branches: bool = False,
    ) -> dict[tuple[RouteLayout, bool], str]:
        """Draw tree and snake views at both spacings, sharing molecular depictions.

        Each view is keyed by its layout name and compact flag. Set
        ``standalone=False`` to embed the drawings on a page with shared definitions.
        """
        variants = draw_route_variants(
            self.steps,
            self._unresolved_leaves(),
            align=align,
            layouts=layouts,
            prices=prices,
            collapse_identical_branches=collapse_identical_branches,
        )
        return {
            key: self._svg_document(svg, standalone) for key, svg in variants.items()
        }

    def _svg_report_variants(self, *, layouts: Layouts = None, prices: Prices = None):
        """Embedded report views, with a second set for routes with repeated branches."""
        return draw_route_report_variants(
            self.steps, self._unresolved_leaves(), layouts=layouts, prices=prices
        )

    def _unresolved_leaves(self) -> tuple[MoleculeContainer, ...]:
        if not self.unresolved:
            return ()
        return tuple(
            leaf for leaf in self.leaves() if molecule_key(leaf) in self.unresolved
        )

    @staticmethod
    def _svg_document(svg: str, standalone: bool) -> str:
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

        stock = frozenset(molecule_key(leaf) for leaf in self.leaves())
        stock -= self.unresolved
        target = self.target

        if reconcile_atom_mapping:
            result = build_route_cgr(
                {0: self.reactions_dict}, 0, include_reactions=True
            )
            if not result.ok:
                raise _composition_error(result)
            reactions = dict(result.reactions_dict)
            # Composition rewrites every step: it renumbers them onto one atom
            # numbering and hands back the by-products the search's steps left
            # out. Neither the objects nor the numbering survive, so the link
            # falls back to spelling, the way a route read out of a file is
            # linked -- an earlier step that makes what this one consumes.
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
                """Which earlier step makes ``mol`` -- by the atoms they share.

                Composition numbers every step onto one graph, so the step whose
                product is built from these atoms is the one that made it. Two
                steps making the same molecule are still two steps, and spelling
                could not tell them apart.
                """
                atoms = frozenset(mol)
                shared, index = max(
                    (
                        (len(atoms & frozenset(product)), earlier)
                        for earlier, product in products.items()
                        if (consumer is None or earlier < consumer) and product == mol
                    ),
                    default=(0, None),
                )
                if not shared:
                    return None
                return index, reactions[index], products[index]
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

    def route_cgr(self, preserve_transient_bonds: bool = True) -> RouteCGRContainer:
        """Compose the route's condensed graph.

        The container draws itself (``.depict()``), hashes (``route_cgr_hash``),
        reduces to a strategic-bond CGR (``compose_sb_cgr``) and pickles safely,
        so hold the result if you need it twice -- this does not cache.

        :raises ValueError: carrying the ``RouteDiagnostic`` when composition
            fails. Callers wanting the diagnostic without an exception call
            ``build_route_cgr`` themselves.
        """

        result = build_route_cgr({0: self.reactions_dict}, 0, preserve_transient_bonds)
        if not result.ok:
            raise _composition_error(result)
        return result.cgr
