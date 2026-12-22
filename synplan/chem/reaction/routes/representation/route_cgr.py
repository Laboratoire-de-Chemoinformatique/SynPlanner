import logging
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import chain, islice
from typing import TYPE_CHECKING

from chython.containers import CGRContainer, MoleculeContainer, ReactionContainer

from synplan.chem.precursor import is_purchasable
from synplan.chem.reaction.routes.contracts import (
    RouteCGRBuildResult,
    RouteDiagnostic,
)
from synplan.chem.reaction.routes.representation.container import (
    enable_route_cgr_container,
)
from synplan.chem.reaction.routes.representation.state import (
    RouteDynamicBond,
    bond_key,
    route_atom,
    transient_bond,
)
from synplan.chem.reaction.routes.representation.stereo import (
    remap_source_cgr,
    snapshot,
)
from synplan.chem.stereo import has_stereo

if TYPE_CHECKING:
    from synplan.mcts.tree import Tree

logger = logging.getLogger(__name__)


def _next_atom_number(*containers):
    numbers = chain.from_iterable(container or () for container in containers)
    return max(0, max(numbers, default=0)) + 1


def find_next_atom_num(reactions: list):
    """Next free atom number across a list of reactions (back-compat helper).

    Composes each reaction to its CGR and returns one more than the largest
    atom index seen, mirroring the historical ``find_next_atom_num`` API.
    """
    return _next_atom_number(*(reaction.compose() for reaction in reactions))


def _route_order_depths(reactions):
    final_step = len(reactions) - 1
    reactant_atoms = [set(chain.from_iterable(r.reactants)) for r in reactions]
    product_atoms = [set(chain.from_iterable(r.products)) for r in reactions]
    depths = [0] * len(reactions)
    for idx in range(final_step, -1, -1):
        next_depths = [
            depths[next_idx]
            for next_idx in range(idx + 1, len(reactions))
            if product_atoms[idx] & reactant_atoms[next_idx]
        ]
        depths[idx] = min(next_depths, default=final_step - idx) + 1
    return depths


@dataclass
class RouteLabels:
    """Depth, chronology and original dynamic state of one atom or bond."""

    depths: set = field(default_factory=set)
    steps: set = field(default_factory=set)
    states: dict = field(default_factory=dict)

    def mark_change(self, depth, step):
        self.depths.add(depth)
        self.steps.add(step)


class RouteLabelBook:
    """Record all step labels and apply them to the accumulated CGR."""

    def __init__(self):
        self.atoms = defaultdict(RouteLabels)
        self.bonds = defaultdict(RouteLabels)

    def record(self, cgr, depth, step):
        for number, atom in cgr.atoms():
            labels = self.atoms[number]
            labels.states[step] = (
                atom.charge,
                atom.p_charge,
                atom.is_radical,
                atom.p_is_radical,
            )
            if getattr(atom, "is_dynamic", False):
                labels.mark_change(depth, step)

        self.record_bonds(cgr, depth, step)

    def record_bonds(self, cgr, depth, step):
        for first, second, bond in cgr.bonds():
            labels = self.bonds[bond_key(first, second)]
            labels.states[step] = (bond.order, bond.p_order)
            if bond.order != bond.p_order:
                for changed in (labels, self.atoms[first], self.atoms[second]):
                    changed.mark_change(depth, step)

    def add_transient_bonds(self, cgr):
        existing = {bond_key(first, second) for first, second, _ in cgr.bonds()}
        for first, second in sorted(self.bonds.keys() - existing):
            if cgr.has_atom(first) and cgr.has_atom(second):
                cgr.add_bond(first, second, transient_bond())

    def apply_atom_labels(self, cgr):
        for number in sorted(self.atoms):
            if not cgr.has_atom(number):
                continue
            labels = self.atoms[number]
            atom = route_atom(cgr.atom(number), labels.depths, labels.steps)
            cgr.replace_atom(number, atom)
            cgr.atom(number).route_atom_step_states = dict(labels.states)

    def bond_labels(self, first, second):
        labels = self.bonds.get(bond_key(first, second), RouteLabels())
        left = self.atoms.get(first, RouteLabels())
        right = self.atoms.get(second, RouteLabels())
        # For unchanged bonds, fall back to their atoms' shared or combined labels.
        depths = (
            labels.depths
            or (left.depths & right.depths)
            or (left.depths | right.depths)
        )
        steps = labels.steps or (left.steps & right.steps) or (left.steps | right.steps)
        return RouteLabels(depths, steps, labels.states)

    def apply_bond_labels(self, cgr):
        for first, second, bond in list(cgr.bonds()):
            labels = self.bond_labels(first, second)
            if not any((labels.depths, labels.steps, labels.states)):
                continue
            depth = min(labels.depths, default=None)
            if isinstance(bond, RouteDynamicBond):
                bond.route_order = depth
                bond.route_step_order = set(labels.steps)
            else:
                bond = RouteDynamicBond.from_bond(bond, depth, labels.steps)
                cgr.set_bond(first, second, bond)
            bond.route_bond_step_states = dict(labels.states)

    def apply(self, cgr, preserve_transient_bonds):
        if preserve_transient_bonds:
            self.add_transient_bonds(cgr)
        self.apply_bond_labels(cgr)
        self.apply_atom_labels(cgr)
        cgr.flush_cache()


def select_stereo_mapping(curr_prod, prod):
    """Select the first mapping while checking every viable stereo orientation."""
    from synplan.chem.mapping import bounded_mappings
    from synplan.chem.stereo import stereo_requirements

    requirements = stereo_requirements(curr_prod)
    candidates = bounded_mappings(curr_prod, prod)
    if not requirements:
        return next(candidates, None)

    from synplan.chem.reaction.routes.stereo import orientation_key

    matching = None
    orientation = None
    for candidate, translated in consistent_stereo_mappings(
        candidates, requirements, prod
    ):
        key = orientation_key(prod, translated, by_requirement=True)
        if orientation is not None and key != orientation:
            raise ValueError("ambiguous stereo correspondence requires reassessment")
        if matching is None:
            matching = candidate
        orientation = key
    return matching


def consistent_stereo_mappings(candidates, requirements, product):
    from synplan.chem.stereo import stereo_sign

    for candidate in candidates:
        translated = tuple(requirement.remap(candidate) for requirement in requirements)
        if all(stereo_sign(product, r) in (None, r.sign) for r in translated):
            yield candidate, translated


def get_clean_mapping(
    curr_prod: MoleculeContainer, prod: MoleculeContainer, reverse: bool = False
):
    """
    Get a 'clean' atom mapping between two molecules, avoiding conflicts.

    This function attempts to establish a mapping between the atoms of two
    MoleculeContainer objects (`curr_prod` and `prod`). It uses an internal
    mapping mechanism and then filters the result to create a "clean" mapping.
    The cleaning process specifically avoids adding entries to the mapping
    where the source and target indices are the same, or where the target
    index already exists as a source in the mapping with a different target.
    It also checks for potential conflicts based on the atom keys present
    in the original molecules.

    Args:
        curr_prod (MoleculeContainer): The first MoleculeContainer object.
        prod (MoleculeContainer): The second MoleculeContainer object.
        reverse (bool, optional): If True, the mapping is generated in the
                                  reverse direction (from `prod` to `curr_prod`).
                                  Defaults to False (mapping from `curr_prod` to `prod`).

    Returns:
        dict: A dictionary representing the clean atom mapping. Keys are atom
              indices from the source molecule, and values are the corresponding
              atom indices in the target molecule. Returns an empty dictionary
              if no mapping is found or if the initial mapping is empty.
    """
    dict_map = {}
    rr = select_stereo_mapping(curr_prod, prod)
    if rr is None:
        return dict_map

    curr_atoms = set(curr_prod)
    # Build mapping while checking for conflicts
    for key, value in rr.items():
        if key == value:
            continue
        if rr.get(value, key) != key:
            continue
        source, target = (value, key) if reverse else (key, value)
        if source in curr_atoms and target in curr_atoms:
            continue
        dict_map[source] = target

    return dict_map


def validate_molecule_components(curr_mol: MoleculeContainer, route_id: int):
    """
    Validate that a molecule has only one connected component.

    This function checks if a given MoleculeContainer object represents a
    single connected molecule or multiple disconnected fragments. It extracts
    the connected components and prints an error message if more than one
    component is found, indicating a potential issue with the molecule
    representation within a specific tree node.

    Args:
        curr_mol (MoleculeContainer): The MoleculeContainer object to validate.
        route_id (int): The ID of the tree route associated with this molecule,
                       used for reporting purposes in the error message.
    """
    new_rmol = [curr_mol.substructure(c) for c in curr_mol.connected_components]
    if len(new_rmol) > 1:
        logger.warning("Route %s: more than one molecule in one node", route_id)
        return 0

    return 1


def get_leaving_groups(products: list):
    """Extract leaving-group atom numbers from reaction products.

    The first product is treated as the main product. Atoms from every later
    product are collected as leaving-group atoms.

    Args:
        products: Product ``MoleculeContainer`` objects.

    Returns:
        Atom numbers from the leaving-group product fragments.
    """
    return list(chain.from_iterable(islice(products, 1, None)))


def process_first_reaction(first_react: ReactionContainer, tree: "Tree", route_id: int):
    """
    Process the first reaction in a retrosynthetic route and initialize the building block set.

    This function takes the first reaction in a route, iterates through its
    reactants, validates that each reactant is a single connected component,
    and identifies potential building blocks. A reactant is considered a
    potential building block if its size is less than or equal to the
    minimum molecule size defined in the tree's configuration or if its
    SMILES string is present in the tree's building blocks set. The atom
    indices of such building blocks are collected into a set.

    Args:
        first_react (ReactionContainer): The first ReactionContainer object in the route.
        tree (Tree): The Tree object containing the retrosynthetic search tree
                     and building blocks.
        route_id (int): The ID of the tree node associated with this reaction,
                       used for validation reporting.

    Returns:
        set: A set of integer atom indices corresponding to the atoms
             identified as part of building blocks in the first reaction's reactants.
    """
    bb_set = set()

    for curr_mol in first_react.reactants:
        if is_purchasable(curr_mol, tree.building_blocks):
            bb_set.update(curr_mol)

        if validate_molecule_components(curr_mol, route_id) == 0:
            return set()

    return bb_set


def update_reaction_dict(
    reaction: ReactionContainer,
    route_id: int,
    mapping: dict,
    react_dict: dict,
    tree: "Tree",
    bb_set: set,
    prev_remap: dict | None = None,
):
    """
    Update a reaction dictionary with atom mappings and identify building blocks.

    This function processes the reactants of a given reaction, validates their
    structure (single connected component), updates a dictionary (`react_dict`)
    with atom mappings for each reactant, and expands a set of building block
    atom indices (`bb_set`). The mapping is filtered based on the atoms present
    in the current reactant, and can optionally include a previous remapping.
    Reactants are identified as building blocks by compatible stock membership.

    Args:
        reaction (ReactionContainer): The ReactionContainer object representing the reaction.
        route_id (int): The ID of the tree node associated with this synthetic route,
                       used for validation reporting.
        mapping (dict): The primary atom mapping dictionary to filter and apply.
        react_dict (dict): The dictionary to update with filtered mappings for each reactant.
                           Keys are tuples of atom indices for each reactant molecule.
        tree (Tree): The Tree object containing the retrosynthetic search tree
                     and building blocks.
        bb_set (set): The set of building block atom indices to update.
        prev_remap (dict, optional): An optional dictionary representing a previous
                                     remapping to include in the filtered mapping.
                                     Defaults to None.

    Returns:
        tuple: A tuple containing:
               - dict: The updated `react_dict` with filtered mappings for each reactant.
               - set: The updated `bb_set` including atom indices from newly identified
                      building blocks.
    """
    combined_mapping = {**mapping, **(prev_remap or {})}
    for curr_mol in reaction.reactants:
        if validate_molecule_components(curr_mol, route_id) == 0:
            return {}, set()
        react_key = tuple(curr_mol)
        react_key_set = set(react_key)
        if is_purchasable(curr_mol, tree.building_blocks):
            bb_set = bb_set.union(react_key_set)
        react_dict[react_key] = {
            k: v for k, v in combined_mapping.items() if k in react_key_set
        }

    return react_dict, bb_set


def process_target_blocks(
    curr_products: list,
    curr_prod: MoleculeContainer,
    lg_atom_nums: list,
    curr_lg_atom_nums: list,
    bb_set: set,
):
    """
    Identifies and collects atom indices for target blocks based on leaving groups and building blocks.

    This function iterates through a list of current product molecules, compares their atoms
    to a reference molecule (`curr_prod`), and collects the indices of atoms that correspond
    to atoms in the provided leaving group lists (`lg_atom_nums`, `curr_lg_atom_nums`) or
    the building block set (`bb_set`). This is typically used to identify parts of molecules
    that should be treated as 'target blocks' during a remapping or analysis process.

    Args:
        curr_products (list): A list of MoleculeContainer objects representing the current products.
        curr_prod (MoleculeContainer): A reference MoleculeContainer object, likely the main product,
                                       used for mapping atom indices.
        lg_atom_nums (list): A list of integer atom indices identified as leaving group atoms
                             in a relevant context.
        curr_lg_atom_nums (list): Another list of integer atom indices identified as leaving
                                   group atoms, potentially from a different context than `lg_atom_nums`.
        bb_set (set): A set of integer atom indices identified as building block atoms.

    Returns:
        list: A list of integer atom indices that are identified as 'target blocks' based on
              their presence in the leaving group lists or building block set after mapping
              to the reference molecule.
    """
    if len(curr_products) <= 1:
        return []
    target_atoms = set(lg_atom_nums) | set(curr_lg_atom_nums) | set(bb_set)
    main_atoms = set(curr_prod)
    target_block = set()
    for product in curr_products:
        product_atoms = set(product)
        if product_atoms != main_atoms:
            target_block.update(key for key in product if key in target_atoms)
    return list(target_block)


def bond_disappears(bond, order):
    """Recognize the later cleavage of the bond just formed in the route."""
    return bond is not None and bond.order == order and bond.p_order is None


def preserve_earlier_transients(curr_cgr, accum_cgr, composed_cgr):
    for atom1, atom2, bond in curr_cgr.bonds():
        if bond.order is not None or composed_cgr.get_bond(atom1, atom2) is not None:
            continue
        if bond.p_order is None:
            composed_cgr.add_bond(atom1, atom2, bond)
        elif bond_disappears(accum_cgr.get_bond(atom1, atom2), bond.p_order):
            composed_cgr.add_bond(atom1, atom2, transient_bond())


def preserve_later_transients(accum_cgr, composed_cgr):
    for atom1, atom2, bond in accum_cgr.bonds():
        if bond.order is not None or bond.p_order is not None:
            continue
        if composed_cgr.get_bond(atom1, atom2) is None:
            composed_cgr.add_bond(atom1, atom2, bond)


def _compose_cgrs(
    curr_cgr: CGRContainer,
    accum_cgr: CGRContainer,
    preserve_transient_bonds: bool,
):
    composed_cgr = curr_cgr.compose(accum_cgr)
    if not preserve_transient_bonds:
        return composed_cgr

    preserve_earlier_transients(curr_cgr, accum_cgr, composed_cgr)
    preserve_later_transients(accum_cgr, composed_cgr)
    return composed_cgr


class _Fold:
    """The label bookkeeping a route CGR fold carries, and the CGR it builds up.

    Both folds -- from a tree and from a bare ``{step: reaction}`` dict -- start,
    label and finish identically; only what happens to a step in between differs.
    """

    def __init__(self, reactions, return_reactions_dict: bool):
        self.cgrs = [reaction.compose() for reaction in reactions]
        self.rma_steps = {
            i: r.meta["rma_applications"]
            for i, r in enumerate(reactions)
            if "rma_applications" in r.meta
        }
        self.stereo_sources = {}
        self.preserve_stereo = any(
            has_stereo(m) for r in reactions for m in r.molecules()
        )
        if self.preserve_stereo:
            for cgr, reaction in zip(self.cgrs, reactions):
                cgr._stereo_source = reaction.copy()
                cgr._stereo_source.meta.pop("rma_applications", None)
        # Depth is kept for route interpretation; step order preserves exact
        # chronological route identity for hashing.
        self.route_orders = _route_order_depths(reactions)
        self.step_orders = list(range(1, len(reactions) + 1))
        self.labels = RouteLabelBook()
        self.accum = self.cgrs[-1]
        self.max_num = _next_atom_number(*self.cgrs)
        self.reactions_dict = self.recover_reactions(reactions, return_reactions_dict)
        self.label(len(reactions) - 1, self.cgrs[-1])

    def recover_reactions(self, reactions, requested):
        if not requested:
            return None
        if self.rma_steps:
            # Decomposing grouped routes can invent by-products and lose
            # implicit hydrogens on pyrrole nitrogens.
            return {i: r.copy() for i, r in enumerate(reactions)}
        last = (
            reactions[-1].copy()
            if self.preserve_stereo
            else ReactionContainer.from_cgr(self.cgrs[-1])
        )
        return {len(reactions) - 1: last}

    def label(self, step: int, cgr) -> None:
        """Record one step's deconvolution labels and route orders."""

        if self.preserve_stereo:
            self.stereo_sources[str(step + 1)] = snapshot(cgr._stereo_source, cgr)

        self.labels.record(cgr, self.route_orders[step], self.step_orders[step])

    def keep(self, step: int, cgr, *remaps) -> None:
        """Keep the original participants of grouped routes in the CGR numbering."""

        if self.reactions_dict is None:
            return
        if self.rma_steps:
            reaction = self.reactions_dict[step]
            for mapping in filter(None, remaps):
                for mol in reaction.molecules():
                    mol.remap({n: m for n, m in mapping.items() if mol.has_atom(n)})
            reaction.flush_cache()
        else:
            self.reactions_dict[step] = (
                cgr._stereo_source.copy()
                if self.preserve_stereo
                else ReactionContainer.from_cgr(cgr)
            )

    def append(self, step, cgr, preserve_transient_bonds, *remaps):
        self.label(step, cgr)
        self.accum = _compose_cgrs(cgr, self.accum, preserve_transient_bonds)
        self.keep(step, cgr, *remaps)

    def finish(self, preserve_transient_bonds: bool) -> dict:
        """Stamp the accumulated labels onto the composed CGR and hand it over."""

        self.labels.apply(self.accum, preserve_transient_bonds)
        result = {"cgr": enable_route_cgr_container(self.accum)}
        self.accum.__dict__.pop("_stereo_source", None)
        if self.preserve_stereo:
            self.accum.route_stereo_steps = self.stereo_sources
        if self.rma_steps:
            self.accum.route_rma_steps = self.rma_steps
        if self.reactions_dict is not None:
            result["reactions_dict"] = self.reactions_dict
        return result


def atom_identity(atom):
    return atom.atomic_number, getattr(atom, "isotope", None)


def remap_composition_conflicts(curr_cgr, accum_cgr, start_num):
    used_nums = set(curr_cgr) | set(accum_cgr)
    remap = {}
    next_num = start_num

    for atom_num in sorted(set(curr_cgr) & set(accum_cgr)):
        curr_atom = curr_cgr.atom(atom_num)
        accum_atom = accum_cgr.atom(atom_num)
        if atom_identity(curr_atom) == atom_identity(accum_atom):
            continue
        while next_num in used_nums:
            next_num += 1
        remap[atom_num] = next_num
        used_nums.add(next_num)
        next_num += 1

    if remap:
        curr_cgr = remap_source_cgr(curr_cgr, remap)
    return curr_cgr, next_num, remap


def update_react_remaps_for_conflicts(react_dict, reaction, remap):
    if not remap:
        return
    for curr_mol in reaction.reactants:
        react_key = tuple(curr_mol)
        stored_remap = react_dict.get(react_key)
        if stored_remap is not None:
            stored_remap.update(conflict_updates(react_key, stored_remap, remap))


def conflict_updates(react_key, stored_remap, remap):
    """Translate existing reactant correspondences through a new conflict remap."""
    return {
        atom: remap[mapped]
        for atom in react_key
        if (mapped := stored_remap.get(atom, atom)) in remap
    }


def compose_mapped_route(
    routes_dict, route_id, preserve_transient_bonds, return_reactions_dict
):
    """Fold a pre-mapped reaction sequence backwards from the target."""
    if route_id not in routes_dict:
        raise KeyError(f"Route {route_id} not in provided dict.")
    # grab and sort the ReactionContainers in chronological order
    step_map = routes_dict[route_id]
    reactions = [step_map[i] for i in sorted(step_map)]
    fold = _Fold(reactions, return_reactions_dict)
    # fold backwards through the earlier steps
    for idx in range(len(reactions) - 2, -1, -1):
        curr_cgr, fold.max_num, remap = remap_composition_conflicts(
            fold.cgrs[idx], fold.accum, fold.max_num
        )
        fold.append(idx, curr_cgr, preserve_transient_bonds, remap)
    return fold.finish(preserve_transient_bonds)


def find_product_mapping(curr_cgr, curr_prod, accum_products):
    """Use the first compatible product mapping, filtering occupied destinations."""
    candidates = (
        get_clean_mapping(curr_prod, product, reverse=True)
        for product in accum_products
    )
    clean_map = next(filter(None, candidates), {})
    return {
        source: target
        for source, target in clean_map.items()
        if curr_cgr.has_atom(source) and not curr_cgr.has_atom(target)
    }


class TreeRouteFold(_Fold):
    """Reconcile the step-local atom numbers of a route taken from a search."""

    def __init__(self, tree, route_id, return_reactions_dict):
        self.tree = tree
        self.route_id = route_id
        self.reactions = tree.synthesis_route(route_id)
        super().__init__(self.reactions, return_reactions_dict)
        self.bb_set = process_first_reaction(self.reactions[-1], tree, route_id)
        self.react_dict = {}

    def add_step(self, step, preserve_transient_bonds):
        reaction = self.reactions[step]
        curr_cgr = self.cgrs[step]
        curr_prod = reaction.products[0]

        accum_products = self.accum.decompose()[1].split()
        lg_atom_nums = get_leaving_groups(accum_products)
        curr_products = curr_cgr.decompose()[1].split()

        tuple_atoms = tuple(curr_prod)
        prev_remap = self.react_dict.get(tuple_atoms, {})

        if prev_remap:
            curr_cgr = remap_source_cgr(curr_cgr, prev_remap)

        mapping = self.allocate_overlap_mapping(
            curr_products,
            curr_prod,
            lg_atom_nums,
        )
        dict_map = find_product_mapping(curr_cgr, curr_prod, accum_products)
        if dict_map:
            curr_cgr = remap_source_cgr(curr_cgr, dict_map, copy=False)

        # update our react_dict & bb_set
        self.react_dict, self.bb_set = update_reaction_dict(
            reaction,
            self.route_id,
            mapping,
            self.react_dict,
            self.tree,
            self.bb_set,
            prev_remap,
        )
        if not self.react_dict and not self.bb_set:
            return False

        # apply the new overlap-mapping
        if mapping:
            curr_cgr = remap_source_cgr(curr_cgr, mapping, copy=False)

        curr_cgr, self.max_num, conflict_mapping = remap_composition_conflicts(
            curr_cgr, self.accum, self.max_num
        )
        update_react_remaps_for_conflicts(self.react_dict, reaction, conflict_mapping)
        self.append(
            step,
            curr_cgr,
            preserve_transient_bonds,
            prev_remap,
            dict_map,
            mapping,
            conflict_mapping,
        )

        return True

    def allocate_overlap_mapping(self, curr_products, curr_prod, leaving_atoms):
        """Allocate new atom numbers for leaving groups and stock overlapping the accumulated route."""
        target_block = process_target_blocks(
            curr_products,
            curr_prod,
            leaving_atoms,
            get_leaving_groups(curr_products),
            self.bb_set,
        )
        mapping = {}
        for atom_num in sorted(target_block):
            if self.accum.has_atom(atom_num):
                mapping[atom_num] = self.max_num
                self.max_num += 1
        return mapping


def _compose_route_cgr_legacy(
    tree_or_routes,
    route_id,
    preserve_transient_bonds=True,
    return_reactions_dict=False,
):
    """
    Process a single synthesis route maintaining consistent state.

    Parameters
    ----------
    tree_or_routes : synplan.mcts.tree.Tree
        or dict mapping route_id -> {step_id: ReactionContainer}
    route_id : int
        the route index (in the Tree’s winning_nodes, or the dict’s keys)
    preserve_transient_bonds : bool
        If True, preserve transient route bonds that are formed in an earlier
        step and broken in a later step as DynamicBond(None, None). The default
        is True because RouteCGR hashing and comparison include transient route
        history by default.
    return_reactions_dict : bool
        If True, also return a debug/compatibility ``reactions_dict``. The
        default keeps composition fast; use ``routes_dict_from_route_cgrs`` to
        deconvolute reactions from the returned RouteCGR when needed.

    Returns
    -------
    dict or None
      - if successful: { 'cgr': <RouteCGRContainer> }
      - if return_reactions_dict: also includes {step: ReactionContainer, ...}
      - on error: None
    """

    if isinstance(tree_or_routes, dict):
        return compose_mapped_route(
            tree_or_routes, route_id, preserve_transient_bonds, return_reactions_dict
        )

    tree = tree_or_routes
    try:
        fold = TreeRouteFold(tree, route_id, return_reactions_dict)
        for step in range(len(fold.reactions) - 2, -1, -1):
            if not fold.add_step(step, preserve_transient_bonds):
                return None
        return fold.finish(preserve_transient_bonds)

    except (ValueError, KeyError, IndexError) as e:
        logger.warning("Error processing route %s: %s", route_id, e)
        return None


def build_route_cgr(
    tree_or_routes,
    route_id,
    preserve_transient_bonds: bool = True,
    *,
    include_reactions: bool = False,
) -> RouteCGRBuildResult:
    """Build a RouteCGR and report recoverable composition failures explicitly."""

    result = _compose_route_cgr_legacy(
        tree_or_routes,
        route_id,
        preserve_transient_bonds=preserve_transient_bonds,
        return_reactions_dict=include_reactions,
    )
    if result is None:
        return RouteCGRBuildResult(
            route_id=route_id,
            diagnostic=RouteDiagnostic(
                route_id=route_id,
                stage="route_cgr_composition",
                message="RouteCGR composition did not produce a valid route",
            ),
        )
    return RouteCGRBuildResult(
        route_id=route_id,
        cgr=result["cgr"],
        reactions_dict=result.get("reactions_dict"),
    )


def compose_route_cgr(
    tree_or_routes,
    route_id,
    preserve_transient_bonds: bool = True,
    return_reactions_dict: bool = False,
):
    """Compatibility adapter returning the historical RouteCGR result mapping."""

    return build_route_cgr(
        tree_or_routes,
        route_id,
        preserve_transient_bonds,
        include_reactions=return_reactions_dict,
    ).as_legacy_dict(include_reactions=return_reactions_dict)


def compose_all_route_cgrs(
    tree_or_routes,
    route_id=None,
    preserve_transient_bonds=True,
):
    """
    Process routes (reassign atom mappings) to compose RouteCGR.

    Parameters
    ----------
    tree_or_routes : synplan.mcts.tree.Tree
        or dict mapping route_id -> {step_id: ReactionContainer}
    route_id : int or None
        if None, do *all* winning nodes (or all keys of the dict);
        otherwise only that specific route.
    preserve_transient_bonds : bool
        Forwarded to ``compose_route_cgr``. The default is True.

    Returns
    -------
    dict or None
      - if route_id is None: {route_id: CGR, …}
      - if route_id is given: {route_id: CGR}
      - returns None on error
    """
    dictionary = isinstance(tree_or_routes, dict)
    if route_id is None:
        route_ids = sorted(
            tree_or_routes if dictionary else set(tree_or_routes.winning_nodes)
        )
    else:
        route_ids = [route_id]
    route_cgrs = {}
    for rid in route_ids:
        result = build_route_cgr(
            tree_or_routes, rid, preserve_transient_bonds=preserve_transient_bonds
        )
        if result.ok or dictionary:
            route_cgrs[rid] = result.cgr if result.ok else None
        elif route_id is not None:
            return None
    return route_cgrs


def _reactions_dict_from_tree(tree: "Tree", route_id) -> dict:
    """Build a ``{step_id: ReactionContainer}`` map straight from the tree.

    Mirrors the shape returned by ``compose_route_cgr``'s ``reactions_dict``
    (step ids ``0..n-1`` in chronological order, reactants -> product
    orientation) but keeps each step's own atom numbering instead of the
    cross-step-reconciled numbering. ``make_json``/``write_routes_csv`` only
    consume per-step structure and ``format(rxn, "m")``, so the per-step-local
    numbering is sufficient and avoids the expensive route CGR composition.
    """
    return dict(enumerate(tree.synthesis_route(route_id)))


def extract_reactions(
    tree: "Tree",
    route_id=None,
    preserve_transient_bonds=True,
    reconcile_atom_mapping: bool = False,
):
    """
    Collect mapped reaction sequences from a synthesis tree (basically routes_dict, which might be later converted to routes_json).

    Traverses either a single branch (if `route_id` is given) or all winning nodes
    and returns a dict of reaction mappings.

    By default (``reconcile_atom_mapping=False``) the reactions are taken
    directly from ``tree.synthesis_route`` with per-step-local atom numbering,
    skipping the expensive ``compose_route_cgr`` route-CGR composition. This is
    the fast path and is sufficient for JSON/CSV export, which links steps by
    molecule identity rather than by atom numbering.

    Set ``reconcile_atom_mapping=True`` to use the legacy ``compose_route_cgr``
    path, which renumbers atoms consistently across steps (cross-step atom-map
    continuity) at a substantial cost.

    Parameters
    ----------
    tree : ReactionTree
        A retrosynthetic tree object with a `.winning_nodes` attribute and
        supporting `synthesis_route(...)` / `compose_route_cgr(...)`.
    route_id : hashable, optional
        If provided, only extract reactions for this specific route/route.
    preserve_transient_bonds : bool
        Forwarded to ``compose_route_cgr`` (only used when
        ``reconcile_atom_mapping=True``). The default is True.
    reconcile_atom_mapping : bool
        If False (default), use the fast ``tree.synthesis_route`` path with
        per-step-local atom numbering. If True, use ``compose_route_cgr`` to
        produce cross-step-reconciled atom numbering.

    Returns
    -------
    dict[route_id, dict]
        Maps each route terminal route ID to its `reactions_dict`. Returns
        `None` if the specified `route_id` fails to produce valid reactions
        (reconciled path only; the fast path always yields a dict).
    """
    route_ids = [route_id] if route_id is not None else set(tree.winning_nodes)
    if not reconcile_atom_mapping:
        return {rid: _reactions_dict_from_tree(tree, rid) for rid in sorted(route_ids)}

    reactions = {}
    for rid in route_ids:
        result = build_route_cgr(
            tree,
            rid,
            preserve_transient_bonds=preserve_transient_bonds,
            include_reactions=True,
        )
        if result.ok and result.reactions_dict is not None:
            reactions[rid] = result.reactions_dict
        elif route_id is not None:
            return None
    return dict(sorted(reactions.items()))
