"""Module containing functions for protocol of reaction rules extraction."""

import tempfile
from collections import Counter, deque
from contextlib import ExitStack, closing
from os.path import splitext
from pathlib import Path

from chython.containers.bonds import Bond, QueryBond
from chython.containers.cgr import CGRContainer
from chython.containers.molecule import MoleculeContainer
from chython.containers.query import QueryContainer
from chython.containers.reaction import ReactionContainer
from chython.exceptions import InvalidAromaticRing
from chython.periodictable import QueryElement
from tqdm.auto import tqdm

from synplan.chem.mapping import MappingBudgetExceeded
from synplan.chem.reaction import CanonicalRetroReactor
from synplan.chem.reaction.curation.reaction_result import (
    ErrorEntry,
    ExtractedRuleRecord,
    ExtractionBatchResult,
)
from synplan.chem.reaction.curation.standardizing import RemoveReagentsStandardizer
from synplan.chem.reaction.rules import output as _results
from synplan.chem.reaction.rules.config import RuleExtractionConfig
from synplan.chem.reaction.rules.symmetry import needs_decollapsed_matches
from synplan.chem.stereo import (
    has_stereo,
    has_stereo_groups,
    stereo_events,
    stereo_requirements,
)
from synplan.chem.utils import (
    canonical_query_cgr_key,
    reverse_reaction,
    unite_molecules,
)
from synplan.utils.files import (
    RawReactionReader,
    extract_origin_fields,
    parse_reaction,
    tsv_safe,
    write_error_tsv_header,
)
from synplan.utils.parallel import graceful_shutdown, process_pool_map_stream

# Keep the existing extraction API while the parent-side reduction lives together.
RuleOccurrence = _results.RuleOccurrence
_update_rules_statistics = _results._update_rules_statistics
process_extraction_result = _results.process_extraction_result
sort_rules = _results.sort_rules
print_extraction_summary = _results.print_extraction_summary


def molecule_substructure_as_query(mol, atoms) -> QueryContainer:
    atoms = set(atoms)
    q = QueryContainer(smarts="")
    for n in mol:
        if n not in atoms:
            continue
        atom = mol.atom(n)
        xy = atom.xy if hasattr(atom, "xy") else None
        if isinstance(atom, QueryElement):
            q.add_atom(atom.copy(full=True), n, xy=xy)
        else:
            query_atom = QueryElement.from_atom(
                atom,
                neighbors=True,
                hydrogens=True,
                ring_sizes=True,
            )
            # Chython's molecular ring_sizes is a set; the Python query
            # predicate expects the query's tuple representation.
            query_atom._ring_sizes = tuple(sorted(atom.ring_sizes))
            # Stamp `(4,)` only for aromatic atoms (SMARTS writer emits `[c]`);
            # leave `_hybridization=()` otherwise to stay lenient on non-aromatic targets.
            if atom.hybridization == 4:
                query_atom._hybridization = (4,)
            q.add_atom(query_atom, n, xy=xy)
    for n, m, bond in mol.bonds():
        if n in atoms and m in atoms:
            if isinstance(bond, QueryBond):
                q.add_bond(n, m, bond.copy(full=True))
            elif isinstance(bond, Bond):
                q.add_bond(n, m, QueryBond.from_bond(bond))
    if isinstance(mol, MoleculeContainer):
        if has_stereo_groups(mol):
            raise ValueError(
                "enhanced stereo groups cannot be silently converted to absolute query constraints"
            )
        for req in stereo_requirements(mol):
            if not set(req.atoms).intersection(atoms):
                continue
            references = set(req.atoms)
            for n in req.atoms:
                references.update(mol.neighbor_numbers(n))
            if not references <= atoms:
                raise ValueError(
                    f"incomplete {req.kind} reference environment in query at {req.atoms}"
                )
            if req.kind == "tetrahedron":
                q.atom(req.atoms[0]).stereo = mol._translate_tetrahedron_sign(
                    req.atoms[0], tuple(q.neighbor_numbers(req.atoms[0]))
                )
            elif req.kind == "allene":
                center, left, right = req.atoms
                env = (
                    next(n for n in q.neighbor_numbers(left) if n != center),
                    next(n for n in q.neighbor_numbers(right) if n != center),
                )
                q.atom(center).stereo = mol._translate_allene_sign(center, *env)
            else:
                n, m = req.atoms
                env = (
                    next(k for k in q.neighbor_numbers(n) if k != m),
                    next(k for k in q.neighbor_numbers(m) if k != n),
                )
                q.bond(n, m).stereo = mol._translate_cis_trans_sign(n, m, *env)
    return q


def add_environment_atoms(
    cgr: CGRContainer, center_atoms: set[int], environment_atom_count: int
) -> set[int]:
    """
    Adds environment atoms to the set of center atoms based on the specified depth.

    :param cgr: A complete graph representation of a reaction (ReactionContainer
        object).
    :param center_atoms: A set of atom id corresponding to the center atoms of the
        reaction.
    :param environment_atom_count: An integer specifying the depth of the environment
        around the reaction center to be included. If it's 0, only the reaction center
        is included. If it's 1, the first layer of surrounding atoms is included, and so
        on.

    :return: A set of atom id including the center atoms and their environment atoms up
        to the specified depth. If environment_atom_count is 0, the original set of
        center atoms is returned unchanged.

    """
    if environment_atom_count:
        env_cgr = cgr.augmented_substructure(center_atoms, deep=environment_atom_count)
        return center_atoms | set(env_cgr)
    return center_atoms


def add_functional_groups(
    reaction: ReactionContainer,
    center_atoms: set[int],
    func_groups_list: list[QueryContainer],
) -> set[int]:
    """
    Augments the set of reaction rule atoms with functional groups if specified.

    :param reaction: The reaction object (ReactionContainer) from which molecules are
        extracted.
    :param center_atoms: A set of atom id corresponding to the center atoms of the
        reaction.
    :param func_groups_list: A list of functional group objects (MoleculeContainer or
        QueryContainer) to be considered when including functional groups. These objects
        define the structure of the functional groups to be included.

    :return: A set of atom id corresponding to the rule atoms, including atoms from the
        specified functional groups if include_func_groups is True. If
        include_func_groups is False, the original set of center atoms is returned.

    """

    rule_atoms = center_atoms.copy()
    for molecule in reaction.molecules():
        for func_group in func_groups_list:
            for mapping in func_group.get_mapping(molecule):
                func_group.remap(mapping)
                if set(func_group.atoms_numbers) & center_atoms:
                    rule_atoms |= set(func_group.atoms_numbers)
                func_group.remap({v: k for k, v in mapping.items()})
    return rule_atoms


def add_ring_structures(cgr: CGRContainer, rule_atoms: set[int]) -> set[int]:
    """
    Adds ring structures to the set of rule atoms if they intersect with the reaction
    center atoms.

    :param cgr: A condensed graph representation of a reaction (CGRContainer object).
    :param rule_atoms: A set of atom id corresponding to the center atoms of the
        reaction.

    :return: A set of atom id corresponding to the original rule atoms and the included
        ring structures.

    """
    for ring in cgr.sssr:
        # check if the current ring intersects with the set of rule atoms
        if set(ring) & rule_atoms:
            # if the intersection exists, include all atoms in the ring to the rule atoms
            rule_atoms |= set(ring)
    return rule_atoms


def add_leaving_incoming_groups(
    reaction: ReactionContainer,
    rule_atoms: set[int],
    keep_leaving_groups: bool,
    keep_incoming_groups: bool,
) -> tuple[set[int], dict[str, set]]:
    """
    Identifies and includes leaving and incoming groups to the rule atoms based on
    specified flags.

    :param reaction: The reaction object (ReactionContainer) from which leaving and
        incoming groups are extracted.
    :param rule_atoms: A set of atom id corresponding to the center atoms of the
        reaction.
    :param keep_leaving_groups: A boolean flag indicating whether to include leaving
        groups in the rule.
    :param keep_incoming_groups: A boolean flag indicating whether to include incoming
        groups in the rule.

    :return: Updated set of rule atoms including leaving and incoming groups if
        specified, and metadata about added groups.

    """

    meta_debug = {"leaving": set(), "incoming": set()}

    # extract atoms from reactants and products
    reactant_atoms = {atom for reactant in reaction.reactants for atom in reactant}
    product_atoms = {atom for product in reaction.products for atom in product}

    # identify leaving groups (reactant atoms not in products)
    if keep_leaving_groups:
        leaving_atoms = reactant_atoms - product_atoms
        new_leaving_atoms = leaving_atoms - rule_atoms
        # include leaving atoms in the rule atoms
        rule_atoms |= leaving_atoms
        # add leaving atoms to metadata
        meta_debug["leaving"] |= new_leaving_atoms

    # identify incoming groups (product atoms not in reactants)
    if keep_incoming_groups:
        incoming_atoms = product_atoms - reactant_atoms
        new_incoming_atoms = incoming_atoms - rule_atoms
        # Include incoming atoms in the rule atoms
        rule_atoms |= incoming_atoms
        # Add incoming atoms to metadata
        meta_debug["incoming"] |= new_incoming_atoms

    return rule_atoms, meta_debug


def clean_molecules(
    rule_molecules: list[MoleculeContainer],
    reaction_molecules: tuple[MoleculeContainer],
    reaction_center_atoms: set[int],
    atom_retention_details: dict[str, dict[str, bool]],
) -> list[QueryContainer]:
    """
    Cleans rule molecules by removing specified information about atoms based on
    retention details provided.

    :param rule_molecules: A list of query container objects representing the rule molecules.
    :param reaction_molecules: A list of molecule container objects involved in the reaction.
    :param reaction_center_atoms: A set of id corresponding to the atom numbers in the reaction center.
    :param atom_retention_details: A dictionary specifying what atom information to retain or remove.
                                   This dictionary should have two keys: "reaction_center" and "environment",
                                   each mapping to another dictionary. The nested dictionaries should have
                                   the keys "neighbors", "implicit_hydrogens" and "ring_sizes" with boolean
                                   values. A value of True indicates that the corresponding attribute
                                   should be retained, while False indicates it should be removed from the atom.
                                   Any other key is ignored.

    :return: A list of QueryContainer objects representing the cleaned rule molecules.

    """
    cleaned = []
    for rule_mol in rule_molecules:
        rule_atoms = set(rule_mol.atoms_numbers)
        for rxn_mol in reaction_molecules:
            rxn_atoms = set(rxn_mol.atoms_numbers)
            if rule_atoms <= rxn_atoms:
                q_rule = molecule_substructure_as_query(rxn_mol, rule_atoms)

                if not all(atom_retention_details["reaction_center"].values()):
                    for n in rule_atoms & reaction_center_atoms:
                        q_rule = clean_atom(
                            q_rule, atom_retention_details["reaction_center"], n
                        )

                if not all(atom_retention_details["environment"].values()):
                    for n in rule_atoms - reaction_center_atoms:
                        q_rule = clean_atom(
                            q_rule, atom_retention_details["environment"], n
                        )

                cleaned.append(q_rule)
                break
    return cleaned


def clean_atom(
    query_molecule: QueryContainer,
    attributes_to_keep: dict[str, bool],
    atom_number: int,
) -> QueryContainer:
    """
    Removes specified information from a given atom in a query molecule.

    :param query_molecule: The QueryContainer of molecule.
    :param attributes_to_keep: Dictionary indicating which attributes to keep in the atom. The keys should be strings
                               representing the attribute names, and the values should be booleans indicating whether
                               to retain (True) or remove(False) that attribute. Expected keys are:
                               - "neighbors": Indicates if neighbors of the atom should be removed.
                               - "implicit_hydrogens": Indicates if implicit hydrogen information of the atom should be removed.
                               - "ring_sizes": Indicates if ring size information of the atom should be removed.

    :param atom_number: The number of the atom to be modified in the query molecule.

    """

    target_atom = query_molecule.atom(atom_number)

    if not attributes_to_keep["neighbors"]:
        target_atom.neighbors = None
    if not attributes_to_keep["implicit_hydrogens"]:
        target_atom.implicit_hydrogens = None
    if not attributes_to_keep["ring_sizes"]:
        target_atom.ring_sizes = None

    return query_molecule


def create_substructures_and_reagents(
    reaction: ReactionContainer,
    rule_atoms: set[int],
    as_query_container: bool,
    keep_reagents: bool,
) -> tuple[list[MoleculeContainer], list[MoleculeContainer], list]:
    """
    Creates substructures for reactants and products, and optionally includes
    reagents, based on specified parameters. The function processes the reaction to
    create substructures for reactants and products based on the rule atoms. It also
    handles the inclusion of reagents based on the keep_reagents flag and converts these
    structures to query containers if required.

    :param reaction: The reaction object (ReactionContainer) from which to extract substructures.
                     This object  represents a chemical reaction with specified reactants, products, and possibly reagents.
    :param rule_atoms: A set of atom id corresponding to the rule atoms. These are used to identify relevant
                       substructures in reactants and products.
    :param as_query_container: A boolean flag indicating whether the substructures should be converted to query containers.
                               Query containers are used for pattern matching in chemical structures.
    :param keep_reagents: A boolean flag indicating whether reagents should be included in the resulting structures.
                          Reagents are additional substances that are present in the reaction but are not reactants or products.

    :return: A tuple containing three elements:
             - A list of reactant substructures, each corresponding to a part of the reactants that matches the rule atoms.
             - A list of product substructures, each corresponding to a part of the products that matches the rule atoms.
             - A list of reagents, included as is or as substructures, depending on the as_query_container flag.

    """
    reactant_substructures = []
    for reactant in reaction.reactants:
        atoms = rule_atoms & set(reactant.atoms_numbers)
        if atoms:
            reactant_substructures.append(reactant.substructure(atoms))

    product_substructures = []
    for product in reaction.products:
        atoms = rule_atoms & set(product.atoms_numbers)
        if atoms:
            product_substructures.append(product.substructure(atoms))

    reagents = list(reaction.reagents) if keep_reagents else []

    return reactant_substructures, product_substructures, reagents


def assemble_final_rule(
    reactant_substructures: list[QueryContainer],
    product_substructures: list[QueryContainer],
    reagents: list,
    meta_debug: dict[str, set],
    keep_metadata: bool,
    reaction: ReactionContainer,
) -> ReactionContainer:
    """
    Assembles the final reaction rule from the provided substructures and metadata.
    This function brings together the various components of a reaction rule, including
    reactant and product substructures, reagents, and metadata. It creates a
    comprehensive representation of the reaction rule, which can be used for further
    processing or analysis.

    :param reactant_substructures: A list of substructures derived from the reactants of
        the reaction. These substructures represent parts of reactants that are relevant
        to the rule.
    :param product_substructures: A list of substructures derived from the products of
        the reaction. These substructures represent parts of products that are relevant
        to the rule.
    :param reagents: A list of reagents involved in the reaction. These may be included
        as-is or as substructures, depending on earlier processing steps.
    :param meta_debug: A dictionary containing additional metadata about the reaction,
        such as leaving and incoming groups.
    :param keep_metadata: A boolean flag indicating whether to retain the metadata
        associated with the reaction in the rule.
    :param reaction: The original reaction object (ReactionContainer) from which the
        rule is being created.

    :return: A ReactionContainer object representing the assembled reaction rule. This
        container includes the reactant and product substructures, reagents, and any
        additional metadata if keep_metadata is True.

    """

    rule_metadata = meta_debug if keep_metadata else {}
    rule_metadata.update(reaction.meta if keep_metadata else {})

    rule = ReactionContainer(
        reactant_substructures, product_substructures, reagents, rule_metadata
    )

    if keep_metadata:
        rule.name = reaction.name

    rule.flush_cache()
    return rule


def _isomorphism_cost_estimate(query, target) -> float:
    """Cheap upper bound on subgraph-isomorphism enumeration cost.

    Buckets atoms by ``(atomic_symbol, degree, is_aromatic)`` and multiplies
    per-bucket ``perm(target_count, query_count)``. Caps at 1e15.

    Returns ``0`` if any query bucket has fewer matches in the target — but a
    zero result is NOT reliable as "will fail fast" because SMARTS D/h
    constraints are more flexible than this crude bucketing. Only use the
    high side for skip decisions (e.g. ``> _ISOMORPHISM_COST_SKIP_THRESHOLD``).
    """

    def _sig(mol, n):
        a = mol.atom(n)
        return (
            a.atomic_symbol,
            len(mol.neighbor_numbers(n)),
            getattr(a, "hybridization", None) == 4,
        )

    q_sig = Counter(_sig(query, n) for n in query.atoms_numbers)
    t_sig = Counter(_sig(target, n) for n in target.atoms_numbers)
    cost = 1.0
    for sig, k in q_sig.items():
        n = t_sig.get(sig, 0)
        if n < k:
            return 0.0
        for i in range(k):
            cost *= n - i
        if cost > 1e15:
            return cost
    return cost


_ISOMORPHISM_COST_SKIP_THRESHOLD = 1e9


def validate_rule(rule: ReactionContainer, reaction: ReactionContainer) -> bool:
    """
    Validates a reaction rule by ensuring it can correctly generate the products from
    the reactants. The function uses a chemical reactor to simulate the reaction based
    on the provided rule. It then compares the products generated by the simulation with
    the actual products of the reaction. If they match, the rule is considered valid. If
    not, a ValueError is raised, indicating an issue with the rule.

    :param rule: The reaction rule to be validated. This is a ReactionContainer object
        representing a chemical reaction rule, which includes the necessary information
        to perform a reaction.
    :param reaction: The original reaction object (ReactionContainer) against which the
        rule is to be validated. This object contains the actual reactants and products
        of the reaction.

    :return: The validated rule if the rule correctly generates the products from the
        reactants.

    :raises ValueError: If the rule does not correctly generate the products from the
        reactants, indicating an incorrect or incomplete rule.

    """

    # build the query patterns and products as before
    patterns = tuple(
        molecule_substructure_as_query(m, m.atoms_numbers) for m in rule.reactants
    )
    products = tuple(rule.products)
    if patterns and reaction.reactants:
        source = next(
            (m for m in reaction.reactants if set(patterns[0]).issubset(m)), None
        )
        cost = (
            _isomorphism_cost_estimate(patterns[0], source) if source is not None else 0
        )
        if cost > _ISOMORPHISM_COST_SKIP_THRESHOLD:
            rule.meta["reactor_validation"] = "could_not_be_assessed"
            rule.meta["validation_reason"] = "estimated_mapping_work_exceeds_limit"
            return False
    reactor = CanonicalRetroReactor(
        patterns=patterns,
        products=products,
        delete_atoms=False,
        automorphism_filter=not needs_decollapsed_matches(rule),
    )
    try:
        for result_reaction in reactor(*reaction.reactants):  # unpack here
            try:
                result_products = []
                for result_product in result_reaction.products:
                    tmp = result_product.copy()
                    try:
                        tmp.remove_coordinate_bonds(keep_to_terminal=False)
                        tmp.kekule()
                        if tmp.check_valence():
                            continue
                    except InvalidAromaticRing:
                        continue
                    result_products.append(result_product)
                if set(reaction.products) == set(result_products) and len(
                    reaction.products
                ) == len(result_products):
                    return True
            except (KeyError, IndexError, InvalidAromaticRing):
                # KeyError/IndexError: reactor exhausted or bad ion contraction;
                # InvalidAromaticRing: aromatic ring is invalid.
                continue
    except MappingBudgetExceeded as error:
        rule.meta["reactor_validation"] = "could_not_be_assessed"
        rule.meta["validation_reason"] = str(error)
        return False
    except KeyError:
        # KeyError - iteration over reactor is finished and products are different from the original reaction
        return False
    return False


def create_rule(
    config: RuleExtractionConfig,
    reaction: ReactionContainer,
    _restrict_center_atoms: set[int] | None = None,
    _skip_full_reaction_validation: bool = False,
) -> ReactionContainer:
    """
    Creates a reaction rule from a given reaction based on the specified
    configuration. The function processes the reaction to create a rule that matches the
    configuration settings. It handles the inclusion of environmental atoms, functional
    groups, ring structures, and leaving and incoming groups. It also constructs
    substructures for reactants, products, and reagents, and cleans molecule
    representations if required. Optionally, it validates the rule using a reactor.

    :param config: An instance of ExtractRuleConfig, containing various settings that
                   determine how the rule is created, such as environmental atom count, inclusion
                   of functional groups, rings, leaving and incoming groups, and other parameters.
    :param reaction: The reaction object (ReactionContainer) from which to create the
                     rule. This object represents a chemical reaction with specified reactants,
                     products, and possibly reagents.
    :param _restrict_center_atoms: Optional override of the reaction-center atom set.
                     When given, only these atoms (plus their environment/leaving groups
                     per config) are included in the rule, instead of all CGR center atoms.
                     Used by extract_rules when multicenter_rules=False to build a separate
                     rule per disconnected reaction-center component.
    :param _skip_full_reaction_validation: Private escape hatch for component rules split
                     out of a true multi-center reaction. These rules intentionally describe
                     one component, so full-product reactor validation asks the wrong question.
    :return: A ReactionContainer object representing the extracted reaction rule.

    """

    # 1. create reaction CGR
    cgr = ~reaction
    if _restrict_center_atoms is not None:
        center_atoms = set(_restrict_center_atoms)
    else:
        center_atoms = set(cgr.center_atoms)
    source_stereo_events = stereo_events(reaction) if not config.ignore_stereo else []
    # CGRs omit stereo-only changes. They still need an extraction center.
    for event in source_stereo_events:
        if event["event"] not in ("retained", "unspecified"):
            center_atoms.update(event["atoms"])

    # 2. add atoms of reaction environment based on config settings
    center_atoms = add_environment_atoms(
        cgr, center_atoms, config.environment_atom_count
    )

    # 3. include functional groups in the rule if specified in config
    if config.include_func_groups and config.func_groups_list:
        rule_atoms = add_functional_groups(
            reaction, center_atoms, config.func_groups_list
        )
    else:
        rule_atoms = center_atoms.copy()

    # 4. include ring structures in the rule if specified in config
    if config.include_rings:
        rule_atoms = add_ring_structures(cgr, rule_atoms)

    # 5. add leaving and incoming groups to the rule based on config settings
    rule_atoms, meta_debug = add_leaving_incoming_groups(
        reaction, rule_atoms, config.keep_leaving_groups, config.keep_incoming_groups
    )
    # Complete every included stereo reference once; adding a neighboring center
    # may bring its own reference environment into scope.
    references = {}
    for mol in (*reaction.reactants, *reaction.products):
        if any(
            event["event"] == "unsupported_stereo_type"
            for event in source_stereo_events
        ):
            # Unassessed stereo kept the complete source structures in the center.
            continue
        for req in stereo_requirements(mol):
            needed = set(req.atoms)
            for n in req.atoms:
                needed.update(mol.neighbor_numbers(n))
            for n in req.atoms:
                references.setdefault(n, []).append(needed)
    pending = deque(rule_atoms)
    while pending:
        for needed in references.pop(pending.popleft(), ()):
            added = needed - rule_atoms
            rule_atoms.update(added)
            pending.extend(added)

    # 6. create substructures for reactants, products, and reagents
    reactant_substructures, product_substructures, reagents = (
        create_substructures_and_reagents(
            reaction, rule_atoms, config.as_query_container, config.keep_reagents
        )
    )
    # 7. clean atom marks in the molecules if they are being converted to query containers
    if config.as_query_container:
        reactant_substructures = clean_molecules(
            reactant_substructures,
            reaction.reactants,
            center_atoms,
            config.atom_info_retention,
        )
        product_substructures = clean_molecules(
            product_substructures,
            reaction.products,
            center_atoms,
            config.atom_info_retention,
        )

    # 8. assemble the final rule including metadata if specified
    rule = assemble_final_rule(
        reactant_substructures,
        product_substructures,
        reagents,
        meta_debug,
        config.keep_metadata,
        reaction,
    )
    rule.meta["stereo_schema"] = 1
    rule.meta["stereo_events"] = source_stereo_events
    rule.meta["stereo_source_reaction"] = format(reaction, "m")
    rule.meta["selectivity_evidence_status"] = "not_established_by_structure"

    # 9. reverse extracted reaction rule and reaction
    if config.reverse_rule:
        rule = reverse_reaction(rule)
        reaction = reverse_reaction(reaction)

    # 10. validate the rule using a reactor if validation is enabled in config
    if config.reactor_validation:
        if _skip_full_reaction_validation:
            # TODO: validate component-scoped rules against component-scoped products;
            # full-reaction validation is invalid for a single disconnected CGR center.
            rule.meta["reactor_validation"] = "skipped_multicenter_component"
        elif validate_rule(rule, reaction):
            rule.meta["reactor_validation"] = "passed"
        else:
            rule.meta.setdefault("reactor_validation", "failed")

    return rule


def extract_rules(
    config: RuleExtractionConfig, reaction: ReactionContainer
) -> tuple[list[ReactionContainer], bool]:
    """
    Extracts reaction rules from a given reaction based on the specified
    configuration.

    :param config: An instance of ExtractRuleConfig, which contains various
        configuration settings for rule extraction, such as whether to include
        multicenter rules, functional groups, ring structures, leaving and incoming
        groups, etc.
    :param reaction: The reaction object (ReactionContainer) from which to extract
        rules. The reaction object represents a chemical reaction with specified
        reactants, products, and possibly reagents.
    :return: A tuple of (rules, skipped_multi_product) where *rules* is a list of
        ReactionContainer objects and *skipped_multi_product* is True if the reaction
        was skipped because it has multiple products.

    """

    return extract_rule_components(config, reaction, as_records=False)


def extract_rule_components(config, reaction, *, as_records):
    """Share component deduplication records with serial/worker aggregation."""
    if config.ignore_stereo:
        reaction = reaction.copy()
        reaction.clean_stereo()

    standardizer = RemoveReagentsStandardizer()
    reaction = standardizer(reaction)

    # skip reactions with multiple products (checked after reagent removal)
    if config.single_product_only and len(reaction.products) != 1:
        return [], True

    if config.multicenter_rules:
        rule = create_rule(config, reaction)
        return [_make_extracted_rule_record(rule) if as_records else rule], False

    # extract one rule per disconnected reaction-center component, dedup by CGR
    cgr = ~reaction
    center_components = [set(component) for component in cgr.centers_list]
    if not center_components and not config.ignore_stereo:
        changed = {
            n
            for e in stereo_events(reaction)
            if e["event"] not in ("retained", "unspecified")
            for n in e["atoms"]
        }
        if changed:
            center_components = [changed]
    skip_full_validation = len(center_components) > 1
    seen_cgrs = {}
    for component in center_components:
        rule = create_rule(
            config,
            reaction,
            _restrict_center_atoms=component,
            _skip_full_reaction_validation=skip_full_validation,
        )
        record = _make_extracted_rule_record(rule)
        if record.cgr_key not in seen_cgrs:
            seen_cgrs[record.cgr_key] = record if as_records else rule

    return list(seen_cgrs.values()), False


def _rule_to_reactor_smarts(rule: ReactionContainer) -> str:
    """Serialize an extracted rule to the final TSV SMARTS representation."""
    patterns = tuple(
        molecule_substructure_as_query(m, m.atoms_numbers) for m in rule.reactants
    )
    products = tuple(rule.products)
    reactor = CanonicalRetroReactor(
        patterns=patterns, products=products, delete_atoms=False
    )
    return str(reactor)


def _make_extracted_rule_record(rule: ReactionContainer) -> ExtractedRuleRecord:
    """Build the lightweight rule payload sent from worker to parent.

    The parent must not parse rule SMARTS back into ReactionContainer objects.
    Chython can emit query SMARTS that are valid enough for final Reactor TSV
    loading but fail a parser round-trip during aggregation. Computing the CGR
    key and final TSV SMARTS in the worker avoids that serial bottleneck and
    avoids parser crashes in the parent.
    """
    query_cgr = ~rule
    smarts = _rule_to_reactor_smarts(rule)
    if any(has_stereo(m) for m in (*rule.reactants, *rule.products)):
        key = "stereo-v1:" + canonical_query_cgr_key(query_cgr, stereo_rule=rule)
    else:
        key = canonical_query_cgr_key(query_cgr)
    return ExtractedRuleRecord(
        cgr_key=key,
        rule_smarts=smarts,
        reactor_validation=rule.meta.get("reactor_validation"),
    )


_worker_state: dict | None = None


def _init_extraction_worker(config_dict: dict, ignore_errors: bool, fmt: str) -> None:
    """Process initializer: build config once per worker process."""
    global _worker_state
    _worker_state = {
        "config": RuleExtractionConfig(**config_dict),
        "ignore_errors": ignore_errors,
        "fmt": fmt,
    }


def _make_audit_entry(
    index: int,
    raw_item: object,
    fmt: str,
    stage: str,
    error_type: str,
    message: str,
) -> ErrorEntry:
    """Build an audit ErrorEntry tagged with the input ``line_number``.

    Audit entries describe non-error reasons a reaction did not contribute
    to the final rule set (multi-product skip, no-rules-extracted, all
    rules filtered out). They share the ErrorEntry shape so the parent can
    fold them into a single per-reaction audit file alongside true errors.
    """
    original, source_info = extract_origin_fields(raw_item, fmt)
    return ErrorEntry(
        original=original,
        source_info=source_info,
        stage=stage,
        error_type=error_type,
        message=tsv_safe(message),
        line_number=index,
    )


def source_stereo_record(reaction, index):
    return {
        "schema": 1,
        "reaction_index": index,
        "mapped_reaction": format(reaction, "m"),
        "source": {
            k: v
            for k, v in reaction.meta.items()
            if k.startswith("source_")
            or k in {"ID", "conditions", "procedure", "stereo_evidence"}
        },
        "events": stereo_events(reaction),
        "selectivity_evidence_status": "supplied"
        if reaction.meta.get("stereo_evidence")
        else "not_established_by_structure",
    }


def _extract_rules_batch_worker(
    batch: list[tuple[int, str]],
    *,
    config: RuleExtractionConfig | None = None,
    ignore_errors: bool = False,
    fmt: str = "smi",
    collect_stereo: bool = True,
) -> ExtractionBatchResult:
    """Top-level picklable worker function for rule extraction.

    Called by each worker process via ``process_pool_map_stream``.
    Requires ``_init_extraction_worker`` to have been called first.

    Rules are serialized to SMARTS strings (~200 B each) rather than
    sending ReactionContainer objects (~19 KB each) over IPC.

    :param batch: List of ``(index, raw_string)`` pairs.
    :return: ExtractionBatchResult with rule SMARTS strings plus lightweight
        validation metadata, errors, and the count of skipped multi-product
        reactions.
    """
    if config is None:
        if _worker_state is None:
            raise RuntimeError(
                "Extraction worker requires configuration or initialization"
            )
        config = _worker_state["config"]
        ignore_errors = _worker_state["ignore_errors"]
        fmt = _worker_state["fmt"]

    rule_records: list[tuple[int, list[ExtractedRuleRecord], str]] = []
    errors: list[ErrorEntry] = []
    audit_entries: list[ErrorEntry] = []
    n_multi_product = 0
    stereo_records = []
    for index, raw_item in batch:
        try:
            reaction = parse_reaction(
                raw_item, fmt=fmt, ignore_stereo=config.ignore_stereo
            )
            if collect_stereo:
                stereo_records.append(source_stereo_record(reaction, index))
            product_smi = str(unite_molecules(reaction.products))
            rules_payload, skipped = extract_rule_components(
                config, reaction, as_records=True
            )
            if skipped:
                n_multi_product += 1
                audit_entries.append(
                    _make_audit_entry(
                        index,
                        raw_item,
                        fmt,
                        "extract_rules",
                        "SkippedMultiProduct",
                        "single_product_only=True and reaction has multiple "
                        "products after reagent removal",
                    )
                )
                continue
            if not rules_payload:
                audit_entries.append(
                    _make_audit_entry(
                        index,
                        raw_item,
                        fmt,
                        "extract_rules",
                        "NoRulesExtracted",
                        "reaction parsed successfully but no rules were extracted",
                    )
                )
                continue
            rule_records.append((index, rules_payload, product_smi))
        except Exception as e:
            if not ignore_errors:
                raise
            orig, source_info = extract_origin_fields(raw_item, fmt)
            etype = type(e).__qualname__
            stage = e.stage if hasattr(e, "stage") else "extract_rules"
            errors.append(
                ErrorEntry(
                    original=orig,
                    source_info=source_info,
                    stage=stage,
                    error_type=etype,
                    message=tsv_safe(str(e)),
                    line_number=index,
                )
            )
    return ExtractionBatchResult(
        rule_records=rule_records,
        errors=errors,
        n_multi_product=n_multi_product,
        audit_entries=audit_entries,
        stereo_records=stereo_records,
    )


def _extraction_batches(config, reader, num_cpus, batch_size, ignore_errors):
    """Yield results in input order; only scheduling differs between modes."""
    if num_cpus <= 1:
        for row in enumerate(reader):
            yield _extract_rules_batch_worker(
                [row], config=config, ignore_errors=ignore_errors, fmt=reader.format
            )
        return

    worker_timeout = batch_size * config.worker_timeout_per_reaction

    def timeout_result(error, batch):
        message = (
            f"rule extraction batch exceeded {worker_timeout:g}s timeout "
            f"({config.worker_timeout_per_reaction:g}s/reaction * batch_size={batch_size}): {error}"
        )
        errors = [
            _make_audit_entry(
                index, raw, reader.format, "extract_rules", "TimeoutError", message
            )
            for index, raw in batch
        ]
        return ExtractionBatchResult(rule_records=[], errors=errors, n_multi_product=0)

    batches = (
        list(enumerate(chunk, offset))
        for offset, chunk in reader.iter_chunks(batch_size)
    )
    # No worker recycling: max_tasks_per_child can hang in CPython 3.13/3.14.
    results = process_pool_map_stream(
        batches,
        _extract_rules_batch_worker,
        max_workers=num_cpus,
        max_pending=4 * num_cpus,
        ordered=True,
        initializer=_init_extraction_worker,
        initargs=(config.to_dict(), ignore_errors, reader.format),
        timeout=worker_timeout,
        on_timeout=timeout_result,
    )
    with graceful_shutdown() as stop, closing(results):
        for result in results:
            if stop.is_set():
                break
            yield result


def _report_path(explicit, default: str, ignore_errors: bool) -> Path | None:
    if explicit is not None:
        return Path(explicit)
    return Path(default) if ignore_errors else None


def extract_rules_from_reactions(
    config: RuleExtractionConfig,
    reaction_data_path: str,
    reaction_rules_path: str,
    num_cpus: int,
    batch_size: int,
    *,
    ignore_errors: bool = False,
    error_file_path: str | Path | None = None,
    audit_file_path: str | Path | None = None,
) -> None:
    """
    Extracts reaction rules from a set of reactions based on the given configuration.
    This function uses ProcessPoolExecutor for parallel processing of reactions in
    batches to extract reaction rules. Extracted rules and their statistics are
    collected, then saved as a TSV file.

    :param config: Configuration settings for rule extraction, including file paths,
        batch size, and other parameters.
    :param reaction_data_path: Path to the file containing reaction database.
    :param reaction_rules_path: Name of the file to store the extracted rules.
    :param num_cpus: Number of CPU cores to use for processing. Defaults to 1.
    :param batch_size: Number of reactions to process in each batch. Defaults to 10.
    :param ignore_errors: If True, log extraction failures and keep processing.
    :param error_file_path: Path to write failed reactions (TSV). If None and
        ``ignore_errors`` is True, defaults to ``<output>.errors.tsv``.
    :param audit_file_path: Path to write the per-reaction audit TSV (one row
        per non-retained reaction, sorted by input line). If None and
        ``ignore_errors`` is True, defaults to ``<output>.audit.tsv``. The
        audit complements the streaming error file: errors record what
        crashed during workers, the audit records every reaction whose rules
        did not survive sort (multi-product skip, no-rules-extracted,
        below-min-popularity, reactor-validation-failed).
    :return: None

    """

    base, _ = splitext(reaction_rules_path)
    error_path = _report_path(error_file_path, f"{base}.errors.tsv", ignore_errors)
    audit_path = _report_path(audit_file_path, f"{base}.audit.tsv", ignore_errors)
    results = _results.ExtractionResults()

    # The spool spans both passes, including failures before policy generation.
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as products:
        with ExitStack() as stack:
            errors = None
            if error_path is not None:
                errors = stack.enter_context(error_path.open("w", encoding="utf-8"))
                write_error_tsv_header(errors)
            reader = RawReactionReader(reaction_data_path)
            stereo = stack.enter_context(
                open(f"{base}.stereo.jsonl", "w", encoding="utf-8")
            )
            batches = _extraction_batches(
                config, reader, num_cpus, batch_size, ignore_errors
            )
            stack.enter_context(closing(batches))
            bar = stack.enter_context(
                tqdm(
                    desc="Number of reactions processed: ",
                    bar_format="{desc}{n} [{elapsed}]",
                )
            )
            for batch in batches:
                count = results.consume(
                    batch, products_file=products, stereo_file=stereo, error_file=errors
                )
                bar.update(count)
        products.seek(0)
        results.write(
            config,
            reaction_data_path,
            base,
            products,
            error_path=error_path,
            audit_path=audit_path,
        )
