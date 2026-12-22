"""Conservative reconstruction of stereo inherited from purchased leaves.

Unchanged mapped carbon tetrahedra, ordinary double bonds and allenes are supported.
The result establishes a structural contract, never experimental selectivity.
Search invokes this audit before accepting a stereo-bearing terminal route.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import islice
from typing import Any, ClassVar

from chython import inchi_key
from chython.containers import MoleculeContainer, ReactionContainer

from synplan.chem.building_blocks import BuildingBlockCatalogue
from synplan.chem.building_blocks.core import match_building_blocks
from synplan.chem.building_blocks.stereo import (
    matches_selected,
    record_molecule,
    selected_record,
)
from synplan.chem.mapping import MappingBudgetExceeded, bounded_mappings
from synplan.chem.reaction.routes.route import Route, Step
from synplan.chem.stereo import (
    REVIEWABLE_STEREO_REASONS,
    StereoRequirement,
    UnresolvedStereo,
    assign_stereo,
    atom_owners,
    has_stereo_groups,
    local_environment,
    stereo_requirements,
    stereo_sign,
    transfer_stereo,
)
from synplan.chem.stereo_evidence import chemistry_assessment


@dataclass
class StereoAudit:
    """The original prediction is untouched; ``route`` is inferred reconstruction.

    ``ledger`` and ``issues`` contain JSON-compatible dictionaries. Step numbers
    are zero-based indices into the input Route's forward-ordered steps.
    """

    original_target: str
    route: Route | None = None
    ledger: list[dict[str, Any]] = field(default_factory=list)
    issues: list[dict[str, Any]] = field(default_factory=list)
    assigned_stereo: ClassVar[str] = "inferred_during_reconstruction"
    chemistry_scope: ClassVar[str] = (
        "graph inheritance only; conditions and epimerization unverified"
    )

    @property
    def supported(self) -> bool:
        return self.route is not None and not self.issues

    def add_issue(self, exc, step=None, leaf=None, req=None):
        self.issues.append(
            {
                "reason": exc.reason,
                "detail": str(exc),
                "step": step,
                "leaf": leaf,
                "target_atoms": list(req.target_atoms) if req else None,
                **exc.context,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_target": self.original_target,
            "supported": self.supported,
            "status": "inherited_from_stock"
            if self.supported
            else "unresolved_proposal",
            "assigned_stereo": self.assigned_stereo,
            "chemistry_scope": self.chemistry_scope,
            "first_responsible": self.issues[0] if self.issues else None,
            "issues": self.issues,
            "ledger": self.ledger,
            # The ordinary exporter normalises molecules; this sidecar explicitly
            # preserves every assigned molecule and full mapped reaction instead.
            "reconstructed_steps": [format(s.reaction, "m") for s in self.route.steps]
            if self.route is not None
            else None,
        }


def connectivity_copy(mol: MoleculeContainer) -> MoleculeContainer:
    copy = mol.copy()
    copy.clean_stereo()
    return copy


def connectivity_key(mol: MoleculeContainer) -> str:
    return str(connectivity_copy(mol))


def molecule_mappings(
    source: MoleculeContainer, dest: MoleculeContainer, cap: int
) -> list[dict[int, int]]:
    a, b = connectivity_copy(source), connectivity_copy(dest)
    if str(a) != str(b):
        raise UnresolvedStereo(
            "mapping_or_representation_unresolved",
            "inconsistent adjacent molecule structures",
        )
    return enumerate_correspondences(a, b, cap)


def enumerate_correspondences(a, b, cap):
    """Require a complete enumeration within both the budget and the count limit."""
    try:
        mappings = list(islice(bounded_mappings(a, b), cap + 1))
    except MappingBudgetExceeded as error:
        raise UnresolvedStereo(
            "mapping_or_representation_unresolved", str(error)
        ) from error
    if len(mappings) > cap:
        raise UnresolvedStereo(
            "mapping_or_representation_unresolved",
            f"isomorphism enumeration exceeded {cap}; no arbitrary mapping selected",
        )
    if not mappings:
        raise UnresolvedStereo(
            "mapping_or_representation_unresolved", "no complete atom correspondence"
        )
    return mappings


def orientation_key(
    mol: MoleculeContainer,
    reqs: tuple[StereoRequirement, ...],
    *,
    by_requirement: bool = False,
) -> tuple:
    """Keep stereo-distinct atom correspondences even for symmetric molecules."""
    out = []
    for req in reqs:
        if req.kind == "tetrahedron":
            n = req.atoms[0]
            native = mol._translate_tetrahedron_sign(n, req.environment, req.sign)
            sign = mol._translate_tetrahedron_sign(
                n, tuple(sorted(mol.stereogenic_tetrahedrons[n])), native
            )
            atoms = req.atoms
        elif req.kind == "allene":
            center = req.atoms[0]
            n1, n2 = req.environment
            native = mol._translate_allene_sign(center, n1, n2, req.sign)
            env = mol.stereogenic_allenes[center][:2]
            sign = mol._translate_allene_sign(center, *env, native)
            atoms = (center,)
        else:
            n, m = atoms = tuple(sorted(req.atoms))
            start, end = req.atoms
            n1, n2 = req.environment
            native = mol._translate_cis_trans_sign(start, end, n1, n2, req.sign)
            env = (
                min(k for k in mol.neighbor_numbers(n) if k != m),
                min(k for k in mol.neighbor_numbers(m) if k != n),
            )
            sign = mol._translate_cis_trans_sign(n, m, *env, native)
        out.append((req.target_atoms if by_requirement else (), req.kind, atoms, sign))
    return frozenset(out)


def mappings_by_orientation(source, dest, reqs, cap):
    """Group compatible mappings by the configuration they impose on dest."""
    groups = {}
    for mapping in molecule_mappings(source, dest, cap):
        translated = tuple(r.remap(mapping) for r in reqs)
        # Missing signs can be assigned when reconstructing a route.
        if all(stereo_sign(dest, r) in (None, r.sign) for r in translated):
            key = orientation_key(dest, translated)
            _, equivalent = groups.setdefault(key, (translated, []))
            equivalent.append(mapping)
    return groups


def align_stereo(
    source: MoleculeContainer,
    dest: MoleculeContainer,
    reqs: tuple[StereoRequirement, ...],
    cap: int,
) -> tuple[tuple[StereoRequirement, ...], dict[int, int], list[dict[int, int]]]:
    choices = mappings_by_orientation(source, dest, reqs, cap)
    if not choices:
        raise UnresolvedStereo(
            "configuration_contradicted",
            "opposite mapped configuration in adjacent molecule records",
        )
    if len(choices) != 1:
        raise UnresolvedStereo(
            "mapping_or_representation_unresolved",
            f"{len(choices)} stereo-distinct atom correspondences",
        )
    ((required, equivalent),) = choices.values()
    return required, equivalent[0], equivalent


def mapped_atoms(side):
    atoms = {}
    for mol in side:
        for n, atom in mol.atoms():
            if n in atoms:
                raise UnresolvedStereo(
                    "mapping_or_representation_unresolved",
                    f"duplicate mapped atom {n} on reaction side",
                )
            atoms[n] = atom.atomic_number, atom.isotope
    return atoms


def validate_mapping(reaction: ReactionContainer) -> None:
    reactants = mapped_atoms(reaction.reactants)
    products = mapped_atoms(reaction.products)
    for n in reactants.keys() & products.keys():
        if reactants[n] != products[n]:
            raise UnresolvedStereo(
                "mapping_or_representation_unresolved",
                f"element/isotope changes at mapped atom {n}",
            )


def step_atom_owners(step, source):
    """Require a documented correspondence for every product atom."""
    if not source:
        raise UnresolvedStereo(
            "mapping_or_representation_unresolved",
            "no provenance for reaction atom correspondence",
        )
    validate_mapping(step.reaction)
    owners = atom_owners(step.reaction.reactants)
    if missing := set(step.product) - owners.keys():
        raise UnresolvedStereo(
            "mapping_or_representation_unresolved",
            f"product atoms {sorted(missing)} have no mapped reactant source",
        )
    return owners


def stock_bucket(mol, catalogue, key, cap):
    bucket = match_building_blocks(catalogue, key)
    if selected := mol.meta.get("selected_stock"):
        bucket = tuple(r for r in bucket if matches_selected(r, selected))
    if len(bucket) > cap:
        raise UnresolvedStereo(
            "stock_assessment_incomplete",
            f"stock bucket exceeds {cap} explicit records",
        )
    if has_stereo_groups(mol):
        raise UnresolvedStereo(
            "relative_or_mixture_stereo", "material/group semantics require review"
        )
    return bucket


def stock_candidate(record, constrained, rejected):
    """Respect the supplier declaration before considering atom correspondences."""
    key = record.inchikey
    absolute = record.stereo_type in ("", "absolute")
    if constrained and not absolute:
        rejected.append(
            dict(
                inchikey=key,
                reason="unconfirmed_supplier_stereo",
                stereo_type=record.stereo_type,
            )
        )
        return None
    try:
        candidate = record_molecule(record.smiles, key)
    except ValueError as error:
        rejected.append(
            dict(inchikey=key, reason="invalid_stock_record", detail=str(error))
        )
        return None
    grouped = has_stereo_groups(candidate)
    if constrained and grouped:
        rejected.append(dict(inchikey=key, reason="relative_or_mixture_stock"))
        return None
    if not absolute or grouped:
        return connectivity_copy(candidate)
    return candidate


def stock_alignments(mol, candidate, constraints, mappings):
    """Require an explicit matching sign for every constraint on purchased stock."""
    compatible = []
    for mapping in mappings:
        mapped = (r.remap(mapping) for r in constraints)
        if all(stereo_sign(candidate, r) == r.sign for r in mapped):
            compatible.append({v: k for k, v in mapping.items()})
    if compatible:
        verify_stock_orientation(mol, stereo_requirements(candidate), compatible)
    return compatible


def verify_stock_orientation(mol, reqs, compatible):
    """Extra configurations on a symmetric record must not depend on map choice."""
    orientations = {
        orientation_key(mol, tuple(r.remap(inverse) for r in reqs))
        for inverse in compatible
    }
    if len(orientations) > 1:
        raise UnresolvedStereo(
            "mapping_or_representation_unresolved",
            "stock record has stereo-distinct alignments",
        )


def match_stereo_stock(
    mol: MoleculeContainer,
    reqs: tuple[StereoRequirement, ...],
    catalogue: BuildingBlockCatalogue,
    cap: int,
) -> tuple[MoleculeContainer, dict[str, Any]]:
    key = inchi_key(mol)
    constraints = (*reqs, *stereo_requirements(mol))
    rejected = []
    bucket = stock_bucket(mol, catalogue, key, cap)
    source = connectivity_copy(mol)
    for record in bucket:
        candidate = stock_candidate(record, bool(constraints), rejected)
        if candidate is None:
            continue
        dest = connectivity_copy(candidate)
        if str(source) != str(dest):
            rejected.append(
                dict(inchikey=record.inchikey, reason="connectivity_bucket_only")
            )
            continue
        mappings = enumerate_correspondences(source, dest, cap)
        maps = stock_alignments(mol, candidate, constraints, mappings)
        if not maps:
            rejected.append(
                dict(
                    inchikey=record.inchikey,
                    reason="wrong_or_unspecified_configuration",
                )
            )
            continue
        selected = candidate.copy()
        selected.remap(maps[0].copy())
        record_data = {
            **selected_record(record),
            "record_to_route_atom_map": maps[0],
            "compatible_mapping_count": len(maps),
            "rejected_candidates": rejected,
        }
        selected.meta["selected_stock"] = record_data
        return selected, record_data
    raise UnresolvedStereo(
        "required_stock_unavailable",
        f"no explicit compatible record in {key[:14]}",
        connectivity_prefix=key[:14],
        rejected_candidates=rejected,
    )


def has_carbonyl_neighbor(product, n):
    for k in product.neighbor_numbers(n):
        if product.atom(k).atomic_number != 6:
            continue
        if any(
            int(b) == 2 and product.atom(j).atomic_number == 8
            for j, b in product.bond_items(k)
        ):
            return True
    return False


def chemistry_flags(
    product: MoleculeContainer, reqs: tuple[StereoRequirement, ...]
) -> list[dict[str, Any]]:
    """Structural review flags, with no claim about the unreported conditions."""
    flags = []
    for req in reqs:
        if req.kind != "tetrahedron":
            continue
        n = req.atoms[0]
        if product.atom(n).implicit_hydrogens and has_carbonyl_neighbor(product, n):
            flags.append(
                {
                    "target_atoms": req.target_atoms,
                    "atom": n,
                    "flag": "alpha_carbonyl_stereocentre",
                    "assessment": "review conditions for epimerization; graph inheritance alone is insufficient",
                }
            )
    return flags


def inherit_stock_stereo(product, reactants):
    """Retain unchanged stock configurations unless symmetry removes a centre."""
    for precursor in reactants:
        for req in stereo_requirements(precursor):
            if all(product.has_atom(n) for n in req.atoms) and all(
                local_environment(product, n) == local_environment(precursor, n)
                for n in req.atoms
            ):
                # Non-required stock stereo can disappear by symmetry;
                # target-linked obligations are checked immediately below.
                with suppress(UnresolvedStereo):
                    assign_stereo(product, req)


@dataclass
class StereoReconstruction:
    """Track constraints backward and the same assigned intermediates forward."""

    result: StereoAudit
    cap: int
    requirements: dict[int, tuple[StereoRequirement, ...]] = field(default_factory=dict)
    assignments: dict[int, MoleculeContainer] = field(default_factory=dict)
    reviewed_steps: set[int] = field(default_factory=set)

    def align_target(self, original, target, allow_unconstrained):
        required = stereo_requirements(original)
        if has_stereo_groups(original):
            raise UnresolvedStereo(
                "relative_or_mixture_stereo",
                "target material/group semantics require review",
            )
        if not required and not allow_unconstrained:
            raise UnresolvedStereo(
                "mapping_or_representation_unresolved",
                "original target has no supported explicit stereo requirement",
            )
        required, mapping, equivalent_mappings = align_stereo(
            original, target, required, self.cap
        )
        self.requirements[id(target)] = required
        self.result.ledger.append(
            {
                "stage": "target",
                "mapping": mapping,
                "equivalent_mappings": equivalent_mappings,
                "requirements": [r.__dict__ for r in required],
            }
        )

    def product_requirements(self, index, product):
        """Merge explicit stereo with requirements inherited from later steps."""
        reqs = self.requirements.get(id(product), ())
        try:
            reqs = tuple(dict.fromkeys((*reqs, *stereo_requirements(product))))
            self.requirements[id(product)] = reqs
        except UnresolvedStereo as exc:
            self.result.add_issue(exc, index)
        return reqs

    def trace_step(self, index, step, source):
        if chemistry_assessment(step.reaction) == "accepted":
            self.reviewed_steps.add(index)
        reqs = self.product_requirements(index, step.product)
        entry = {
            "stage": "step",
            "step": index,
            "mapping_source": source,
            "source_reaction": step.reaction.meta.get("stereo_source_reaction"),
            "source_atom_rebase": step.reaction.meta.get("stereo_atom_rebase"),
            "reaction_before": format(step.reaction, "m"),
            "requirements": [r.__dict__ for r in reqs],
            "transfers": [],
            "conditions": "not_evaluated",
            "chemistry_flags": chemistry_flags(step.product, reqs),
        }
        self.result.ledger.append(entry)
        try:
            owners = step_atom_owners(step, source)
        except UnresolvedStereo as exc:
            self.result.add_issue(exc, index)
            return
        for req in reqs:
            transfer = self.trace_requirement(index, step, req, owners)
            if transfer is not None:
                entry["transfers"].append(transfer)

    def trace_requirement(self, index, step, req, owners):
        try:
            assign_stereo(step.product, req)
            slot = transfer_stereo(
                step.product, step.reaction.reactants, req, owners=owners
            )
        except UnresolvedStereo as exc:
            if index in self.reviewed_steps and exc.reason in REVIEWABLE_STEREO_REASONS:
                return dict(
                    target_atoms=req.target_atoms,
                    configuration="scoped_chemist_assessment",
                )
            self.result.add_issue(exc, index, req=req)
            return None
        child_id = id(step.reaction.reactants[slot])
        self.requirements[child_id] = (*self.requirements.get(child_id, ()), req)
        return dict(
            target_atoms=req.target_atoms,
            reactant_slot=slot,
            atoms=req.atoms,
            configuration="mapped_orientation_retained",
        )

    def can_assume_trivial(self, leaf, min_mol_size):
        if not 0 < len(leaf) <= min_mol_size:
            return False
        return not self.requirements.get(id(leaf)) and not stereo_requirements(leaf)

    def select_leaf(self, index, leaf, catalogue, min_mol_size):
        reqs = self.requirements.get(id(leaf), ())
        entry = {
            "stage": "leaf",
            "leaf": index,
            "required_smiles": format(leaf, "m"),
            "requirements": [r.__dict__ for r in reqs],
        }
        self.result.ledger.append(entry)
        try:
            selected, record = match_stereo_stock(leaf, reqs, catalogue, self.cap)
            self.assignments[id(leaf)] = selected
            entry["selected_stock"] = record
        except UnresolvedStereo as exc:
            if exc.reason == "required_stock_unavailable" and self.can_assume_trivial(
                leaf, min_mol_size
            ):
                selected = leaf.copy()
                selected.meta["assumed_trivial"] = min_mol_size
                self.assignments[id(leaf)] = selected
                entry["assumed_trivial"] = min_mol_size
                return
            self.result.add_issue(exc, leaf=index)
            self.result.issues[-1]["target_atoms"] = sorted(
                {n for r in reqs for n in r.target_atoms}
            )

    def replay_step(self, index, step):
        reactants = tuple(self.assignments[id(m)] for m in step.reaction.reactants)
        product = step.product.copy()
        product.clean_stereo()
        inherit_stock_stereo(product, reactants)
        reqs = self.requirements.get(id(step.product), ())
        for req in reqs:
            if index in self.reviewed_steps:
                assign_stereo(product, req)
            if stereo_sign(product, req) != req.sign:
                self.result.add_issue(
                    UnresolvedStereo(
                        "configuration_contradicted",
                        "forward replay did not reproduce assigned configuration",
                    ),
                    index,
                    req=req,
                )
        self.assignments[id(step.product)] = product
        products = tuple(
            product if m is step.product else m.copy() for m in step.reaction.products
        )
        reaction = ReactionContainer(
            reactants,
            products,
            [m.copy() for m in step.reaction.reagents],
            meta=deepcopy(step.reaction.meta),
            name=step.reaction.name,
        )
        self.result.ledger.append(
            {
                "stage": "forward",
                "step": index,
                "reaction_after": format(reaction, "m"),
                "required_configurations_checked": len(reqs),
            }
        )
        return Step(reaction, product, step.origin, step.conditions)

    def replay(self, route, provenance):
        """Publish the complete route only after all mapped signs have been checked."""
        steps = tuple(self.replay_step(i, step) for i, step in enumerate(route.steps))
        if not self.result.issues:
            self.result.route = Route(steps, provenance=provenance)


def audit_stereo_inheritance(
    route: Route,
    original_target: MoleculeContainer,
    catalogue: BuildingBlockCatalogue,
    *,
    mapping_sources: Mapping[int, str],
    max_mappings: int = 256,
    allow_unconstrained_target: bool = False,
    min_mol_size: int = 0,
) -> StereoAudit:
    """Reconstruct a detached Route without modifying input molecules or provenance.

    ``mapping_sources`` supplies the provenance of *the current reaction maps*
    for every zero-based step (e.g. patent ID, or planner export path/rule ID).
    It must not be supplied for atom numbers invented while parsing unmapped
    SMILES. Missing evidence abstains. Maps are checked for conservation and
    local environments; source provenance is not proof of experimental mapping.

    By default all leaves require catalogue records. A positive ``min_mol_size``
    permits assumed-trivial leaves only when they carry no stereo requirements.
    No incomplete reconstruction is returned as a supported route. Callers must
    preserve the original source serialization before using lossy route readers.
    """
    if max_mappings < 1:
        raise ValueError("max_mappings must be positive")
    original_target = original_target.copy()
    working = deepcopy(route)
    result = StereoAudit(format(original_target, "m"))
    reconstruction = StereoReconstruction(result, max_mappings)
    try:
        reconstruction.align_target(
            original_target, working.target, allow_unconstrained_target
        )
    except UnresolvedStereo as exc:
        result.add_issue(exc)
        return result

    for index in reversed(range(len(working.steps))):
        reconstruction.trace_step(
            index, working.steps[index], mapping_sources.get(index)
        )
    for index, leaf in enumerate(working.leaves()):
        reconstruction.select_leaf(index, leaf, catalogue, min_mol_size)
    if not result.issues:
        reconstruction.replay(working, route.provenance)
    return result


__all__ = ["StereoAudit", "StereoRequirement", "audit_stereo_inheritance"]
