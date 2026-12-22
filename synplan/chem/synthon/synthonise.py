"""Building-block synthonisation: 147 rule programs, 4 execution strategies, the keepPG policy."""

import warnings
from collections import deque
from dataclasses import dataclass

from chython import smarts, smiles, synthon_smiles
from chython.containers import MoleculeContainer, SynthonContainer

from synplan.chem.building_blocks import BuildingBlock
from synplan.chem.synthon.classify import BBClassifier, SynthonDataError
from synplan.chem.synthon.config import SynthonConfig, load_data
from synplan.chem.synthon.transformer import SynthonTransformer
from synplan.chem.utils import StereoDiscardedWarning, safe_canonicalization


def _canonical_solvents(patterns: tuple[str, ...]) -> frozenset[str]:
    """Canonicalise the strip list once, without warning about its own stereochemistry.

    Maleic and fumaric acid carry E/Z that ``safe_canonicalization`` discards, which is
    correct here — both are being stripped either way — but the warning fired at import,
    before any user molecule existed, and taught people to ignore it.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", StereoDiscardedWarning)
        return frozenset(str(safe_canonicalization(smiles(s))) for s in patterns)


# solvents and counterions dropped from a multi-component input, canonicalised once at import
# (the reference re-canonicalises this list on every call)
_SOLVENTS = _canonical_solvents(
    (
        "OC(=O)C(=O)O",
        "CC(=O)O",
        "OS(=O)(=O)O",
        "[O-]Cl(=O)(=O)=O",
        "OP(=O)(O)O",
        "OC(=O)C(F)(F)F",
        "OS(=O)(=O)C(F)(F)F",
        "OC(=O)O",
        "[O-]S(=O)(=O)C(F)(F)F",
        "OC=O",
        r"OC(=O)/C=C\C(=O)O",
        "[O-]C(=O)C(F)(F)F",
        "OC(=O)/C=C/C(=O)O",
    )
)
# a 4-component ester mixture the reference rejects outright
_JUNK_MIXTURE = "[#6]-[#6]-[#8]-[#6].[#6]-[#8]-[#6](-[#6])=O.[#6]-[#8]-[#6](-[#6])=O.[#6]-[#8]-[#6](-[#6])=O"
# a poly-functional class whose second functionality is one of these IS a protecting group, so
# the protected intermediate can be thrown away
_PG_TOKENS = ("Nboc", "Ncbz", "Nfmoc", "Ester", "TFAc")
# ponytail: one unexplained upstream exemption from the mono-class skip; kept verbatim because
# no reason is recorded anywhere. Upgrade path: ask a chemist, then delete or generalise.
_MONO_SKIP_EXEMPT = frozenset({"Bifunctional_NbnDi_Amines"})

_AZOLE = "[nH;r5;!$(nc=O)]"
_AZOLE_RULE = "[n;H1;r5:1]>>[n_nuc:1]"
_BIACID_QUERY = (
    "[O;$([O]=[C]([#6])[OD1])].[O;$([O]([CH3])[C]([#6])=[O]),$([O]([CH2][CH3])[C]([#6])=[O]),"
    "$([O]([CH2]c1[cH][cH][cH][cH][cH]1)[C]([#6])=[O]),"
    "$([O]([C]([CH3])([CH3])[CH3])[C]([#6])=[O]),$([O]([CH2][CH]=[CH2])[C]([#6])=[O])]"
)
_BIACID_RULE = (
    "[O;$([O]([C])[C]([#6])=[O]):1][C;$([CH3]),$([CH2][CH3]),$([CH2]c1[cH][cH][cH][cH][cH]1),"
    "$([C]([CH3])([CH3])[CH3]),$([CH2][CH]=[CH2]):2]>>[OH;+0:1]"
)
# the Esters_Esters fallback the reference hard-codes inline when nothing else fired
_ESTER_FALLBACK = (
    "[C;$([C](=[O])[#6]):1][O:2]>>[C;+0_elec:1]",
    "[O;!R;$([O]([C](=[O])[#6])[$([CX4]),$([c])]):1][C;$([C](=[O])):2]>>[O;+0_nuc:1]",
)

Synthons = dict[str, set[str]]


@dataclass(frozen=True, slots=True)
class Step:
    """One `|`-separated step of a rule program. `variants` are its alternative labellings."""

    variants: tuple[SynthonTransformer, ...]
    is_pg_removal: bool
    keeps_protected: bool


@dataclass(frozen=True, slots=True)
class Program:
    name: str
    strategy: str
    func: int
    first_as_prep: bool
    steps: tuple[Step, ...]


def _parse(smi: str) -> SynthonContainer:
    return safe_canonicalization(synthon_smiles(smi))


def _key(product: SynthonContainer) -> str:
    """Raw transformer output is not canonical, and `Fragmenter` only ever looks up canonical
    synthons, so a raw key is an entry the stock can never serve."""
    return str(safe_canonicalization(product))


def _merge(into: Synthons, other: Synthons) -> Synthons:
    for key, classes in other.items():
        into.setdefault(key, set()).update(classes)
    return into


def _apply(step: Step, molecule: SynthonContainer) -> list[SynthonContainer]:
    return [product for rule in step.variants for product in rule(molecule)]


def _keep(product: SynthonContainer, before: int) -> bool:
    """A step must ADD a label when its input already carried one."""
    return not before or len(product.synthon_labels) > before


def _one_azole_nucleophile(product: SynthonContainer) -> bool:
    """An azole ring may give up only one N-H. chython's tautomer standardisation moves that H off
    the labelled nitrogen, so `[n;H1;r5]` matches the same site a second time and the double label
    reassembles to a quaternary N."""
    labelled = {
        n for n in product.synthon_labels if product.atom(n).atomic_symbol == "N"
    }
    return all(len(labelled.intersection(ring)) < 2 for ring in product.sssr)


def marking_products(step: Step, parent: SynthonContainer):
    before = len(parent.synthon_labels)
    return [product for product in _apply(step, parent) if _keep(product, before)]


def polymer_terminals(step, initial):
    frontier = deque([initial])
    seen = {initial}
    while frontier:
        key = frontier.popleft()
        products = marking_products(step, _parse(key))
        if not products and key != initial:
            yield key
        children = dict.fromkeys(_key(product) for product in products)
        unseen = [child for child in children if child not in seen]
        seen.update(unseen)
        frontier.extend(unseen)


def protecting_group_sections(steps):
    """Split marking steps at each protecting-group removal."""
    sections, current = [], []
    for step in steps:
        if step.is_pg_removal:
            sections.append((tuple(current), step))
            current = []
        else:
            current.append(step)
    sections.append((tuple(current), None))
    return sections


@dataclass(frozen=True)
class ProtectionPolicy:
    program: Program
    two_pgs: bool

    @property
    def single_pg_trifunctional(self):
        return self.program.func == 3 and not self.two_pgs

    @property
    def initial_depth(self):
        if self.single_pg_trifunctional and all(
            group in self.program.name for group in ("Ester", "Acid")
        ):
            return 3
        if self.program.func == 2 or (self.two_pgs and self.program.func == 3):
            return 1
        return 2

    @property
    def min_labels(self):
        # Only deprotect when every unprotected group has already been marked,
        # except the Ester and AlkyneCH programs which allow partial marking.
        if self.single_pg_trifunctional and not any(
            group in self.program.name for group in ("Ester", "AlkyneCH")
        ):
            return 2
        return 0


class ProgramRunner:
    """Execute one marking program on a molecule."""

    def __init__(self, program: Program, keep_pg: bool):
        self.program = program
        self.keep_pg = keep_pg

    def run(self, molecule, inherited):
        steps = self.program.steps
        if self.program.strategy == "polymer":
            return self.polymer(steps, molecule, inherited)
        if self.program.strategy == "protecting_group":
            return self.protecting_group(molecule, inherited)
        if self.program.strategy == "first_as_prep":
            return self.first_as_prep(steps, molecule, inherited)
        return self.normal(steps, molecule, inherited, self.program.func)

    def normal(self, steps, molecule, inherited, depth):
        """Each step applied independently; depth controls composition.

        In the upstream implementation, recursion followed an arbitrary hash-order
        pick and used a shared mutable default for consumed steps. Here all products
        are visited, and each branch retains only its own unused steps.
        """
        out: Synthons = {}
        for index, step in enumerate(steps):
            for product in marking_products(step, molecule):
                out.setdefault(_key(product), set()).update(
                    inherited | {self.program.name}
                )
                if depth > 1:
                    remaining = steps[:index] + steps[index + 1 :]
                    _merge(out, self.normal(remaining, product, inherited, depth - 1))
        return out

    def first_as_prep(self, steps, molecule, inherited):
        """Try each preparation transform until one fires, then mark its products."""
        for prep_index, step in enumerate(steps):
            products = _apply(step, molecule)
            if products:
                remaining = steps[prep_index + 1 :]
                break
        else:
            return {str(molecule): set(inherited)}
        prepared = {
            _key(product): inherited | {self.program.name} for product in products
        }
        if not remaining:
            return prepared
        out = dict(prepared)
        for key in prepared:
            _merge(
                out,
                self.normal(
                    remaining,
                    _parse(key),
                    inherited,
                    max(self.program.func - 1, 1),
                ),
            )
        return out

    def polymer(self, steps, molecule, inherited):
        """Repeatedly strip every copy of a group, emitting only terminal molecules."""
        return {
            terminal: inherited | {self.program.name}
            for step in steps
            for terminal in polymer_terminals(step, str(molecule))
        }

    def deprotect(self, removal, synthons, min_labels=0):
        out: Synthons = {}
        for key, inherited in synthons.items():
            parent = _parse(key)
            if len(parent.synthon_labels) >= min_labels:
                for product in _apply(removal, parent):
                    out.setdefault(_key(product), set()).update(
                        inherited | {self.program.name}
                    )
        return out

    def mark_after_deprotection(self, steps, synthons):
        out = dict(synthons)
        for key, inherited in synthons.items():
            _merge(out, self.normal(steps, _parse(key), inherited, 1))
        return out

    def initial_stage(self, steps, molecule, inherited, policy):
        if self.program.first_as_prep:
            return self.first_as_prep(steps, molecule, inherited)
        return self.normal(steps, molecule, inherited, policy.initial_depth)

    def protecting_group(self, molecule, inherited):
        """Up to three marking stages separated by protecting-group removals."""
        sections = protecting_group_sections(self.program.steps)
        first, removal = sections[0]
        policy = ProtectionPolicy(self.program, len(sections) == 3)
        staged = self.initial_stage(first, molecule, inherited, policy)
        if removal is None:
            return staged

        out: Synthons = {}
        if self.keep_pg or removal.keeps_protected:
            _merge(out, staged)
        without_pg = self.deprotect(removal, staged, policy.min_labels)
        second, second_removal = sections[1]
        between = self.mark_after_deprotection(second, without_pg)
        # Upstream re-points PGremovalRule at the SECOND removal before this test.
        if not policy.two_pgs or self.keep_pg or second_removal.keeps_protected:
            _merge(out, between)
        if policy.two_pgs:
            without_two = self.deprotect(second_removal, between)
            last, _ = sections[2]
            _merge(out, self.mark_after_deprotection(last, without_two))
        return out


def parsed_synthons(synthons):
    return ((key, _parse(key)) for key in synthons)


def augment_synthons(parents, rule, name, accept=None):
    out: Synthons = {}
    step = Step((rule,), False, False)
    for parent, inherited in parents:
        for product in marking_products(step, parent):
            if accept is None or accept(product):
                out.setdefault(_key(product), set()).update(inherited | {name})
    return out


class BBSynthoniser:
    """Turns one building block into its synthons, keyed on the labelled canonical SMILES."""

    def __init__(
        self,
        config: SynthonConfig | None = None,
        classifier: BBClassifier | None = None,
    ) -> None:
        self.config = config or SynthonConfig()
        self.classifier = classifier or BBClassifier(self.config)
        self.programs = {p.name: p for p in self._load()}
        self._junk = smarts(_JUNK_MIXTURE)
        self._azole = smarts(_AZOLE)
        self._azole_rule = SynthonTransformer.from_smarts(_AZOLE_RULE)
        self._biacid = smarts(_BIACID_QUERY)
        self._biacid_rule = SynthonTransformer.from_smarts(_BIACID_RULE)
        self._ester_fallback = tuple(
            SynthonTransformer.from_smarts(r) for r in _ESTER_FALLBACK
        )

    def _load(self) -> list[Program]:
        records = load_data(self.config.marks_path)
        if len(records) != 147:
            raise SynthonDataError(f"{len(records)} rule programs, expected 147")
        out = []
        for record in records:
            steps = tuple(
                Step(
                    tuple(SynthonTransformer.from_smarts(v) for v in step["variants"]),
                    step["is_pg_removal"],
                    step["keeps_protected"],
                )
                for step in record["steps"]
            )
            out.append(
                Program(
                    record["name"],
                    record["strategy"],
                    record["func"],
                    record["first_as_prep"],
                    steps,
                )
            )
        return out

    def synthonise(
        self, molecule: MoleculeContainer, classes: list[str] | None = None
    ) -> tuple[Synthons, bool]:
        """(synthons, keep_pg_was_forced). The molecule must already be canonicalised."""
        if self._junk.is_substructure(molecule):
            return {}, False
        if classes is None:
            classes = self.initial_classes(molecule)
        if not classes:
            return {}, False
        poly = [c for c in classes if "Bifunctional" in c or "Trifunctional" in c]
        # A poly-functional BB whose second functionality is not a protecting group has
        # nothing to deprotect, so the protected form is kept regardless of the caller's keepPG.
        forced = any(not any(t in c for t in _PG_TOKENS) for c in poly)
        keep_pg = self.config.keep_protecting_groups or forced

        working = {str(molecule): set()}
        mono_results = self.run_mono_classes(classes, poly, working, keep_pg)
        final: Synthons = {}
        if keep_pg or not poly:
            _merge(final, mono_results)
        _merge(final, self.run_poly_classes(poly, working, keep_pg))
        self._post_hooks(molecule, classes, final, keep_pg)
        return final, forced

    def initial_classes(self, molecule):
        return [
            c
            for c in self.classifier.classify(molecule)
            if "MedChemHighlights" not in c and "DEL" not in c
        ]

    def run_poly_classes(self, poly, working, keep_pg):
        results: Synthons = {}
        for i, name in enumerate(poly):
            produced = self.run_class(name, working, keep_pg)
            _merge(results, produced)
            if i < len(poly) - 1:
                _merge(working, {k: v for k, v in produced.items() if k not in working})
        return results

    def run_mono_classes(self, classes, poly, working, keep_pg):
        results: Synthons = {}
        skip_tokens = {t for name in poly for t in name.split("_")}
        if _MONO_SKIP_EXEMPT.intersection(poly):
            skip_tokens.clear()
        for name in classes:
            if name in poly or any(t in name for t in skip_tokens):
                continue
            _merge(results, self.run_class(name, working, keep_pg))
            _merge(working, results)
        return results

    def run_class(self, name, synthons, keep_pg):
        results: Synthons = {}
        for key, inherited in synthons.items():
            _merge(results, self._run(name, _parse(key), inherited, keep_pg))
        return results

    def _run(
        self, name: str, molecule: SynthonContainer, inherited: set[str], keep_pg: bool
    ) -> Synthons:
        program = self.programs.get(name)
        if program is None:
            return {}
        return ProgramRunner(program, keep_pg).run(molecule, inherited)

    def _post_hooks(
        self,
        molecule: MoleculeContainer,
        classes: list[str],
        final: Synthons,
        keep_pg: bool,
    ) -> None:
        """Four hooks, in order. No framework: four calls."""
        for name in classes:
            if all(group in name for group in ("Trifunctional", "Ester", "Acid")):
                _merge(final, self._biacid_hook(final, name))
        _merge(final, self._azoles_hook(final))
        if not final and "Esters_Esters" in classes:
            _merge(final, self.ester_fallback(molecule))
        if "Ketones_Ketones" in classes:
            _merge(final, self._ketones_hook(final, keep_pg))

    def ester_fallback(self, molecule):
        fallback: Synthons = {}
        for rule in self._ester_fallback:
            for product in rule(_parse(str(molecule))):
                fallback.setdefault(_key(product), set()).add("Esters_Esters")
        return fallback

    def _biacid_hook(self, synthons: Synthons, name: str) -> Synthons:
        parents = (
            (parent, synthons[key])
            for key, parent in parsed_synthons(synthons)
            if self._biacid.is_substructure(parent)
        )
        return augment_synthons(parents, self._biacid_rule, name)

    def _azoles_hook(self, synthons: Synthons) -> Synthons:
        if not synthons:
            return {}
        parsed = list(parsed_synthons(synthons))
        most = max(len(parent.synthon_labels) for _, parent in parsed)
        parents = (
            (parent, synthons[key])
            for key, parent in parsed
            if len(parent.synthon_labels) == most
            and self._azole.is_substructure(parent)
        )
        return augment_synthons(
            parents, self._azole_rule, "nHAzoles_nHAzoles", _one_azole_nucleophile
        )

    def _ketones_hook(self, synthons: Synthons, keep_pg: bool) -> Synthons:
        """The one place a synthon re-enters the classifier — label-blind, via unlabelled()."""
        out: Synthons = {}
        parents = (
            (key, _parse(key))
            for key, inherited in synthons.items()
            if "Ketones_Ketones" in inherited
        )
        for key, parent in parents:
            inherited = synthons[key]
            names = (
                name
                for name in self.classifier.classify(parent.unlabelled())
                if "Alcohols" in name
            )
            for name in names:
                produced = self._run(name, parent, inherited, keep_pg)
                _merge(
                    out,
                    {
                        new_key: inherited | classes
                        for new_key, classes in produced.items()
                        if new_key not in synthons
                    },
                )
        return out

    def synthonise_smiles(self, smi: str) -> dict[str, dict]:
        """Component-aware entry point. Returns {synthon SMILES: {classes, component}}.

        One bad catalogue line must not take a worker down with it: 189k rows contain molecules
        chython cannot kekulise, and upstream calls `exit()` in four places, which is fatal
        inside a ProcessPoolExecutor.
        """
        out: dict[str, dict] = {}
        try:
            whole = smiles(smi)
            if not isinstance(whole, MoleculeContainer):
                return out
            components = list(whole.split())
        except Exception:
            return out
        if len(components) > self.config.max_components:
            return out
        for index, produced, forced in self.component_synthons(components):
            for key, classes in produced.items():
                record = out.setdefault(
                    key,
                    {"classes": set(), "component": index, "forced_keep_pg": forced},
                )
                record["classes"].update(classes)
        return out

    def component_synthons(self, components):
        strip_solvents = len(components) > 1 and self.config.ignore_solvents
        for index, component in enumerate(components):
            try:
                molecule = safe_canonicalization(component)
                if strip_solvents and str(molecule) in _SOLVENTS:
                    continue
                produced, forced = self.synthonise(molecule)
            except Exception:
                continue  # a per-molecule failure is data, not a bug
            yield index, produced, forced

    def synthonise_building_block(self, block: BuildingBlock) -> dict[str, dict]:
        """Synthonise a catalogue record through the existing SMILES entry point.

        Identity, vendor offers, and stereo metadata stay on ``block``; the
        synthon pipeline keeps its established component-aware behavior.
        """

        if not isinstance(block, BuildingBlock):
            raise TypeError("block must be a BuildingBlock")
        return self.synthonise_smiles(block.smiles)


def synthonise_batch(batch: list[str]) -> list[tuple[str, dict[str, dict]]]:
    """Picklable worker entry point: a batch of SMILES in, their synthons out.

    Batched because 189k items is ~380 tasks at 500 per batch, the same shape
    `standardize_smiles_batch` already uses. `_WORKER` costs 0.3 s per process, once.
    """
    return [(smi, _WORKER.synthonise_smiles(smi)) for smi in batch]


def classify_batch(batch: list[str]) -> list[tuple[str, list[str] | None]]:
    return [(smi, _WORKER.classifier.classify_smiles(smi)) for smi in batch]


_WORKER: BBSynthoniser | None = None


def init_worker(config: dict | None = None) -> None:
    """ProcessPoolExecutor initializer: build the 2401 compiled queries once per process.

    Neither BBSynthoniser nor a compiled QueryContainer can cross the process boundary, so the
    worker holds them in a module global instead.
    """
    global _WORKER
    _WORKER = BBSynthoniser(
        SynthonConfig.from_dict(config) if config else SynthonConfig()
    )


__all__ = [
    "BBSynthoniser",
    "Program",
    "Step",
    "classify_batch",
    "init_worker",
    "synthonise_batch",
]
