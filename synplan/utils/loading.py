"""Module containing functions for loading reaction rules, building blocks and
retrosynthetic models."""

import csv
import functools
import logging
import pickle
import shutil
import warnings
import zipfile
from itertools import chain, count
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Union

import yaml
from chython import smarts as smarts_parser
from chython.containers import ReactionContainer
from chython.files.daylight.tokenize import smarts_tokenize
from chython.reactor.reactor import Reactor
from huggingface_hub import file_exists, hf_hub_download, snapshot_download

from synplan.chem.building_blocks.io import load_building_blocks as load_building_blocks
from synplan.chem.reaction import CanonicalRetroReactor
from synplan.chem.reaction.config import ReactorConfig
from synplan.chem.reaction.rules.symmetry import needs_decollapsed_matches
from synplan.chem.utils import (
    AtomMappingCheck,
    reaction_string_mapping_status,
)

if TYPE_CHECKING:
    from synplan.mcts.config import CombinedPolicyConfig
    from synplan.mcts.evaluation import (
        EvaluationStrategy,
        ValueNetworkEvaluationStrategy,
    )
    from synplan.mcts.policy import CompositePolicy, TemplateBasedPolicy
    from synplan.ml.config import (
        PolicyNetworkConfig,
        ValueNetworkConfig,
    )
    from synplan.ml.networks.value import ValueNetwork

REPO_ID = "Laboratoire-De-Chemoinformatique/SynPlanner-data"
LEGACY_REPO_ID = "Laboratoire-De-Chemoinformatique/SynPlanner"
_MAX_REGULAR_ATOM_NUMBER = 10**9
logger = logging.getLogger(__name__)


def _extract_zip(zip_path: Path, out_dir: Path, *, verbose=False) -> None:
    """Extract a zip into `out_dir` only if its contents are missing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in zf.namelist():
            target = out_dir / name
            if not target.exists():
                zf.extract(name, out_dir)
                if verbose:
                    print(f"Extracted {name} to {out_dir}")


def download_file(repo, root, subfolder, filename):
    """Return the local path of one repository file, preserving subfolders."""
    return Path(
        hf_hub_download(
            repo_id=repo, subfolder=subfolder, filename=filename, local_dir=str(root)
        )
    )


def relocate_downloads(root, relocate_map):
    """Copy downloaded files into requested paths without replacing existing files."""
    for src_rel, dst_rel in (relocate_map or {}).items():
        src = root / src_rel
        dst = root / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)


def download_selected_files(
    files_to_get: list[tuple[str, str]],
    save_to: str | Path = "./tutorials/synplan_data",
    extract_zips: bool = True,
    relocate_map: dict[str, str] | None = None,
    repo_id: str | None = None,
) -> Path:
    """
    Download specific files from the Hugging Face repo.

    Parameters
    ----------
    files_to_get : list of (subfolder, filename)
        Example: [("building_blocks", "building_blocks_em_sa_ln.smi.zip"),
                  ("uspto", "uspto_reaction_rules.pickle"),
                  ("weights", "ranking_policy_network.ckpt")]
    save_to : path
        Where to save everything locally.
    extract_zips : bool
        If True, extract .zip files to their containing folder.
    relocate_map : dict[str, str]
        Optional map { "weights/ranking_policy_network.ckpt": "uspto/weights/ranking_policy_network.ckpt" }
        to copy/move files after download to match test paths.
    repo_id : str or None
        Override the HuggingFace repo ID. Defaults to ``REPO_ID``.
    """
    repo = repo_id or REPO_ID
    root = Path(save_to).resolve()
    root.mkdir(parents=True, exist_ok=True)

    for subfolder, filename in files_to_get:
        local_path = download_file(repo, root, subfolder, filename)
        if extract_zips and local_path.suffix == ".zip":
            _extract_zip(local_path, local_path.parent)

    relocate_downloads(root, relocate_map)
    return root


def download_unpack_data(filename, subfolder, save_to=".", repo_id=None):
    repo = repo_id or REPO_ID
    if isinstance(save_to, str):
        save_to = Path(save_to).resolve()
        save_to.mkdir(exist_ok=True)

    file_path = download_file(repo, save_to, subfolder, filename)

    if file_path.suffix == ".zip":
        with zipfile.ZipFile(file_path, "r") as zip_ref:
            # Extract the single file in the zip
            zip_ref.extractall(save_to)
            extracted_file = save_to / zip_ref.namelist()[0]

        file_path.unlink()

        return extracted_file
    else:
        return file_path


def download_preset(
    preset_name: str = "synplanner-gps-mcule-molport",
    save_to: str | Path = ".",
    repo_id: str | None = None,
) -> dict[str, Path]:
    """Download a ready-to-use data preset from HuggingFace.

    The preset YAML lists explicit file paths under a ``files:`` key.
    Each file is downloaded into the ``save_to`` directory, preserving
    the repository folder structure. For ``.ckpt`` entries, a same-name
    ``.onnx`` file in the same remote folder is preferred when available.

    :param preset_name: Name of the preset (e.g. ``"synplanner-gps-mcule-molport"``).
    :param save_to: Local directory to save downloaded files.
    :param repo_id: Override the HuggingFace repo ID.
    :return: Dict mapping component keys to local file paths.
    """
    repo = repo_id or REPO_ID
    root = Path(save_to).resolve()
    root.mkdir(parents=True, exist_ok=True)

    # 1. Download and parse preset YAML
    preset_path = download_file(repo, root, "presets", f"{preset_name}.yaml")
    with open(preset_path, encoding="utf-8") as f:
        preset = yaml.safe_load(f)

    # 2. Download each file listed in the preset
    result: dict[str, Path] = {}
    for key, repo_path in preset.get("files", {}).items():
        parts = PurePosixPath(repo_path)
        if parts.suffix == ".ckpt" and file_exists(
            repo_id=repo, filename=str(parts.with_suffix(".onnx"))
        ):
            parts = parts.with_suffix(".onnx")
        result[key] = download_file(repo, root, str(parts.parent), parts.name)

    return result


def download_all_data(save_to="."):
    """Download all data from the legacy HuggingFace repo.

    .. deprecated::
        Use :func:`download_preset` instead.
    """
    warnings.warn(
        "download_all_data() is deprecated. Use download_preset() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    dir_path = snapshot_download(repo_id=LEGACY_REPO_ID, local_dir=save_to)
    dir_path = Path(dir_path).resolve()
    for zip_file in dir_path.rglob("*.zip"):
        _extract_zip(zip_file, zip_file.parent, verbose=True)


@functools.cache
def load_reaction_rules(
    file: str,
    reactor_config: ReactorConfig | None = None,
    *,
    check_atom_mapping: "AtomMappingCheck" = "reject_unmapped",
    decollapse_symmetric_matches: bool = True,
) -> tuple[CanonicalRetroReactor, ...]:
    """Loads the reaction rules from a TSV or pickle file and converts them into a
    tuple of Reactor objects.

    Supported formats

    - ``.tsv`` -- tab-separated text with ``rule_smarts``, ``popularity``,
      ``reaction_indices`` columns (preferred).
    - ``.pickle`` -- legacy pickle format (deprecated).

    The result is a tuple so it can be safely shared across parallel tree
    workers without risk of accidental mutation. ``functools.cache`` returns
    the same object on subsequent calls, so immutability also protects the
    cached value.

    :param file: The path to the file that stores the reaction rules.
    :param reactor_config: Optional ReactorConfig providing baseline Reactor
        settings. In particular, ``automorphism_filter=False`` disables match
        deduplication for every rule. If None, uses defaults.
    :param check_atom_mapping: atom-mapping inspection mode applied to each
        SMARTS row before constructing a reactor. ``"reject_unmapped"`` (the
        default) rejects fully unmapped rules and allows partials (legitimate
        leaving/incoming groups). Only honoured for the TSV path; pickled
        rules are pre-compiled Reactor objects that can't be string-checked.
    :param decollapse_symmetric_matches: Loader-level policy, separate from the
        baseline ``ReactorConfig.automorphism_filter`` setting. When True (the
        default), detect rules where a non-identity left-hand-side automorphism
        changes the right-hand-side product patch and disable Chython's filter
        only for those reactors. When False, use the configured baseline
        unchanged; with ``automorphism_filter=True``, this can omit chemically
        distinct precursor orientations. Only honoured for TSV rules; pickled
        reactors are returned unchanged.
    :return: A tuple of reaction rules as Reactor objects.
    """
    ext = Path(file).suffix.lower()

    reactor_kwargs = reactor_config.to_reactor_kwargs() if reactor_config else {}

    if ext == ".tsv":
        return _load_rules_tsv(
            file,
            reactor_kwargs,
            check_atom_mapping=check_atom_mapping,
            decollapse_symmetric_matches=decollapse_symmetric_matches,
        )

    # Legacy pickle path — cannot string-check pre-compiled Reactors.
    return _load_rules_pickle(file)


def rule_reactor(reaction, **kwargs):
    return CanonicalRetroReactor(
        patterns=tuple(reaction.reactants),
        products=tuple(reaction.products),
        **kwargs,
    )


def validate_rule_mapping(smarts, mode, file, row_num):
    if mode == "off":
        return
    status = reaction_string_mapping_status(smarts)
    rejected = status == "unmapped" or (
        status == "partially_mapped" and mode == "reject_partial"
    )
    if rejected:
        raise ValueError(
            f"Rule at row {row_num} of {file!r} is {status}:\n"
            f"  SMARTS: {smarts}\n"
            "  set check_atom_mapping='off' to load it anyway."
        )


def _load_rules_tsv(
    file: str,
    reactor_kwargs: dict | None = None,
    *,
    check_atom_mapping: "AtomMappingCheck" = "reject_unmapped",
    decollapse_symmetric_matches: bool = True,
) -> tuple[CanonicalRetroReactor, ...]:
    """Load reaction rules from a TSV file."""
    if reactor_kwargs is None:
        reactor_kwargs = {}
    from synplan.chem.reaction.rules.vocabulary import RuleLibrary, manifest_digest

    vocabulary_digest = manifest_digest(file)
    reactor_kwargs.setdefault("delete_atoms", False)
    reactors: list[CanonicalRetroReactor] = []
    with open(file, encoding="utf-8") as f:
        f.readline()  # skip header
        for row_num, line in enumerate(f, start=2):
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            smarts_str = parts[0]
            validate_rule_mapping(smarts_str, check_atom_mapping, file, row_num)
            try:
                reaction_rule = _parse_reaction_rule(smarts_str)
                rule_kwargs = dict(reactor_kwargs)
                if decollapse_symmetric_matches and needs_decollapsed_matches(
                    reaction_rule
                ):
                    # Chython collapses equivalent target-atom matches. Disable
                    # it when LHS symmetry changes the RHS rule patch.
                    rule_kwargs["automorphism_filter"] = False
                reactors.append(rule_reactor(reaction_rule, **rule_kwargs))
            except Exception as err:
                raise ValueError(
                    f"Failed to load reaction rule at row {row_num} of "
                    f"{file!r}:\n  SMARTS: {smarts_str}\n"
                    f"  error: {type(err).__name__}: {err}"
                ) from err
    return RuleLibrary(reactors, vocabulary_digest)


def priority_rule_reactor(smarts):
    if not smarts:
        raise ValueError("Missing rule_smarts")
    if reaction_string_mapping_status(smarts) == "unmapped":
        raise ValueError("Rule is unmapped")
    return rule_reactor(
        _parse_reaction_rule(smarts),
        delete_atoms=True,
        automorphism_filter=False,
    )


def iter_priority_rules(rows, path):
    """Read the selected column, retaining source row context on errors."""
    header = next(rows, [])
    if "rule_smarts" not in header:
        raise ValueError(f"Missing rule_smarts column in {path}")
    column = header.index("rule_smarts")
    for number, row in enumerate(rows, 2):
        if not row or row == [""]:
            continue
        smarts = row[column].strip() if column < len(row) else ""
        try:
            yield priority_rule_reactor(smarts)
        except Exception as err:
            raise ValueError(f"{path}, row {number}, {smarts!r}: {err}") from err


def load_priority_rules(file: str | Path) -> dict[str, list[CanonicalRetroReactor]]:
    """Load an ordered CSV or TSV priority set from its rule_smarts column."""
    path = Path(file)
    suffix = path.suffix.lower()
    if suffix not in {".csv", ".tsv"}:
        raise ValueError("Priority rules must be supplied as a .csv or .tsv file")
    rules = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        # Published TSVs can have reaction_indices larger than CSV's field limit.
        rows = (
            csv.reader(stream, strict=True)
            if suffix == ".csv"
            else (line.rstrip("\r\n").split("\t") for line in stream)
        )
        try:
            rules.extend(iter_priority_rules(rows, path))
        except csv.Error as err:
            raise ValueError(f"Invalid CSV in {path}: {err}") from err
    if not rules:
        raise ValueError(f"Priority rules file {path} is empty")
    return {"priority": rules}


def split_rule_components(smarts_str):
    """Validate the reaction arrow and separate component-local SMARTS."""
    sides = smarts_str.split(">")
    if len(sides) != 3:
        raise ValueError("reaction SMARTS must contain exactly one reaction arrow")
    reactants_str, reagents_str, products_str = sides
    if reagents_str.strip():
        raise ValueError("reaction SMARTS with reagents are not supported")
    if not reactants_str.strip() or not products_str.strip():
        raise ValueError("empty patterns or products")

    return rule_components(reactants_str), rule_components(products_str)


def rule_components(side):
    """Split a side of the rule, retaining component-local CXSMARTS."""
    return tuple(filter(None, map(str.strip, side.split("."))))


def parse_global_rule(smarts_str, component_error):
    """Fallback to side-global CXSMARTS when component parsing fails."""
    reaction_rule = smarts_parser(smarts_str)
    if not isinstance(reaction_rule, ReactionContainer):
        raise ValueError(
            "SMARTS did not parse as ReactionContainer"
        ) from component_error
    if reaction_rule.reagents:
        raise ValueError(
            "reaction SMARTS with reagents are not supported"
        ) from component_error
    return reaction_rule


def _parse_reaction_rule(smarts_str: str) -> ReactionContainer:
    """Parse a reaction SMARTS while preserving component-local CXSMARTS.

    Chython serializes reactor components independently, so CXSMARTS atom
    indices in rule files are normally local to the component carrying the
    extension. Prefer that interpretation. If it is invalid, fall back to
    whole-reaction parsing to retain compatibility with side-global CXSMARTS.
    """
    reactant_components, product_components = split_rule_components(smarts_str)

    try:
        reactants = tuple(map(smarts_parser, reactant_components))
        products = tuple(map(smarts_parser, product_components))
    except Exception as component_error:
        if "|" not in smarts_str:
            raise
        reaction_rule = parse_global_rule(smarts_str, component_error)
    else:
        if not reactants or not products:
            raise ValueError("empty patterns or products")
        reaction_rule = ReactionContainer(reactants, products)
    _assign_unique_unmapped_atom_numbers(
        reaction_rule, reactant_components, product_components
    )
    return reaction_rule


def _assign_unique_unmapped_atom_numbers(
    reaction_rule: ReactionContainer,
    reactant_components: tuple[str, ...],
    product_components: tuple[str, ...],
) -> None:
    """Give originally unmapped atoms unique reaction-wide numbers."""
    queries = (*reaction_rule.reactants, *reaction_rule.products)
    component_texts = (*reactant_components, *product_components)
    component_maps = tuple(_component_atom_maps(text) for text in component_texts)
    explicit = filter(None, chain.from_iterable(component_maps))
    fresh = count(max(explicit, default=0) + 1)
    for query, atom_maps in zip(queries, component_maps, strict=True):
        remapping = {
            n: next(fresh)
            for n, explicit_number in zip(query.atoms_numbers, atom_maps, strict=True)
            if not explicit_number
        }
        if not remapping:
            continue
        if max(remapping.values()) > _MAX_REGULAR_ATOM_NUMBER:
            raise ValueError("no regular atom numbers remain for unmapped atoms")
        query.remap(remapping)


def _component_atom_maps(component: str) -> tuple[int | None, ...]:
    """Return explicit map numbers in component atom order."""
    component_smarts = component.split(maxsplit=1)[0]
    return tuple(
        payload.get("parsed_mapping")
        for token_type, payload in smarts_tokenize(component_smarts)
        if token_type in (0, 8) and isinstance(payload, dict)
    )


def _load_rules_pickle(file: str) -> tuple[CanonicalRetroReactor, ...]:
    """Load reaction rules from a legacy pickle file."""
    with open(file, "rb") as f:
        reaction_rules = pickle.load(f)

    # Already a list of chython Reactors (converted pickle)
    if isinstance(reaction_rules[0], Reactor):
        return tuple(reaction_rules)

    # Legacy format: list of (rule, priority) tuples; unpack to bare Reactors.
    if isinstance(reaction_rules[0][0], Reactor):
        reaction_rules = [rule for rule, _ in reaction_rules]

    return tuple(reaction_rules)


def load_value_net(
    model_class: "type[ValueNetwork]", value_network_path: str | Path
) -> "ValueNetwork":
    """Loads the value network.

    :param value_network_path: The path to the file storing value network weights.
    :param model_class: The model class to be loaded.
    :return: The loaded value network.
    """
    from synplan.ml.networks.checkpoint import load_network_from_checkpoint

    return load_network_from_checkpoint(
        model_class, value_network_path, map_location="cpu"
    )


def load_policy_checkpoint(weights_path):
    """Keep PyTorch optional for installations that only load ONNX weights."""
    try:
        from synplan.ml.networks.checkpoint import load_policy_network_from_checkpoint
    except ModuleNotFoundError as error:
        if error.name in {"torch", "torch_geometric"}:
            raise ImportError(
                "Checkpoint inference requires SynPlanner[cpu] (or a CUDA extra); use .onnx weights for the base install"
            ) from error
        raise

    return load_policy_network_from_checkpoint(weights_path, batch_size=1, dropout=0)


def build_policy_from_config(
    policy_config: "PolicyNetworkConfig",
) -> "TemplateBasedPolicy":
    """Build a template policy from a Torch checkpoint or ONNX policy export."""
    knobs = dict(
        top_rules=policy_config.top_rules,
        rule_prob_threshold=policy_config.rule_prob_threshold,
        priority_rules_fraction=policy_config.priority_rules_fraction,
    )
    if Path(policy_config.weights_path).suffix == ".onnx":
        from synplan.mcts.policy.onnx import OnnxPolicy

        policy = OnnxPolicy(policy_config.weights_path, **knobs)
        if policy.policy_net.policy_type != policy_config.policy_type:
            raise ValueError(
                "ONNX policy type does not match the configured policy_type"
            )
        return policy

    from synplan.mcts.policy import LinearPolicy, MHNReactPolicy

    policy_net = load_policy_checkpoint(policy_config.weights_path)
    if getattr(policy_net, "architecture", "linear") == "mhn_ranking":
        return MHNReactPolicy(policy_net, **knobs)
    return LinearPolicy(policy_net, **knobs)


def load_policy_function(
    policy_config: Union["PolicyNetworkConfig", dict, None] = None,
    weights_path: str | None = None,
    **config_kwargs,
) -> "TemplateBasedPolicy":
    """Build a template-based :class:`Policy` from flexible configuration.

    Priority order: policy_config > weights_path + kwargs > defaults

    :param policy_config: PolicyNetworkConfig object or dict with config parameters
    :param weights_path: Direct path to weights file (shortcut for simple cases)
    :param config_kwargs: Additional config parameters to override defaults
    :return: A :class:`TemplateBasedPolicy` ready for use in tree search

    Examples:
        >>> # Using config object
        >>> config = PolicyNetworkConfig(weights_path="path.ckpt", top_rules=50)
        >>> policy = load_policy_function(policy_config=config)
        >>>
        >>> # Using direct path (simplest)
        >>> policy = load_policy_function(weights_path="path.ckpt")
        >>>
        >>> # Using path with overrides
        >>> policy = load_policy_function(weights_path="path.ckpt", top_rules=100)
    """
    from synplan.ml.config import PolicyNetworkConfig

    if policy_config is not None:
        if isinstance(policy_config, dict):
            policy_config = PolicyNetworkConfig.from_dict(policy_config)
        return build_policy_from_config(policy_config)

    if weights_path is not None:
        policy_config = PolicyNetworkConfig(weights_path=weights_path, **config_kwargs)
        return build_policy_from_config(policy_config)

    raise ValueError("Must provide either policy_config or weights_path")


def resolve_policy_head(config, weights_path, policy_type):
    """Build one configured head of a combined policy."""
    from synplan.ml.config import PolicyNetworkConfig

    if isinstance(config, str):
        weights_path = config
    elif isinstance(config, dict):
        config.setdefault("policy_type", policy_type)
        return PolicyNetworkConfig.from_dict(config)
    elif config is not None:
        return config
    if weights_path is None:
        raise ValueError(
            f"Must provide either {policy_type}_config or {policy_type}_weights_path"
        )
    return PolicyNetworkConfig(weights_path=weights_path, policy_type=policy_type)


def build_policy_pair(filtering_config, ranking_config):
    """Validate both head types before loading either network, then check rule counts."""
    for config, policy_type in (
        (filtering_config, "filtering"),
        (ranking_config, "ranking"),
    ):
        if config.policy_type != policy_type:
            raise ValueError(
                f"{policy_type}_config must have policy_type='{policy_type}', got "
                f"'{config.policy_type}'"
            )

    filtering_policy = build_policy_from_config(filtering_config)
    ranking_policy = build_policy_from_config(ranking_config)
    if filtering_policy.n_rules != ranking_policy.n_rules:
        # the two heads' logits are added, so a shape mismatch would otherwise
        # surface as a bare tensor-size error in the middle of a search
        raise ValueError(
            f"the filtering head knows {filtering_policy.n_rules} rules and the "
            f"ranking head {ranking_policy.n_rules}; their logits are added, so "
            "both must be trained on the same rule set. Use a preset that ships "
            "a matched pair, such as synplanner-article."
        )

    return filtering_policy, ranking_policy


def load_combined_policy_function(
    combined_config: Union["CombinedPolicyConfig", dict] = None,
    filtering_config: Union["PolicyNetworkConfig", dict, str] = None,
    ranking_config: Union["PolicyNetworkConfig", dict, str] = None,
    filtering_weights_path: str | None = None,
    ranking_weights_path: str | None = None,
    top_rules: int = 50,
    rule_prob_threshold: float = 0.0,
    ranking_weight: float = 1.0,
    temperature: float = 1.0,
) -> "CompositePolicy":
    """Build a :class:`CompositePolicy` merging filtering and ranking policies.

    The filtering head scores applicability and the ranking head scores
    feasibility. Their logits are combined as described by :class:`CompositePolicy`.
    A combined configuration takes precedence over individual head settings.

    :param combined_config: CombinedPolicyConfig or dict with all parameters.
    :param filtering_config: PolicyNetworkConfig or dict for filtering policy.
    :param ranking_config: PolicyNetworkConfig or dict for ranking policy.
    :param filtering_weights_path: Direct path to filtering weights (shortcut).
    :param ranking_weights_path: Direct path to ranking weights (shortcut).
    :param top_rules: Number of top rules to return.
    :param rule_prob_threshold: Minimum probability threshold for returning a rule.
    :param ranking_weight: Weight for ranking logits (default 1.0).
        Values > 1.0 give more weight to ranking (feasibility).
    :param temperature: Temperature for softmax (default 1.0).
        Values > 1.0 produce softer distributions (more exploration).
    :return: A :class:`CompositePolicy` ready for use in tree search.

    Examples:
        >>> combined = load_combined_policy_function(combined_config=config)
        >>> combined = load_combined_policy_function(
        ...     filtering_config={"weights_path": "filtering.ckpt"},
        ...     ranking_weights_path="ranking.ckpt",
        ... )
    """
    from synplan.mcts.config import CombinedPolicyConfig
    from synplan.mcts.policy import CompositePolicy

    if combined_config is not None:
        if isinstance(combined_config, dict):
            combined_config = CombinedPolicyConfig.from_dict(combined_config)
        filtering_weights_path = combined_config.filtering_weights_path
        ranking_weights_path = combined_config.ranking_weights_path
        top_rules = combined_config.top_rules
        rule_prob_threshold = combined_config.rule_prob_threshold
        ranking_weight = combined_config.ranking_weight
        temperature = combined_config.temperature
        filtering_config = ranking_config = None

    filtering_config = resolve_policy_head(
        filtering_config, filtering_weights_path, "filtering"
    )
    ranking_config = resolve_policy_head(
        ranking_config, ranking_weights_path, "ranking"
    )

    filtering_policy, ranking_policy = build_policy_pair(
        filtering_config, ranking_config
    )
    return CompositePolicy(
        filtering_policy,
        ranking_policy,
        top_rules=top_rules,
        rule_prob_threshold=rule_prob_threshold,
        ranking_weight=ranking_weight,
        temperature=temperature,
    )


def load_value_network(
    value_config: Union["ValueNetworkConfig", dict, None] = None,
    weights_path: str | None = None,
    normalize: bool = False,
    **config_kwargs,
) -> "ValueNetworkEvaluationStrategy":
    """Factory function to create a value evaluation strategy.

    Priority order: value_config > weights_path + kwargs > defaults

    :param value_config: ValueNetworkConfig object or dict with config parameters
    :param weights_path: Direct path to weights file (shortcut for simple cases)
    :param normalize: Whether to normalize scores to [0, 1].
    :param config_kwargs: Additional config parameters to override defaults
    :return: ValueNetworkEvaluationStrategy ready for use in tree search

    Examples:
        >>> # Using config object
        >>> config = ValueNetworkConfig(weights_path="path.ckpt")
        >>> value_fn = load_value_network(value_config=config)
        >>>
        >>> # Using direct path (simplest)
        >>> value_fn = load_value_network(weights_path="path.ckpt")
    """
    from synplan.mcts.evaluation import ValueNetworkEvaluationStrategy
    from synplan.ml.config import ValueNetworkConfig

    if value_config is not None:
        if isinstance(value_config, dict):
            value_config = ValueNetworkConfig.from_dict(value_config)
        weights_path = value_config.weights_path
    if weights_path is None:
        raise ValueError("Must provide either value_config or weights_path")

    return ValueNetworkEvaluationStrategy(
        weights_path=weights_path, normalize=normalize
    )


def load_evaluation_function(eval_config) -> "EvaluationStrategy":
    """Create evaluation strategy from configuration.

    This is the central factory function that creates the appropriate evaluation
    strategy based on the config type. The config contains all necessary dependencies.

    :param eval_config: Evaluation configuration object (self-contained).
        Can be one of:
        - RolloutEvaluationConfig
        - ValueNetworkEvaluationConfig
        - RDKitEvaluationConfig
        - PolicyEvaluationConfig
        - RandomEvaluationConfig
    :return: Evaluation strategy ready to use in tree search.

    Examples:
        >>> # Rollout evaluation
        >>> config = RolloutEvaluationConfig(
        ...     policy_network=policy,
        ...     reaction_rules=rules,
        ...     building_blocks=bbs,
        ...     max_depth=9
        ... )
        >>> evaluator = load_evaluation_function(config)
        >>>
        >>> # Value network evaluation
        >>> config = ValueNetworkEvaluationConfig(weights_path="path.ckpt")
        >>> evaluator = load_evaluation_function(config)
    """
    from synplan.mcts import config, evaluation

    logger.debug(f"create_evaluator config_type={type(eval_config).__name__}")
    if isinstance(eval_config, config.RolloutEvaluationConfig):
        return evaluation.RolloutEvaluationStrategy(
            policy_network=eval_config.policy_network,
            reaction_rules=eval_config.reaction_rules,
            building_blocks=eval_config.building_blocks,
            min_mol_size=eval_config.min_mol_size,
            max_depth=eval_config.max_depth,
            normalize=eval_config.normalize,
            stochastic=eval_config.stochastic,
            max_reaction_outcomes=eval_config.max_reaction_outcomes,
        )

    elif isinstance(eval_config, config.ValueNetworkEvaluationConfig):
        return evaluation.ValueNetworkEvaluationStrategy(
            weights_path=eval_config.weights_path,
            normalize=eval_config.normalize,
        )

    elif isinstance(eval_config, config.RDKitEvaluationConfig):
        return evaluation.RDKitEvaluationStrategy(
            score_function=eval_config.score_function,
            normalize=eval_config.normalize,
        )

    elif isinstance(eval_config, config.PolicyEvaluationConfig):
        return evaluation.PolicyEvaluationStrategy(normalize=eval_config.normalize)

    elif isinstance(eval_config, config.RandomEvaluationConfig):
        return evaluation.RandomEvaluationStrategy(normalize=eval_config.normalize)

    else:
        raise ValueError(
            f"Unknown evaluation config type: {type(eval_config)}. "
            f"Expected one of: RolloutEvaluationConfig, ValueNetworkEvaluationConfig, "
            f"RDKitEvaluationConfig, PolicyEvaluationConfig, RandomEvaluationConfig."
        )
