"""Evaluation strategies for scoring nodes in tree search."""

import random
from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path
from random import uniform
from typing import TYPE_CHECKING

from synplan.chem import building_blocks as building_block_types
from synplan.chem.precursor import Precursor, compose_precursors
from synplan.chem.rdkit_utils import RDKitScore
from synplan.chem.reaction.rules import POLICY_SOURCE_NAME
from synplan.chem.stereo import has_stereo, has_stereo_groups

if TYPE_CHECKING:
    from synplan.mcts.node import Node
    from synplan.mcts.policy import Policy


class RolloutSimulator:
    """Unified rollout simulator used for node evaluation and NMCS helpers.

    Returns rollout rewards in [-1, 1] following the existing semantics in Tree._rollout_node.
    Normalization to [0, 1] is done by EvaluationService if requested.

    Supports two modes:
    - Greedy (default): Takes the first successful reaction rule
    - Stochastic: Samples from valid rules proportionally to policy probabilities
    """

    def __init__(
        self,
        policy_network: "Policy",
        reaction_rules,
        building_blocks: set[str]
        | frozenset[str]
        | building_block_types.BuildingBlockCatalogue,
        min_mol_size: int,
        max_depth: int,
        stochastic: bool = False,
        max_reaction_outcomes: int = 5,
    ) -> None:
        """Initialize the rollout simulator.

        :param policy_network: Policy network for selecting reactions.
        :param reaction_rules: Available reaction rules.
        :param building_blocks: Set of building block molecules.
        :param min_mol_size: Minimum molecule size.
        :param max_depth: Maximum rollout depth.
        :param stochastic: If True, sample from valid rules using policy probabilities.
            If False (default), use greedy selection (first successful rule).
        """
        self.policy_network = policy_network
        self.reaction_rules = reaction_rules
        self.building_blocks = building_blocks
        self.min_mol_size = min_mol_size
        self.max_depth = max_depth
        self.stochastic = stochastic
        self.max_reaction_outcomes = max_reaction_outcomes
        self.rule_applications = 0
        self.match_stereo = True  # Set by the owning Tree, never a separate config.

    def _select_reaction(self, current_precursor: Precursor) -> tuple[bool, any, int]:
        """Select a reaction rule to apply.

        :param current_precursor: The precursor to expand.
        :return: Tuple of (success, products, rule_id).
        """
        if self.stochastic:
            return self._select_reaction_stochastic(current_precursor)
        else:
            return self._select_reaction_greedy(current_precursor)

    def _select_reaction_greedy(
        self, current_precursor: Precursor
    ) -> tuple[bool, any, int]:
        """Greedy selection: take first successful rule.

        :param current_precursor: The precursor to expand.
        :return: Tuple of (success, products, rule_id).
        """
        for _, rule, rule_id in self.policy_network.predict_reaction_rules(
            current_precursor, self.reaction_rules
        ):
            for prods in self._apply_rule(current_precursor, rule):
                if prods:
                    return True, prods, rule_id
        return False, None, -1

    def _select_reaction_stochastic(
        self, current_precursor: Precursor
    ) -> tuple[bool, any, int]:
        """Stochastic selection: sample from rules until a valid one is found.

        Instead of applying all rules upfront, samples from the policy
        distribution and tries to apply. If the sampled rule fails,
        it's removed from candidates and we sample again.

        :param current_precursor: The precursor to expand.
        :return: Tuple of (success, products, rule_id).
        """
        # Collect all candidate rules with their probabilities
        candidates = list(
            self.policy_network.predict_reaction_rules(
                current_precursor, self.reaction_rules
            )
        )

        if not candidates:
            return False, None, -1

        # Sample until we find a valid rule or exhaust all candidates
        while candidates:
            # Sample one rule proportionally to probabilities
            probs = [c[0] for c in candidates]
            idx = random.choices(range(len(candidates)), weights=probs, k=1)[0]
            _prob, rule, rule_id = candidates[idx]

            # Try to apply the sampled rule
            for prods in self._apply_rule(current_precursor, rule):
                if prods:
                    return True, prods, rule_id

            # Rule failed, remove from candidates and try again
            candidates.pop(idx)

        return False, None, -1

    def simulate_precursor(self, precursor: Precursor, current_depth: int = 0) -> float:
        """Performs a rollout simulation from a given node in the tree.

        If stochastic mode is enabled, samples from valid rules using policy
        probabilities instead of always taking the first successful rule.

        Rewards:
        - 1.0: All precursors are building blocks (success)
        - -0.5: Max depth exceeded
        - -1.0: No valid reaction found or cycle detected

        :param precursor: The precursor to be evaluated.
        :param current_depth: The current depth of the tree.
        :return: The reward (value) assigned to the precursor.
        """
        max_depth = self.max_depth - current_depth
        if not self.match_stereo:
            precursor = Precursor(precursor.policy_molecule)

        if precursor.is_building_block(
            self.building_blocks,
            self.min_mol_size,
            match_stereo=self.match_stereo,
        ):
            if precursor.molecule.meta.get("assumed_trivial") and (
                has_stereo(precursor.molecule) or has_stereo_groups(precursor.molecule)
            ):
                return 0.0
            return 1.0

        occurred_precursor = set()
        precursor_to_expand = deque([precursor])
        rollout_depth = 0

        while precursor_to_expand:
            if rollout_depth >= max_depth:
                return -0.5

            current_precursor = precursor_to_expand.popleft()
            occurred_precursor.add(current_precursor)

            # Select reaction (greedy or stochastic based on self.stochastic)
            reaction_applied, products, _ = self._select_reaction(current_precursor)

            if not reaction_applied:
                return -1.0

            from synplan.chem.stereo import assess_inheritance

            assessment = assess_inheritance(current_precursor.molecule, products)
            if assessment["obligations"]:
                return 0.0

            # ``apply_reaction_rule`` already validated + canonicalized each
            # product in a single kekule pass.
            products = tuple(
                Precursor(product, canonicalize=False) for product in products
            )

            if any(x in occurred_precursor for x in products) and products:
                return -1.0

            precursor_to_expand.extend(
                [
                    x
                    for x in products
                    if not x.is_building_block(
                        self.building_blocks,
                        self.min_mol_size,
                        match_stereo=self.match_stereo,
                    )
                ]
            )
            if any(
                x.molecule.meta.get("assumed_trivial")
                and (has_stereo(x.molecule) or has_stereo_groups(x.molecule))
                for x in products
            ):
                return 0.0
            rollout_depth += 1

        return 1.0

    def _apply_rule(self, precursor_mol, rule):
        # Local import to avoid circular dependency
        from synplan.chem.reaction import apply_reaction_rule

        self.rule_applications += 1
        return apply_reaction_rule(
            precursor_mol.molecule,
            rule,
            top_reactions_num=self.max_reaction_outcomes,
        )


class EvaluationStrategy(ABC):
    """Abstract base class for all evaluation strategies.

    Implements the Strategy pattern for node evaluation in tree search.
    Each concrete strategy implements a different evaluation method.
    """

    def evaluate_node(
        self,
        node,
        node_id: int,
        nodes: "dict[int, Node]",
    ) -> float:
        """Evaluate a node and return its score.

        Priority-rule-derived nodes receive the highest score before the
        configured evaluation method is applied.

        :param node: The node to evaluate.
        :param node_id: ID of the node.
        :param nodes: The tree's ``Node``-by-id mapping. Implementations read
            per-node search state via ``nodes[some_id].depth`` /
            ``nodes[some_id].prob`` etc.
        :return: Evaluation score for the node.
        """
        if node.rule_source is not None and node.rule_source != POLICY_SOURCE_NAME:
            return 1.0
        return self._evaluate_node(node=node, node_id=node_id, nodes=nodes)

    @abstractmethod
    def _evaluate_node(
        self,
        node,
        node_id: int,
        nodes: "dict[int, Node]",
    ) -> float:
        """Evaluate a policy-derived node or the root node."""
        pass

    @staticmethod
    def _to_01(value: float, *, src_range: tuple[float, float] = (0.0, 1.0)) -> float:
        """Normalize value to [0, 1] range.

        :param value: Value to normalize.
        :param src_range: Source range (min, max).
        :return: Normalized value in [0, 1].
        """
        a, b = src_range
        if b == a:
            return 0.0
        x = (value - a) / (b - a)
        if x < 0.0:
            x = 0.0
        if x > 1.0:
            x = 1.0
        return float(x)


class RolloutEvaluationStrategy(EvaluationStrategy):
    """Evaluation strategy using rollout simulation.

    Performs Monte Carlo rollout from the node to estimate synthesizability.
    Supports both greedy and stochastic (probability-weighted sampling) modes.
    """

    def __init__(
        self,
        policy_network: "Policy",
        reaction_rules,
        building_blocks: set[str]
        | frozenset[str]
        | building_block_types.BuildingBlockCatalogue,
        min_mol_size: int,
        max_depth: int,
        normalize: bool = False,
        stochastic: bool = False,
        max_reaction_outcomes: int = 5,
    ) -> None:
        """Initialize rollout evaluation strategy.

        :param policy_network: Policy network for selecting reactions during rollout.
        :param reaction_rules: Available reaction rules.
        :param building_blocks: Set of building block molecules.
        :param min_mol_size: Minimum molecule size.
        :param max_depth: Maximum rollout depth.
        :param normalize: Whether to normalize scores to [0, 1].
        :param stochastic: If True, sample from valid rules using policy probabilities.
            If False (default), use greedy selection (first successful rule).
        """
        self.rollout = RolloutSimulator(
            policy_network=policy_network,
            reaction_rules=reaction_rules,
            building_blocks=building_blocks,
            min_mol_size=min_mol_size,
            max_depth=max_depth,
            stochastic=stochastic,
            max_reaction_outcomes=max_reaction_outcomes,
        )
        self.normalize = normalize

    def _evaluate_node(
        self,
        node,
        node_id: int,
        nodes: "dict[int, Node]",
    ) -> float:
        """Evaluate node using rollout simulation."""
        current_depth = nodes[node_id].depth
        if getattr(node, "stereo_obligations", ()):
            return 0.5 if self.normalize else 0.0
        raw = min(
            (
                self.rollout.simulate_precursor(precursor, current_depth=current_depth)
                for precursor in node.precursors_to_expand
            ),
            default=1.0,
        )
        if self.normalize:
            # Map [-1, 1] -> [0, 1]
            score = 0.5 * (raw + 1.0)
            return self._to_01(score)
        return raw


class ValueNetworkEvaluationStrategy(EvaluationStrategy):
    """Evaluation strategy using a trained value neural network (GCN).

    Loads and holds the value network, predicting synthesizability directly.
    """

    def __init__(
        self,
        weights_path: str,
        normalize: bool = False,
    ) -> None:
        """Initialize value network evaluation strategy.

        :param weights_path: The value network weights file path.
        :param normalize: Whether to normalize scores to [0, 1].
        """
        self.normalize = normalize
        self.onnx_session = None
        if Path(weights_path).suffix == ".onnx":
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            self.onnx_session = ort.InferenceSession(
                str(weights_path), options, providers=["CPUExecutionProvider"]
            )
            metadata = self.onnx_session.get_modelmeta().custom_metadata_map
            if metadata.get("synplan.value") != "value-v1":
                raise ValueError("Expected a SynPlanner ONNX value network export")
            return
        from synplan.ml.networks.checkpoint import load_network_from_checkpoint
        from synplan.ml.networks.value import ValueNetwork

        self.value_network = load_network_from_checkpoint(
            ValueNetwork, weights_path, map_location="cpu"
        )

    def predict_value(self, precursors: list[Precursor]) -> float:
        """Predicts synthesisability for the precursors composed into one molecule.

        :param precursors: The list of precursors.
        :return: The predicted float value ("synthesisability") of the node.
        """
        molecule = compose_precursors(precursors=precursors, exclude_small=True)
        if self.onnx_session is not None:
            from synplan.ml.featurization.molecules import mol_to_numpy

            arrays = mol_to_numpy(molecule)
            if arrays is None:
                return -1e6
            inputs = {
                item.name: arrays[item.name] for item in self.onnx_session.get_inputs()
            }
            return self.onnx_session.run(["value"], inputs)[0].item()

        import torch

        from synplan.ml.featurization.molecules import mol_to_pyg

        pyg_graph = mol_to_pyg(molecule)
        if pyg_graph:
            with torch.no_grad():
                return self.value_network.forward(pyg_graph)[0].item()
        return -1e6

    def _evaluate_node(
        self,
        node,
        node_id: int,
        nodes: "dict[int, Node]",
    ) -> float:
        """Evaluate node using value network."""
        score = float(self.predict_value(node.new_precursors))
        return self._to_01(score) if self.normalize else score


class RDKitEvaluationStrategy(EvaluationStrategy):
    """Evaluation strategy using RDKit molecular descriptors.

    Uses scores like SA score, molecular weight, etc.
    """

    def __init__(
        self,
        score_function: str,
        normalize: bool = False,
    ) -> None:
        """Initialize RDKit evaluation strategy.

        :param score_function: Name of the RDKit scoring function.
        :param normalize: Whether to normalize scores to [0, 1].
        """
        self.scorer = RDKitScore(score_function=score_function)
        self.normalize = normalize

    def _evaluate_node(
        self,
        node,
        node_id: int,
        nodes: "dict[int, Node]",
    ) -> float:
        """Evaluate node using RDKit scorer."""
        score = float(self.scorer(node))
        return self._to_01(score) if self.normalize else score


class PolicyEvaluationStrategy(EvaluationStrategy):
    """Evaluation strategy using policy network probabilities.

    Uses the policy probability of the node as its evaluation score.
    """

    def __init__(self, normalize: bool = False) -> None:
        """Initialize policy evaluation strategy.

        :param normalize: Whether to normalize scores to [0, 1].
        """
        self.normalize = normalize

    def _evaluate_node(
        self,
        node,
        node_id: int,
        nodes: "dict[int, Node]",
    ) -> float:
        """Evaluate node using policy probability."""
        target = nodes.get(node_id)
        score = target.prob if target is not None else 0.0
        return self._to_01(score) if self.normalize else score


class RandomEvaluationStrategy(EvaluationStrategy):
    """Evaluation strategy using random scores.

    Useful for testing and baseline comparisons.
    """

    def __init__(self, normalize: bool = False) -> None:
        """Initialize random evaluation strategy.

        :param normalize: Whether to normalize scores to [0, 1] (already in [0,1]).
        """
        self.normalize = normalize

    def _evaluate_node(
        self,
        node,
        node_id: int,
        nodes: "dict[int, Node]",
    ) -> float:
        """Evaluate node using random score."""
        score = uniform(0.0, 1.0)
        return self._to_01(score) if self.normalize else score
