"""Shared chemistry identity, deterministic augmentation and rank aggregation."""

from types import SimpleNamespace

import pytest
from chython import inchi_key, smiles
from rdkit import Chem

from synplan.ml.inference import ForwardPredictor
from synplan.ml.inference.forward import (
    aggregate,
    augment,
    candidate,
    canonical_reactants,
)


def row(*predictions):
    return {
        "predictions": list(predictions),
        "log_likelihoods": [-float(i) for i in range(len(predictions))],
    }


def test_stereo_dedup_invalid_filter_isotopes_and_fragments():
    result = aggregate(
        "C",
        [
            row(
                "bad",
                "C[C@H](O)F",
                "C[C@@H](O)F",
                "CC(O)F",
                "[13CH3]C(O)F",
                "CC(O)F.Cl",
            )
        ],
    )
    assert len(result["predictions"]) == 3
    assert len(set(result["product_inchikeys"])) == 3
    assert "@" in result["predictions"][0]
    assert result["log_likelihoods"] == [-1.0, -4.0, -5.0]
    assert result["ranking_scores"] == [1.0, 0.5 - 1e8, 1 / 3 - 2e8]


def test_best_cleaned_rank_support_and_representative():
    result = aggregate(
        "C", [row("N", "C[C@H](O)F", "O"), row("invalid", "C[C@@H](O)F", "N", "O")]
    )
    # Both best-rank one and support 1.5; N appeared first.
    assert result["product_inchikeys"][0] == inchi_key(smiles("N"), ignore_stereo=True)
    assert result["ranking_scores"][:2] == [1.5, 1.5]
    assert (
        result["predictions"][1]
        == aggregate("C", [row("C[C@@H](O)F")])["predictions"][0]
    )
    assert result["log_likelihoods"][1] == -1.0
    assert result["ranking_scores"][2] == 2 / 3 - 2e8


def test_best_rank_dominates_support_no_padding():
    result = aggregate("Cl", [row("C", "N"), row("O", "N"), row("F", "N")])
    assert result["predictions"] == ["C", "O", "F", "N"]
    assert aggregate("C", [row("", "invalid")])["predictions"] == []
    assert len(aggregate("C", [row("C", "N", "O")], num_results=2)["predictions"]) == 2


@pytest.mark.parametrize("reactants", ["CCO.N", "N.OCC"])
def test_unchanged_components_and_mixture_removed_but_new_mixture_retained(reactants):
    result = aggregate(
        reactants, [row("OCC", "N", "N.OCC", "CCO.N", "CC=O", "CC=O.OCC")]
    )
    assert result["product_inchikeys"] == [
        candidate(value)[1] for value in ("CC=O", "CC=O.CCO")
    ]
    assert result["log_likelihoods"] == [-4.0, -5.0]
    assert result["ranking_scores"] == [1.0, 0.5 - 1e8]
    # A subset of a larger mixture is neither one reactant nor the full input.
    subset = aggregate("CCO.N.O", [row("N.O", "O.N.OCC")])
    assert subset["product_inchikeys"] == [candidate("N.O")[1]]


def test_unchanged_stereo_variants_removed_but_isotopes_and_new_stereo_retained():
    retained = [
        "[13CH3]C(O)F",
        "N.[13CH3]C(O)F",
        "C[C@H](O)Cl",
        "C[C@H](O)Cl.C[C@@H](O)F",
    ]
    result = aggregate(
        "C[C@H](O)F.N",
        [row("C[C@@H](O)F", "CC(O)F", "N", "N.C[C@@H](O)F", *retained)],
    )
    assert result["product_inchikeys"] == [candidate(value)[1] for value in retained]
    assert result["log_likelihoods"] == [-4.0, -5.0, -6.0, -7.0]
    assert "@" in result["predictions"][2]


def test_exclusion_compresses_ranks_and_reranks_representatives_across_augmentations():
    result = aggregate(
        "N.O",
        [
            row("N", "O.N", "invalid", "CC", "C[C@H](F)Cl", "CCC"),
            row("O", "N", "C[C@@H](F)Cl", "CC", "CCC"),
        ],
    )
    # CC and the chiral product tie at best rank 1 and support 1.5; CC came first.
    assert result["predictions"] == [
        candidate(value)[0] for value in ("CC", "C[C@@H](F)Cl", "CCC")
    ]
    assert result["log_likelihoods"] == [-3.0, -2.0, -5.0]
    assert result["ranking_scores"] == [1.5, 1.5, 2 / 3 - 2e8]


def test_exclusion_fills_top_ten_from_lower_decoded_beams():
    products = ["C" * size for size in range(1, 13)]
    result = aggregate("N.O", [row("N", "O", "O.N", *products)])
    assert result["product_inchikeys"] == [
        candidate(value)[1] for value in products[:10]
    ]
    assert result["log_likelihoods"] == [-float(i) for i in range(3, 13)]


@pytest.mark.parametrize(
    ("reactants", "predictions"),
    [("CCO", ["OCC", "CCO"]), ("CCO.N", ["OCC", "N", "N.OCC", "invalid"])],
)
def test_all_excluded_candidates_produce_empty_results(reactants, predictions):
    result = aggregate(reactants, [row(*predictions)])
    for field in (
        "predictions",
        "canonical_products",
        "product_inchikeys",
        "log_likelihoods",
        "ranking_scores",
    ):
        assert result[field] == []
    assert result["augmentation_count"] == 1


def test_augmentation_determinism_preserves_chemistry_and_stereo():
    value = canonical_reactants("O.[13CH3:8][C@@H:9](F)C(=O)N")
    actual = augment(value)
    assert actual == augment(value) and 1 < len(actual) <= 10
    assert len(actual) == len(set(actual))
    assert actual[0] == ".".join(sorted(value.split(".")))
    assert all(
        Chem.MolToSmiles(Chem.MolFromSmiles(candidate)) == value for candidate in actual
    )
    assert all(canonical_reactants(candidate) == value for candidate in actual)
    assert all("@" in candidate and "13C" in candidate for candidate in actual)
    assert augment("C.C") == ["C.C"]


@pytest.mark.parametrize("model_type", ["chemformer", "chimera", "reactiont5"])
def test_augmentation_passes_directly_to_tokenizer_and_is_batch_independent(model_type):
    received = []

    def raw(values, width):
        assert width == 20
        received.extend(values)
        return [row("C", "N") for _ in values]

    model = ForwardPredictor.__new__(ForwardPredictor)
    model.model_type = model_type
    model.augmentation_size, model.seed = 10, 0
    model.tokenizer = SimpleNamespace(tokens=list(range(30)))
    model.metadata = {"architecture": {"vocab_size": 30}}
    model._predict_batch = raw
    inputs = ["CCO.N", "CC(=O)O", "C"]
    expected = model.predict(inputs, batch_size=1)
    assert [result["predictions"] for result in expected] == [["C"], ["C", "N"], ["N"]]
    assert len(received) == sum(
        len(augment(canonical_reactants(value))) for value in inputs
    )
    assert model.predict(inputs, batch_size=2) == expected
    assert model.predict(list(reversed(inputs)), batch_size=3) == list(
        reversed(expected)
    )
    assert any(value != canonical_reactants(value) for value in received)


def test_chiral_root_in_later_component_keeps_stereo_and_isotope():
    for value in ("O.[C@H](C)(F)C(N)=O", "O.[C@H]([13CH3])(F)C(N)=O"):
        expected = Chem.MolToInchiKey(Chem.MolFromSmiles(value))
        normalized = canonical_reactants(value)
        product, key = candidate(value)
        assert Chem.MolToInchiKey(Chem.MolFromSmiles(normalized)) == expected
        assert Chem.MolToInchiKey(Chem.MolFromSmiles(product)) == expected
        assert key == candidate(normalized)[1]


def test_invalid_valence_candidate_is_discarded():
    from synplan.chem.utils import forward_candidate

    # A real ReactionT5 beam triggers TypeError in chython 1.108's normalizer.
    assert forward_candidate("N#CC1(c2ccc(NC(=O)c3cccn=C3NCc3ccncc3)cc2)CCCC1") == (
        None,
        None,
    )


def test_unexpected_canonicalization_error_propagates(monkeypatch):
    from chython.containers import MoleculeContainer

    from synplan.chem.utils import forward_candidate

    def fail(*args, **kwargs):
        raise TypeError("unexpected failure")

    monkeypatch.setattr(MoleculeContainer, "canonicalize", fail)
    with pytest.raises(TypeError, match="unexpected failure"):
        forward_candidate("CCO")
