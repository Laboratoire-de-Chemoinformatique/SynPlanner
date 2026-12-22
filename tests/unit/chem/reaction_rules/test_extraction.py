"""Tests for synplan.chem.reaction.rules.extraction utilities."""

from __future__ import annotations

import json
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable

import pytest
from chython import smarts as sq_chy
from chython import smiles
from chython.containers import (
    CGRContainer,
    MoleculeContainer,
    QueryContainer,
    ReactionContainer,
)

from synplan.chem.reaction.curation.reaction_result import (
    ExtractedRuleRecord,
    ExtractionBatchResult,
)
from synplan.chem.reaction.rules.config import RuleExtractionConfig
from synplan.chem.reaction.rules.extraction import (
    add_environment_atoms,
    add_functional_groups,
    add_ring_structures,
    clean_molecules,
    extract_rules,
    extract_rules_from_reactions,
    molecule_substructure_as_query,
    print_extraction_summary,
    process_extraction_result,
)

# ---------------------------------------------------------------------------
# Fixtures & helpers
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def default_config() -> RuleExtractionConfig:
    """Return the default rule-extraction configuration."""
    return RuleExtractionConfig()


def _neighbours(mol: MoleculeContainer | CGRContainer, idx: int) -> set[int]:
    """Return immediate neighbour atom numbers for *idx*."""
    return set(mol.neighbor_numbers(idx))


# ---------------------------------------------------------------------------
# `add_*` utilities
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("depth", [0, 1])
def test_add_environment_atoms(simple_cgr: CGRContainer, depth: int) -> None:
    centre = set(simple_cgr.center_atoms)
    expanded = add_environment_atoms(simple_cgr, centre, depth)
    if depth == 0:
        assert expanded == centre, "Depth 0 must echo centre atoms only"
    else:
        assert centre.issubset(expanded), "Centre atoms must be kept"
        expected = centre | {n for idx in centre for n in _neighbours(simple_cgr, idx)}
        # Implementation may include extra context atoms; ensure at least the
        # strict first shell is present.
        assert expected.issubset(expanded)


def test_add_functional_groups(
    simple_esterification_reaction: ReactionContainer,
) -> None:
    centre = {3, 4, 5, 6}
    carbonyl = sq_chy("[C]=[O]")
    r0_ch = simple_esterification_reaction.reactants[0]

    expected = centre.copy()
    for mp in carbonyl.get_mapping(r0_ch):
        carbonyl.remap(mp)
        if set(carbonyl.atoms_numbers) & centre:
            expected.update(carbonyl.atoms_numbers)
        carbonyl.remap({v: k for k, v in mp.items()})

    result = add_functional_groups(simple_esterification_reaction, centre, [carbonyl])

    assert centre.issubset(result)
    assert expected.issubset(result)


def test_add_ring_structures_no_ring(simple_cgr: CGRContainer) -> None:
    centre = set(simple_cgr.center_atoms)
    assert not simple_cgr.sssr, "Fixture unexpectedly contains rings"
    assert add_ring_structures(simple_cgr, centre) == centre


def test_add_ring_structures_ring_formed(diels_alder_cgr: CGRContainer) -> None:
    centre = set(diels_alder_cgr.center_atoms)
    result = add_ring_structures(diels_alder_cgr, centre)
    ring_atoms = {
        a for ring in diels_alder_cgr.sssr if set(ring) & centre for a in ring
    }
    assert centre | ring_atoms == result


@pytest.fixture(scope="session")
def query_ethanol() -> QueryContainer:
    mol = smiles("CCO")
    return molecule_substructure_as_query(mol, mol.atoms_numbers)


def test_clean_molecules(simple_esterification_reaction: ReactionContainer) -> None:
    rxn = simple_esterification_reaction
    centre = {2, 4, 5, 6}
    rule_atoms = centre.copy()

    def _extract(mols):
        out: list[QueryContainer] = []
        for m in mols:
            sel = rule_atoms & set(m.atoms_numbers)
            if sel:
                out.append(molecule_substructure_as_query(m, sel))
        return out

    r_queries = _extract(rxn.reactants)
    p_queries = _extract(rxn.products)

    retention = {
        "reaction_center": {
            k: True for k in ("neighbors", "implicit_hydrogens", "ring_sizes")
        },
        "environment": {
            k: False for k in ("neighbors", "implicit_hydrogens", "ring_sizes")
        },
    }

    cleaned_r = clean_molecules(r_queries, rxn.reactants, centre, retention)
    cleaned_p = clean_molecules(p_queries, rxn.products, centre, retention)

    def _check(orig: Iterable[QueryContainer], clean: Iterable[QueryContainer]):
        for o, c in zip(orig, clean, strict=True):
            for idx in o.atoms_numbers:
                _o_atom, c_atom = o.atom(idx), c.atom(idx)
                if idx in centre:
                    assert c_atom.implicit_hydrogens not in ((), None)
                else:
                    assert c_atom.implicit_hydrogens in ((), set())

    _check(r_queries, cleaned_r)
    _check(p_queries, cleaned_p)


def test_process_extraction_result_uses_worker_serialized_rule(monkeypatch):
    """Parent aggregation must not parse rule SMARTS returned by workers."""

    def fail_if_parent_parses(_smarts):
        raise AssertionError("parent parsed worker rule SMARTS")

    monkeypatch.setattr(
        "synplan.chem.reaction.rules.extraction.parse_smarts",
        fail_if_parent_parses,
        raising=False,
    )
    result = ExtractionBatchResult(
        rule_records=[
            (
                7,
                [
                    ExtractedRuleRecord(
                        cgr_key="stable-cgr",
                        rule_smarts="[C:1]>>[O:1]",
                        reactor_validation="passed",
                    )
                ],
                "CO",
            )
        ],
        errors=[],
        n_multi_product=0,
    )
    rules_statistics = defaultdict(list)
    eligible_rules_statistics = defaultdict(list)
    cgr_to_rule = {}

    count = process_extraction_result(
        result,
        rules_statistics,
        eligible_rules_statistics,
        cgr_to_rule,
    )

    assert count == 1
    assert rules_statistics["stable-cgr"] == [7]
    assert eligible_rules_statistics["stable-cgr"] == [7]
    assert cgr_to_rule["stable-cgr"].rule_smarts == "[C:1]>>[O:1]"


def _tsv_columns(contents, *columns):
    rows = (line.split("\t") for line in contents.splitlines()[1:])
    return [tuple(row[i] for i in columns) for row in rows]


def test_ordered_batches_preserve_sources_across_all_outputs(tmp_path, capsys):
    oxidation = "[CH3:1][CH2:2][OH:3]>>[CH3:1][CH:2]=[O:3]"
    thiol = oxidation.replace("O", "S")
    reduction = ">>".join(reversed(oxidation.split(">>")))
    multi = "[CH3:1][OH:2].[CH3:3][OH:4]>>[CH2:1]=[O:2].[CH2:3]=[O:4]"
    rows = [
        oxidation,
        thiol,
        "not_a_reaction>>>bad",
        reduction,
        oxidation,
        multi,
        thiol,
    ]
    source = tmp_path / "input.smi"
    source.write_text("".join(f"{row}\tref{i}\n" for i, row in enumerate(rows)))
    config = RuleExtractionConfig(
        min_popularity=2, reactor_validation=False, single_product_only=True
    )

    def run(workers):
        directory = tmp_path / str(workers)
        directory.mkdir()
        extract_rules_from_reactions(
            config,
            str(source),
            str(directory / "rules.tsv"),
            workers,
            2,
            ignore_errors=True,
        )
        files = {
            path.name: path.read_text(encoding="utf-8") for path in directory.iterdir()
        }
        manifest = json.loads(files.pop("rules.manifest.json"))
        # Compare the decoded path before comparing the directory-independent fields.
        assert manifest.pop("source_stereo_file") == str(
            directory / "rules.stereo.jsonl"
        )
        summary = capsys.readouterr().out.replace(str(directory), "<output>")
        return files, manifest, summary

    files, manifest, summary = run(1)
    assert run(2) == (files, manifest, summary)
    assert (
        "processed 7, extracted 2 rules from 4 reactions (57.1%), failed 1" in summary
    )
    assert manifest["rule_count"] == 2
    assert _tsv_columns(files["rules.tsv"], 2) == [("0,4",), ("1,6",)]
    assert _tsv_columns(files["rules_policy_data.tsv"], 1) == [
        ("0",),
        ("1",),
        ("0",),
        ("1",),
    ]
    assert "not_a_reaction>>>bad\tref2\t" in files["rules.errors.tsv"]
    assert _tsv_columns(files["rules.audit.tsv"], 0, 2, 4) == [
        ("2", "ref2", "ValueError"),
        ("3", "ref3", "BelowMinPopularity"),
        ("5", "ref5", "SkippedMultiProduct"),
    ]
    records = [json.loads(line) for line in files["rules.stereo.jsonl"].splitlines()]
    assert [(r["reaction_index"], r["source"]["source_0001"]) for r in records] == [
        (i, f"ref{i}") for i in (0, 1, 3, 4, 5, 6)
    ]


@pytest.mark.parametrize("workers", [1, 2])
def test_empty_extraction_writes_headers_and_zero_counts(tmp_path, capsys, workers):
    source = tmp_path / "input.smi"
    source.write_text("")
    extract_rules_from_reactions(
        RuleExtractionConfig(), str(source), str(tmp_path / "rules.tsv"), workers, 2
    )
    assert (
        tmp_path / "rules.tsv"
    ).read_text() == "rule_smarts\tpopularity\treaction_indices\n"
    assert (
        tmp_path / "rules_policy_data.tsv"
    ).read_text() == "product_smiles\trule_id\n"
    assert (tmp_path / "rules.stereo.jsonl").read_text() == ""
    assert not (tmp_path / "rules.errors.tsv").exists()
    assert not (tmp_path / "rules.audit.tsv").exists()
    assert "processed 0 reactions, failed 0" in capsys.readouterr().out


def test_strict_extraction_releases_product_spool_on_error(tmp_path, monkeypatch):
    spool = tmp_path / "spool"
    spool.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(spool))
    source = tmp_path / "input.smi"
    source.write_text("not_a_reaction>>>bad\n")
    with pytest.raises(ValueError):
        extract_rules_from_reactions(
            RuleExtractionConfig(), str(source), str(tmp_path / "rules.tsv"), 1, 2
        )
    assert not list(spool.iterdir())
    assert not (tmp_path / "rules.tsv").exists()


def test_parallel_extraction_timeout_scales_with_batch_size(monkeypatch, tmp_path):
    """Parallel extraction timeout is configured as seconds/reaction * batch size."""

    observed = {}

    def fake_process_pool_map_stream(items, _worker_fn, **kwargs):
        observed["timeout"] = kwargs["timeout"]
        batch = next(iter(items))
        yield kwargs["on_timeout"](TimeoutError("slow batch"), batch)

    monkeypatch.setattr(
        "synplan.chem.reaction.rules.extraction.process_pool_map_stream",
        fake_process_pool_map_stream,
    )

    input_path = tmp_path / "reactions.smi"
    input_path.write_text(
        "[CH3:1][OH:2]>>[CH3:1][Cl:2]\n[CH3:1][NH2:2]>>[CH3:1][OH:2]\n",
        encoding="utf-8",
    )
    error_path = tmp_path / "rules.errors.tsv"

    extract_rules_from_reactions(
        config=RuleExtractionConfig(worker_timeout_per_reaction=2.5),
        reaction_data_path=str(input_path),
        reaction_rules_path=str(tmp_path / "rules.tsv"),
        num_cpus=2,
        batch_size=4,
        ignore_errors=True,
        error_file_path=str(error_path),
    )

    assert observed["timeout"] == 10.0
    error_text = error_path.read_text(encoding="utf-8")
    assert "rule extraction batch exceeded 10s timeout" in error_text
    assert "2.5s/reaction * batch_size=4" in error_text


def test_ignore_stereo_allows_validation_of_stereo_cleaned_rules():
    """Extraction can opt into the stereo-cleaned rule/reactor contract."""
    rxn_smi = (
        "[CH3:27][O-:28]."
        "[F:6][C:5]([F:8])([F:7])[c:4]1[cH:3][c:2]"
        "([cH:16][c:15]2[C@H:14]3[C@:12]"
        "([CH2:26][N:18]([C:19](=[O:25])[O:20]"
        "[C:21]([CH3:24])([CH3:22])[CH3:23])[CH2:17]3)"
        "([O:11][CH2:10][c:9]12)[CH3:13])[Br:1]>>"
        "[F:6][C:5]([F:8])([F:7])[c:4]1[c:9]2[CH2:10][O:11]"
        "[C@:12]3([CH2:26][NH:18][CH2:17][C@H:14]3[c:15]2"
        "[cH:16][c:2]([O:28][CH3:27])[cH:3]1)[CH3:13]"
    )
    base = {
        "min_popularity": 1,
        "single_product_only": True,
        "environment_atom_count": 1,
        "multicenter_rules": True,
        "include_rings": False,
        "include_func_groups": False,
        "keep_leaving_groups": True,
        "keep_incoming_groups": False,
        "keep_reagents": False,
    }

    stereo_cfg = RuleExtractionConfig(**base, ignore_stereo=False)
    stereo_rules, _ = extract_rules(stereo_cfg, smiles(rxn_smi))
    no_stereo_cfg = RuleExtractionConfig(**base, ignore_stereo=True)
    no_stereo_rules, _ = extract_rules(no_stereo_cfg, smiles(rxn_smi))

    assert stereo_rules[0].meta["reactor_validation"] == "passed"
    assert no_stereo_rules[0].meta["reactor_validation"] == "passed"


def test_print_extraction_summary_includes_error_count(capsys):
    """The processed-reaction summary should always report failed reactions."""
    record = ExtractedRuleRecord(
        cgr_key="stable-cgr",
        rule_smarts="[C:1]>>[O:1]",
        reactor_validation="passed",
    )

    print_extraction_summary(
        n_processed=10,
        sorted_rules=[(record, [1, 2, 3])],
        filter_stats={},
        error_counts=Counter({("extract_rules", "ValueError"): 2}),
        error_file_path=None,
    )

    output = capsys.readouterr().out
    assert "Finished: processed 10, extracted 1 rules" in output
    assert "failed 2" in output


def test_print_extraction_summary_uses_neutral_validation_label(capsys):
    """The aggregate label must cover failures and deliberately skipped validation."""
    print_extraction_summary(
        n_processed=1,
        sorted_rules=[],
        filter_stats={
            "total_unique_rules": 1,
            "rejected_reactor_validation": 1,
            "passed": 0,
        },
        error_counts=Counter(),
        error_file_path=None,
    )

    output = capsys.readouterr().out
    assert "no validation-eligible occurrences: 1 (100.0%)" in output
    assert "reactor validation failed" not in output
