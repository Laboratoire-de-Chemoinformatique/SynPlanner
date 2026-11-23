"""Exact-run checkpoint resume and visible aborts without model dependencies."""

import json
import sqlite3
from contextlib import closing

import pytest

from scripts import assess_thermochemistry as batch
from synplan.chem.reaction.score import AIMNetConfig, AIMNetReactionAssessor
from synplan.chem.reaction.score.aimnet.config import MolecularCalculationError
from synplan.chem.reaction.score.aimnet.molecular import (
    PROTON_REFERENCE,
    AIMNetMolecularCalculator,
)
from synplan.mcts.search import export_routes_artifact

from .test_aimnet import Calculator, route


def inject(monkeypatch, calculator):
    class Injected(AIMNetReactionAssessor):
        def __init__(self, config, cache_path, **kwargs):
            super().__init__(config, cache_path, calculator=calculator)

    monkeypatch.setattr(batch, "AIMNetReactionAssessor", Injected)


def input_file(tmp_path, texts):
    path = tmp_path / "routes.json"
    path.write_text(
        json.dumps(
            {str(i + 10): route(text).to_json() for i, text in enumerate(texts)}
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("solved", [True, False])
def test_single_target_planner_export_through_assessment(tmp_path, monkeypatch, solved):
    inject(monkeypatch, Calculator())
    trees = (
        [route(text).to_json() for text in ("CCO>>CCO", "COC>>CCO")] if solved else []
    )
    artifact = export_routes_artifact({"CCO": trees}, tmp_path)
    output = tmp_path / "results"
    manifest = batch.run_thermochemistry_assessment(
        artifact, output, AIMNetConfig(), tmp_path / "cache.json"
    )
    exported = json.loads((output / "routes_aimnet.json").read_text())
    labels = [str(i) for i in range(len(trees))]
    assert manifest["source"]["route_ids"] == list(exported) == labels
    assert manifest["source"]["steps"] == len(trees)
    assert [tree["children"][0]["smiles"] for tree in exported.values()] == [
        tree["children"][0]["smiles"] for tree in trees
    ]


@pytest.mark.parametrize("wrapped", [True, False])
def test_load_route_id_mapping_preserves_ids_and_order(tmp_path, wrapped):
    saved = {name: route().to_json() for name in ("42", "7")}
    source = tmp_path / "routes.json"
    source.write_text(json.dumps({"CCO": saved} if wrapped else saved))
    assert batch.load_routes(source)[0] == ["42", "7"]


def test_resume_complete_run_and_successful_cache_verification(tmp_path, monkeypatch):
    calculator = Calculator()
    inject(monkeypatch, calculator)
    source = input_file(tmp_path, ["CCO>>CCO", "O>>O"])
    output = tmp_path / "results"
    cache = tmp_path / "cache.json"
    result = batch.run_assessment(
        source, output, AIMNetConfig(), cache, verify_cache=True
    )
    assert result["cached_rerun"]["molecular_calculations"] == 0
    assert calculator.calls == ["CCO", "O"]
    assert len(list((output / "reactions").glob("*.json"))) == 2
    resumed = batch.run_assessment(
        source, output, AIMNetConfig(), cache, verify_cache=True
    )
    assert resumed["resumed_reactions"] == 2
    assert calculator.calls == ["CCO", "O"]
    assert list(
        json.loads((output / "routes_aimnet.json").read_text(encoding="utf-8"))
    ) == ["10", "11"]


@pytest.fixture
def aqueous_config(pytestconfig):
    return AIMNetConfig.from_yaml(
        str(pytestconfig.rootpath / "configs/aimnet_aqueous.yaml")
    )


@pytest.fixture
def aqueous_backend(monkeypatch):
    calls = []

    def calculate(self, species):
        calls.append((self.config.phase, species))
        if calls[-1] == ("cpcm_water", "[NH4+]"):
            raise MolecularCalculationError(
                "conformers", "no_valid_minimum", "raw ion failed"
            )
        return {
            **Calculator().calculate(species),
            "electronic_energy_reference": PROTON_REFERENCE,
        }

    monkeypatch.setattr(
        AIMNetMolecularCalculator, "identity", lambda self: {"phase": self.config.phase}
    )
    monkeypatch.setattr(AIMNetMolecularCalculator, "calculate", calculate)
    return calls


@pytest.mark.parametrize("suffix", [".json", ".sqlite"])
def test_verify_aqueous_fallback_then_retry_in_new_assessment(
    tmp_path, aqueous_backend, aqueous_config, suffix
):
    source = input_file(tmp_path, ["N.Cl>>[NH4+].[Cl-]"])
    cache = tmp_path / ("molecules" + suffix)
    output = tmp_path / "assessed"
    manifest = batch.run_assessment(
        source, output, aqueous_config, cache, verify_cache=True
    )
    assert manifest["run_status"] == "complete"
    assert manifest["cached_rerun"]["successful_reactions"] == 1
    assert manifest["cached_rerun"]["molecular_calculations"] == 0
    annotation = json.loads((output / "reactions/00000.json").read_text())["annotation"]
    assert annotation["status"] == "ok"
    correction = annotation["molecules"]["[NH4+]"]["corrections"][0]
    assert correction["reason"] == "base_pka"
    assert correction["raw_species_failure"]["reason"] == "no_valid_minimum"
    assert aqueous_backend.count(("cpcm_water", "[NH4+]")) == 1
    aqueous_backend.clear()
    batch.run_assessment(source, tmp_path / "retry", aqueous_config, cache)
    assert aqueous_backend == [("cpcm_water", "[NH4+]")]


@pytest.mark.parametrize("missing", ["N", "[H+]"])
def test_verify_fallback_requires_cached_parent_and_gas_proton(
    tmp_path, aqueous_backend, aqueous_config, missing
):
    source = input_file(tmp_path, ["N.Cl>>[NH4+].[Cl-]"])
    cache = tmp_path / "molecules.sqlite"
    output = tmp_path / "assessed"
    batch.run_assessment(source, output, aqueous_config, cache)
    with closing(sqlite3.connect(cache)) as db, db:
        assert (
            db.execute("DELETE FROM molecules WHERE smiles=?", (missing,)).rowcount > 0
        )
    aqueous_backend.clear()
    with pytest.raises(RuntimeError, match="Missing verified cache entry") as caught:
        batch.run_assessment(source, output, aqueous_config, cache, verify_cache=True)
    assert missing in str(caught.value)
    assert aqueous_backend == []


def test_verify_fallback_detects_changed_reaction_energy(
    tmp_path, aqueous_backend, aqueous_config
):
    source = input_file(tmp_path, ["N.Cl>>[NH4+].[Cl-]"])
    cache = tmp_path / "molecules.sqlite"
    output = tmp_path / "assessed"
    batch.run_assessment(source, output, aqueous_config, cache)
    checkpoint = output / "reactions/00000.json"
    record = json.loads(checkpoint.read_text())
    record["annotation"]["variants"][0]["delta_g"] += 1
    checkpoint.write_text(json.dumps(record))
    aqueous_backend.clear()
    with pytest.raises(RuntimeError, match="Cache verification mismatch"):
        batch.run_assessment(source, output, aqueous_config, cache, verify_cache=True)
    assert aqueous_backend == []


def test_abort_keeps_results_and_marks_unprocessed_steps(tmp_path, monkeypatch):
    class Broken(Calculator):
        def calculate(self, text):
            if text == "O":
                raise RuntimeError("model failed unexpectedly")
            return super().calculate(text)

    inject(monkeypatch, Broken())
    source = input_file(tmp_path, ["CCO>>CCO", "O>>O", "C>>C"])
    output = tmp_path / "results"
    with pytest.raises(RuntimeError, match="unexpectedly"):
        batch.run_assessment(source, output, AIMNetConfig(), tmp_path / "cache.json")
    data = json.loads((output / "routes_aimnet.json").read_text(encoding="utf-8"))
    annotations = [
        row["children"][0]["meta"]["thermochemistry"] for row in data.values()
    ]
    assert annotations[0]["status"] == "ok"
    assert all(a["failure"]["reason"] == "run_aborted" for a in annotations[1:])
    assert "Traceback" in (output / "error.log").read_text(encoding="utf-8")
    assert "Errored — run aborted" in (output / "routes_aimnet.html").read_text(
        encoding="utf-8"
    )
    assert (
        json.loads((output / "run_summary.json").read_text(encoding="utf-8"))[
            "run_status"
        ]
        == "aborted"
    )


def test_incompatible_run_preserves_existing_reports(tmp_path, monkeypatch):
    inject(monkeypatch, Calculator())
    source = input_file(tmp_path, ["CCO>>CCO"])
    output = tmp_path / "results"
    cache = tmp_path / "cache.json"
    batch.run_assessment(source, output, AIMNetConfig(), cache)
    saved = {
        name: (output / name).read_bytes()
        for name in (
            "routes_aimnet.html",
            "routes_aimnet.json",
            "run_summary.json",
            "checkpoint.json",
        )
    }
    with pytest.raises(batch.IncompatibleCheckpointError):
        batch.run_assessment(source, output, AIMNetConfig(temperature=310), cache)
    assert {name: (output / name).read_bytes() for name in saved} == saved


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("error_type", [ImportError, FileNotFoundError, RuntimeError])
def test_resume_startup_failure_preserves_publication(
    tmp_path, monkeypatch, partial, error_type
):
    class Backend(Calculator):
        broken_identity = False

        def identity(self):
            if self.broken_identity:
                raise error_type("startup unavailable")
            return super().identity()

        def calculate(self, text):
            if partial and text == "O":
                raise RuntimeError("interrupted calculation")
            return super().calculate(text)

    backend = Backend()
    inject(monkeypatch, backend)
    source = input_file(tmp_path, ["CCO>>CCO", "O>>O"])
    output = tmp_path / "results"
    if partial:
        with pytest.raises(RuntimeError):
            batch.run_assessment(
                source, output, AIMNetConfig(), tmp_path / "cache.json"
            )
    else:
        batch.run_assessment(source, output, AIMNetConfig(), tmp_path / "cache.json")
    saved = {
        p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()
    }
    backend.broken_identity = True
    with pytest.raises(error_type, match="startup unavailable"):
        batch.run_assessment(source, output, AIMNetConfig(), tmp_path / "cache.json")
    assert all((output / name).read_bytes() == data for name, data in saved.items())
    failures = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in output.glob("attempts/*/failure.json")
    ]
    assert any(r["stage"] == "startup" for r in failures)


def test_cleanup_and_export_errors_do_not_mask_original(tmp_path, monkeypatch):
    from scripts import aimnet_workers

    class Broken(Calculator):
        def __init__(self, *args):
            super().__init__()

        def identity(self):
            raise ImportError("original startup error")

        def close(self):
            raise RuntimeError("cleanup error")

    monkeypatch.setattr(aimnet_workers, "CPUMolecularWorkers", Broken)

    def broken_export(*args):
        raise OSError("export error")

    monkeypatch.setattr(batch, "export_results", broken_export)
    source = input_file(tmp_path, ["O>>O"])
    with pytest.raises(ImportError, match="original startup error") as caught:
        batch.run_assessment(
            source, tmp_path / "new", AIMNetConfig(), tmp_path / "cache.json", workers=2
        )
    assert any("cleanup error" in note for note in caught.value.__notes__)
    assert any("export error" in note for note in caught.value.__notes__)
