"""Tests for the reaction mapping module."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner
from pydantic import ValidationError

from synplan.chem.reaction.curation.mapping import (
    MappingConfig,
    _append_smi_source_fields,
)
from synplan.interfaces.cli import synplan
from synplan.utils.files import init_parse_worker, parse_one


class TestMappingConfig:
    def test_defaults(self):
        cfg = MappingConfig()
        assert cfg.batch_size == 16
        assert cfg.chunk_size == 5000
        assert cfg.device is None
        assert cfg.no_amp is False

    def test_custom_values(self):
        cfg = MappingConfig(batch_size=32, chunk_size=1000, device="cpu", no_amp=True)
        assert cfg.batch_size == 32
        assert cfg.device == "cpu"

    def test_bad_batch_size(self):
        with pytest.raises(ValidationError, match="batch_size"):
            MappingConfig(batch_size=0)

    def test_bad_chunk_size(self):
        with pytest.raises(ValidationError, match="chunk_size"):
            MappingConfig(chunk_size=-1)

    def test_bad_device(self):
        with pytest.raises(ValidationError, match="device"):
            MappingConfig(device="tpu")

    def test_round_trip_yaml(self, tmp_path: Path):
        cfg = MappingConfig(batch_size=4, device="cpu")
        yaml_path = tmp_path / "mapping.yaml"
        cfg.to_yaml(str(yaml_path))

        loaded = MappingConfig.from_yaml(str(yaml_path))
        assert loaded.batch_size == 4
        assert loaded.device == "cpu"
        assert loaded.chunk_size == cfg.chunk_size

    def test_from_yaml_minimal(self, tmp_path: Path):
        yaml_path = tmp_path / "minimal.yaml"
        yaml_path.write_text(yaml.dump({"batch_size": 128}))
        cfg = MappingConfig.from_yaml(str(yaml_path))
        assert cfg.batch_size == 128
        assert cfg.chunk_size == 5000


class TestMappingOutputMetadata:
    def test_smi_source_columns_are_restored(self):
        assert (
            _append_smi_source_fields(
                "mapped>>reaction",
                "original>>reaction\trow-42\tpatent-1,patent-2",
                "smi",
            )
            == "mapped>>reaction\trow-42\tpatent-1,patent-2"
        )

    def test_no_source_columns_or_non_smi_are_unchanged(self):
        assert (
            _append_smi_source_fields("mapped>>reaction", "original>>reaction", "smi")
            == "mapped>>reaction"
        )
        assert (
            _append_smi_source_fields(
                "mapped>>reaction", "original>>reaction\trow-42", "rdf"
            )
            == "mapped>>reaction"
        )


class TestParseOne:
    @pytest.fixture(autouse=True)
    def _init_worker(self):
        init_parse_worker("smi")

    def test_valid_reaction(self):
        rxn, err = parse_one("[CH3:1][OH:2]>>[CH2:1]=[O:2]")
        assert rxn is not None
        assert err is None

    def test_molecule_smiles_rejected(self):
        rxn, err = parse_one("CCO")
        assert rxn is None
        assert "not a reaction" in err

    def test_invalid_smiles(self):
        rxn, err = parse_one("NOT_A_SMILES")
        assert rxn is None
        assert err is not None

    def test_empty_string(self):
        rxn, err = parse_one("")
        assert rxn is None
        assert err is not None


class TestMappingCLI:
    def test_help(self):
        result = CliRunner().invoke(synplan, ["reaction_mapping", "--help"])
        assert result.exit_code == 0
        assert "--input" in result.output
        assert "--device" in result.output

    def test_missing_input(self):
        result = CliRunner().invoke(
            synplan, ["reaction_mapping", "--output", "out.smi"]
        )
        assert result.exit_code != 0

    def test_listed_in_help(self):
        result = CliRunner().invoke(synplan, ["--help"])
        assert "reaction_mapping" in result.output


@pytest.fixture
def mapping_pipeline(tmp_path, monkeypatch):
    """Run the actual parser and writer without a device or model weights."""
    from concurrent.futures import ThreadPoolExecutor

    from synplan.chem.reaction.curation import mapping

    monkeypatch.setattr(mapping, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(mapping, "Model", mapping.torch.nn.Identity)
    source = tmp_path / "input.smi"
    source.write_text("CCO>>CC=O\tfirst\nCC\tbad\nC>>C\tlast\n")
    output = tmp_path / "mapped.smi"

    def run():
        mapping.map_reactions_from_file(
            MappingConfig(device="cpu", chunk_size=1),
            source,
            output,
            num_workers=2,
            ignore_errors=True,
        )
        return output

    return mapping, run


def test_mapping_preserves_order_across_empty_chunks(mapping_pipeline, monkeypatch):
    mapping, run = mapping_pipeline
    monkeypatch.setattr(mapping, "_batched_attention", lambda *args: [None])
    monkeypatch.setattr(mapping, "_map_and_format", lambda pair: (str(pair[0]), None))
    output = run()
    rows = output.read_text().splitlines()
    assert [row.split("\t")[-1] for row in rows] == ["first", "last"]
    assert "CC\tbad\t" in output.with_suffix(".errors.tsv").read_text()


@pytest.mark.parametrize("stage", ["parse_chunk", "_batched_attention", "write"])
def test_mapping_stage_failure_reaches_caller(mapping_pipeline, monkeypatch, stage):
    import signal

    mapping, run = mapping_pipeline
    original = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(mapping, "_batched_attention", lambda *args: [None])

    def fail(*args):
        raise RuntimeError("stage failed")

    owner = mapping.MappingPipeline if stage == "write" else mapping
    monkeypatch.setattr(owner, stage, fail)
    with pytest.raises(RuntimeError, match="stage failed"):
        run()
    assert signal.getsignal(signal.SIGTERM) == original
