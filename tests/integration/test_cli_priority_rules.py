"""Exercise priority-rule input through a single-target CLI search."""

import csv

import pytest
import yaml
from chython import smiles
from click.testing import CliRunner

import synplan.interfaces.cli as cli
import synplan.mcts.search as search
from synplan.chem.reaction import apply_reaction_rule
from synplan.utils.loading import load_reaction_rules

# The cyclic oligo CDEF rule removes oxygen 8 to form a dimethylfuran.
CYCLIC_RULE = (
    "[C:1]-[C:2](-[C:3]-[C:4]-[C:5](-[C:6])=[O:7])=[O:8]>>"
    "[C:1]-[c:2]:1:[c:3]:[c:4]:[c:5](-[C:6]):[o:7]:1"
)
# The linear composite rule uses every mapped atom in its two precursors.
LINEAR_RULE = (
    "[C:1](=[O:2])(-[C:3]-[C:7]-[C:5](=[O:6])-[C:8])-[C:4]>>"
    "[C:5](=[O:6])(-[C:7])-[C:8].[C:1](=[O:2])(-[C:3])-[C:4]"
)
COMMA_RULE = "[C,N:1]-[O:2]>>[C:1].[O:2]"
DIKETONE = "CC(=O)CCC(=O)C"


@pytest.fixture
def planning_args(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Curated rules are preselected by strict substructure match, so the search
    # target has one additional carbon outside the mapped diketone pattern.
    (tmp_path / "targets.smi").write_text("CCC(=O)CCC(=O)C\n")
    (tmp_path / "stock.smi").write_text(str(smiles("CCc1ccc(C)o1")) + "\n")
    (tmp_path / "policy.ckpt").touch()
    (tmp_path / "policy.tsv").write_text(
        f"rule_smarts\tpopularity\n{CYCLIC_RULE}\t1\n{LINEAR_RULE}\t1\n{COMMA_RULE}\t1\n"
    )
    return [
        "planning",
        "--config",
        "config.yaml",
        "--targets",
        "targets.smi",
        "--building_blocks",
        "stock.smi",
        "--policy_network",
        "policy.ckpt",
        "--reaction_rules",
        "policy.tsv",
        "--results_dir",
        "out",
    ]


def write_config(tmp_path, tree):
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump({"tree": tree, "node_expansion": {}})
    )


@pytest.mark.parametrize(
    ("flag", "suffix", "source"),
    [
        (None, None, None),
        ("--priority-rules", ".tsv", "X"),
        ("--priority_rules", ".csv", None),
    ],
)
def test_cli_policy_and_priority_reactors(
    tmp_path, monkeypatch, planning_args, flag, suffix, source
):
    # Only the checkpoint is stubbed. Search, rollout setup and product generation are real.
    class EmptyPolicy:
        def predict_reaction_rules(self, *_):
            return iter(())

    monkeypatch.setattr(cli, "load_policy_function", lambda **_: EmptyPolicy())
    monkeypatch.setattr(search, "load_policy_function", lambda **_: EmptyPolicy())
    received = {}

    def record_search(**kwargs):
        received.update(kwargs)
        search.run_search(**kwargs)

    monkeypatch.setattr(cli, "run_search", record_search)
    tree = {"max_iterations": 2, "min_mol_size": 0, "max_depth": 2}
    if flag:
        path = tmp_path / ("priority" + suffix)
        with path.open("w", newline="") as out:
            writer = csv.writer(out, delimiter="," if suffix == ".csv" else "\t")
            writer.writerow(["popularity", "rule_smarts"])
            writer.writerows([(1, CYCLIC_RULE), (1, LINEAR_RULE), (1, COMMA_RULE)])
        planning_args += [flag, str(path)]
        if source:
            planning_args += ["--priority-source", source]
            tree.update(use_priority=True, priority_rule_multiapplication=True)
    write_config(tmp_path, tree)
    result = CliRunner().invoke(cli.synplan, planning_args)
    assert result.exit_code == 0, (result.output, result.exception)

    policy = received["reaction_rules"]
    assert policy is received["evaluation_config"].reaction_rules
    assert all(not rule._automorphism_filter for rule in policy)
    assert [str(rule) for rule in policy] == [CYCLIC_RULE, LINEAR_RULE, COMMA_RULE]
    assert not list(apply_reaction_rule(smiles(DIKETONE), policy[0]))
    # CLI options must not contaminate cached rule objects used by Python callers.
    assert load_reaction_rules("policy.tsv")[2]._automorphism_filter
    with (tmp_path / "out/tree_search_stats.csv").open() as stream:
        (row,) = csv.DictReader(stream)
    assert not row["error"]
    if flag is None:
        assert row["priority_rules_tried"] == "0"
        assert row["num_routes"] == "0"
        return

    priority = received["priority_rules"][source or "priority"]
    assert [str(rule) for rule in priority] == [CYCLIC_RULE, LINEAR_RULE, COMMA_RULE]
    assert all(not rule._automorphism_filter for rule in priority)
    assert int(row["priority_rules_succeeded"]) > 0
    assert int(row["num_routes"]) > 0
    for rule in [priority[1], policy[1]]:
        outcomes = list(apply_reaction_rule(smiles(DIKETONE), rule))
        assert [[str(mol) for mol in products] for products in outcomes] == [
            ["CC(C)=O", "CC(C)=O"]
        ]
    assert [
        [str(mol) for mol in products]
        for products in apply_reaction_rule(smiles(DIKETONE), priority[0])
    ] == [["Cc1ccc(C)o1"]]


def test_explicit_source_requires_priority_rules(tmp_path, planning_args):
    write_config(tmp_path, {})
    result = CliRunner().invoke(
        cli.synplan, [*planning_args, "--priority-source", "priority"]
    )
    assert result.exit_code == 2
    assert "--priority-source requires --priority_rules" in result.output


@pytest.mark.parametrize(("enabled", "with_file"), [(True, False), (False, True)])
def test_priority_yaml_conflicts(tmp_path, planning_args, enabled, with_file):
    write_config(tmp_path, {"use_priority": enabled})
    if with_file:
        planning_args += ["--priority_rules", "policy.tsv"]
    result = CliRunner().invoke(cli.synplan, planning_args)
    assert result.exit_code == 2
    assert "use_priority" in result.output


@pytest.mark.parametrize(
    ("name", "contents", "message"),
    [
        ("empty.tsv", "rule_smarts\tpopularity\n", "empty.tsv"),
        ("invalid.csv", "name,reaction\na,b\n", "rule_smarts"),
        ("broken.tsv", "rule_smarts\tpopularity\nnot_smarts\t1\n", "row 2"),
        ("rules.pickle", "", ".csv or .tsv"),
    ],
)
def test_invalid_priority_table(tmp_path, planning_args, name, contents, message):
    write_config(tmp_path, {})
    (tmp_path / name).write_text(contents)
    result = CliRunner().invoke(cli.synplan, [*planning_args, "--priority_rules", name])
    assert result.exit_code == 2
    assert message in result.output
