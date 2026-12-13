"""Exercise priority-rule input through a single-target CLI search."""

import csv
import json
import pickle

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


def test_auto_priority_rule_cli_exports_one_grouped_step(
    tmp_path, monkeypatch, planning_args
):
    class EmptyPolicy:
        def predict_reaction_rules(self, *_):
            return iter(())

    monkeypatch.setattr(cli, "load_policy_function", lambda **_: EmptyPolicy())
    monkeypatch.setattr(search, "load_policy_function", lambda **_: EmptyPolicy())
    (tmp_path / "targets.smi").write_text("Cc1ccc(CCc2ccc(C)o2)o1\n")
    (tmp_path / "stock.smi").write_text(
        str(smiles("CC(=O)CCC(=O)CCC(=O)CCC(=O)C")) + "\n"
    )
    rule = ">>".join(reversed(CYCLIC_RULE.split(">>")))
    (tmp_path / "priority.csv").write_text(f"rule_smarts\n{rule}\n")
    write_config(
        tmp_path,
        {
            "max_iterations": 1,
            "min_mol_size": 0,
            "max_depth": 1,
            "priority_rule_multiapplication": "auto",
        },
    )
    result = CliRunner().invoke(
        cli.synplan, [*planning_args, "--priority_rules", "priority.csv"]
    )
    assert result.exit_code == 0, (result.output, result.exception)
    [[root]] = json.loads((tmp_path / "out/extracted_routes.json").read_text())
    [step] = root["children"]
    assert step["rule_source"] == "priority"
    assert step["meta"]["rma_applications"] == 2
    assert "rma" not in step["meta"]
    assert step["children"][0]["in_stock"]
    mapped = json.loads(
        (tmp_path / "out/extracted_routes_html/mapped_routes_0.json").read_text()
    )
    [exported] = mapped.values()
    assert exported["children"][0]["meta"]["rma_applications"] == 2
    assert "rma" not in exported["children"][0]["meta"]


@pytest.mark.parametrize(
    ("flag", "suffix"),
    [(None, None), ("--priority-rules", ".tsv"), ("--priority_rules", ".csv")],
)
def test_cli_policy_and_priority_reactors(
    tmp_path, monkeypatch, planning_args, flag, suffix
):
    # Only the checkpoint is stubbed. Search, rollout and reactor setup are real.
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
    policy_path = str(tmp_path / "policy.tsv")
    if flag is None:
        # Legacy pickles store the compiled settings of each policy rule.
        policy_path = str(tmp_path / "policy.pickle")
        compiled = load_reaction_rules(str(tmp_path / "policy.tsv"))
        with open(policy_path, "wb") as stream:
            pickle.dump([(rule, 1) for rule in compiled], stream)
    else:
        path = tmp_path / ("priority" + suffix)
        with path.open("w", newline="") as out:
            writer = csv.writer(out, delimiter="," if suffix == ".csv" else "\t")
            writer.writerow(["popularity", "rule_smarts"])
            writer.writerows([(1, CYCLIC_RULE), (1, LINEAR_RULE), (1, COMMA_RULE)])
        planning_args += [flag, str(path)]
        if suffix == ".tsv":
            tree["use_priority"] = True
    planning_args[planning_args.index("--reaction_rules") + 1] = policy_path
    write_config(tmp_path, tree)
    result = CliRunner().invoke(cli.synplan, planning_args)
    assert result.exit_code == 0, (result.output, result.exception)

    policy = load_reaction_rules(policy_path)
    assert received["evaluation_config"].reaction_rules is policy
    assert policy[2]._automorphism_filter
    assert not list(apply_reaction_rule(smiles(DIKETONE), policy[0]))
    with (tmp_path / "out/tree_search_stats.csv").open() as stream:
        (row,) = csv.DictReader(stream)
    assert not row["error"]
    if flag is None:
        assert row["priority_rules_tried"] == "0"
        assert row["num_routes"] == "0"
        return

    priority = received["priority_rules"]["priority"]
    assert [str(rule) for rule in priority] == [CYCLIC_RULE, LINEAR_RULE, COMMA_RULE]
    assert all(not rule._automorphism_filter for rule in priority)
    assert int(row["priority_rules_succeeded"]) > 0
    assert int(row["num_routes"]) > 0
    assert [
        [str(mol) for mol in products]
        for products in apply_reaction_rule(smiles(DIKETONE), priority[0])
    ] == [["Cc1ccc(C)o1"]]


def test_priority_file_respects_explicitly_disabled_config(tmp_path, planning_args):
    write_config(tmp_path, {"use_priority": False})
    result = CliRunner().invoke(
        cli.synplan, [*planning_args, "--priority_rules", "policy.tsv"]
    )
    assert result.exit_code == 2
    assert "use_priority" in result.output


@pytest.mark.parametrize(
    ("name", "contents", "message"),
    [
        ("empty.tsv", "rule_smarts\tpopularity\n", "--priority_rules"),
        ("invalid.csv", "name,reaction\na,b\n", "rule_smarts"),
        ("unmapped.csv", "rule_smarts\n[C]-[Cl]>>[C]\n", "unmapped"),
        ("broken.tsv", "rule_smarts\tpopularity\nnot_smarts\t1\n", "not_smarts"),
    ],
)
def test_invalid_priority_table(tmp_path, planning_args, name, contents, message):
    write_config(tmp_path, {})
    (tmp_path / name).write_text(contents)
    result = CliRunner().invoke(cli.synplan, [*planning_args, "--priority_rules", name])
    assert result.exit_code == 2
    assert message in result.output
