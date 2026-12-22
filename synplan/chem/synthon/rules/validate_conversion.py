"""Checks for generated building-block classes and synthon rules."""

import json
from operator import itemgetter

from chython import smarts

from synplan.chem.synthon.transformer import SynthonTransformer, query_labels


def check_classes(classes, class_fields):
    patterns = [
        (record["name"], key, pattern)
        for record in classes
        for key in class_fields
        for pattern in record[key]
    ]
    problems = check_counts(
        (classes, 147, "classes, expected 147"),
        (patterns, 2401, "classifier patterns, expected 2401"),
    )
    problems.extend(check_patterns(patterns))
    return problems


def check_patterns(patterns):
    problems = []
    for name, key, pattern in patterns:
        try:
            smarts(pattern)
        except Exception as exc:
            problems.append(f"{name}/{key}: {pattern!r} {exc}")
    return problems


def check_marks(classes, marks):
    problems = check_counts((marks, 147, "rule programs, expected 147"))
    name = itemgetter("name")
    if set(map(name, classes)) != set(map(name, marks)):
        problems.append("bb_classes and bb_marks names are not in 1:1 correspondence")
    steps = sum(len(m["steps"]) for m in marks)
    if steps != 389:
        problems.append(f"{steps} rule steps, expected 389")
    problems.extend(check_mark_programs(marks))
    return problems


def strategy_counts(marks):
    strategies = {"polymer": 0, "protecting_group": 0, "first_as_prep": 0, "normal": 0}
    for record in marks:
        strategies[record["strategy"]] += 1
    return strategies


def check_mark_programs(marks):
    problems = []
    strategies = strategy_counts(marks)
    if strategies != {
        "polymer": 4,
        "protecting_group": 38,
        "first_as_prep": 8,
        "normal": 97,
    }:
        problems.append(f"strategy dispatch counts {strategies}")
    # a protecting_group program with no boundary loses its whole deprotection stage silently
    sectionless = [
        m["name"]
        for m in marks
        if m["strategy"] == "protecting_group"
        and not any(s["is_pg_removal"] for s in m["steps"])
    ]
    if sectionless:
        problems.append(
            f"protecting-group programs with no `No` boundary: {sectionless}"
        )

    return problems


def rule_partitions(rules):
    return (
        [r for r in rules if not r["macro"] and not r["ring"]],
        [r for r in rules if r["macro"]],
        [r for r in rules if r["ring"]],
    )


def check_counts(*expectations):
    return [
        f"{len(records)} {description}"
        for records, expected, description in expectations
        if len(records) != expected
    ]


def rule_variants(record):
    return [record["smarts"]] if "smarts" in record else record["variants"]


def check_rule_variants(records, valid_tokens):
    problems = []
    for record in records:
        for text in rule_variants(record):
            problems.extend(check_variant(record, text, valid_tokens))
    return problems


def check_variant(record, text, valid_tokens):
    left, _right = text.split(">>")
    problems = []
    try:
        if query_labels(smarts(left)):
            problems.append(f"reactant-side token in {text!r}")
        transformer = SynthonTransformer.from_smarts(text)
    except Exception as exc:
        problems.append(f"{text!r} {type(exc).__name__}: {exc}")
        return problems
    problems.extend(
        f"{text!r} emits unknown token {token!r}"
        for token in transformer._synthon_labels.values()
        if token not in valid_tokens
    )
    if '"slots"' in json.dumps(record):
        problems.append(f"{text!r} carries a slots key")
    return problems


def check_pairs(rules):
    return check_counts(
        (
            rules["pairs"],
            29,
            "partner pairs, expected 29 (24 upstream + 2 for F7 + 3 for F18)",
        ),
        (
            rules["ring_pairs"],
            2,
            "ring-only pairs, expected 2 (the two cycloadditions)",
        ),
        (rules["forbidden_marks"], 12, "forbidden-mark entries, expected 12"),
    )
