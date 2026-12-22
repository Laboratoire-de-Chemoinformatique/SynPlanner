"""Build-time validation of the converted synthon rules."""

from synplan.chem.synthon.rules.validate_conversion import check_patterns, check_variant


def test_variant_checks_emitted_tokens():
    text = "[C:1]>>[C_elec:1]"
    record = {"smarts": text}
    assert check_variant(record, text, {"elec"}) == []
    assert check_variant(record, text, set()) == [
        f"{text!r} emits unknown token 'elec'"
    ]


def test_invalid_class_pattern_is_reported_with_its_source():
    problems = check_patterns([("example", "also", "not SMARTS")])
    assert len(problems) == 1
    assert "example/also" in problems[0]
