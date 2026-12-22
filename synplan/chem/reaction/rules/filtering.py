"""Reasons why extracted rules did not survive filtering."""

from collections import Counter

from synplan.chem.reaction.curation.reaction_result import (
    ErrorEntry,
    ExtractedRuleRecord,
)
from synplan.utils.files import tsv_safe

RuleOccurrence = tuple[str, str | None]


def filtered_rule_reason(
    occurrence: RuleOccurrence,
    eligible_rules_statistics: dict,
    min_popularity: int,
) -> str:
    """Mirror :func:`sort_rules` for one source reaction's rule occurrence.

    Returns ``"multicenter"``, a validation reason,
    ``"below_min_popularity"``, or ``"retained"``.
    """
    cgr_key, validation = occurrence
    if validation == "skipped_multicenter_component":
        return "multicenter"
    if validation is not None and validation != "passed":
        return f"reactor_validation_{validation}"
    if len(eligible_rules_statistics.get(cgr_key, [])) < min_popularity:
        return "below_min_popularity"
    return "retained"


def make_rule_filter_audit_entry(
    index: int,
    rule_occurrences: list[RuleOccurrence],
    eligible_rules_statistics: dict,
    min_popularity: int,
) -> ErrorEntry:
    """Build an audit entry for a reaction whose extracted rules all got filtered."""
    reason_counts = Counter(
        filtered_rule_reason(
            occurrence,
            eligible_rules_statistics,
            min_popularity,
        )
        for occurrence in rule_occurrences
    )
    reason_counts.pop("retained", None)
    error_type, message = rule_filter_message(reason_counts, min_popularity)
    return ErrorEntry(
        original="",
        stage="rule_filtering",
        error_type=error_type,
        message=tsv_safe(message),
        line_number=index,
    )


def rule_filter_message(reason_counts: Counter, min_popularity: int) -> tuple[str, str]:
    if not reason_counts:
        return (
            "UnknownRuleFilter",
            "reaction did not map to a retained rule for an unknown reason",
        )
    if set(reason_counts) == {"below_min_popularity"}:
        return (
            "BelowMinPopularity",
            f"all extracted rules were below min_popularity={min_popularity}",
        )
    if set(reason_counts) == {"multicenter"}:
        return (
            "MultiCenter",
            "full-reaction validation was skipped for all component rules "
            f"extracted from a multicenter reaction (rules={reason_counts['multicenter']})",
        )
    if "reactor_validation_could_not_be_assessed" in reason_counts:
        return (
            "ReactorValidationIncomplete",
            f"reactor correspondence was not completely assessed ({dict(reason_counts)})",
        )
    validation_failed = all(
        reason.startswith("reactor_validation_") for reason in reason_counts
    )
    error_type = "ReactorValidationFailed" if validation_failed else "AllRulesFiltered"
    label = "failed reactor validation" if validation_failed else "were filtered out"
    prefix = "reactor_validation_" if validation_failed else ""
    details = ", ".join(
        f"{reason.removeprefix(prefix)}={count}"
        for reason, count in sorted(reason_counts.items())
    )
    return error_type, f"all extracted rules {label} ({details})"


def sort_rules(
    all_rules_stats: dict,
    eligible_rules_stats: dict,
    cgr_to_rule: dict,
    min_popularity: int,
) -> tuple[list[tuple[ExtractedRuleRecord, list[int]]], dict[str, int]]:
    """
    Sort rules using eligible support while accounting for every canonical key.

    :param all_rules_stats: Every occurrence index for each canonical rule CGR.
        This collection determines the number of unique extracted rules.
    :param eligible_rules_stats: Occurrence indices with validation disabled or
        passed. Only these indices determine popularity and output support.
    :param cgr_to_rule: Rule CGRs mapped to their first eligible serialized record.
    :param min_popularity: The minimum number of times a rule must be applied to be
        considered. Default is 3.

    :return: A tuple of (sorted_rules, filter_stats) where *sorted_rules* is a list of
        tuples with a serialized rule record and its application indices, sorted by
        descending popularity, and *filter_stats* is a dict with counts of rules
        rejected at each filtering stage.

    """
    passed = []
    filter_stats = {
        "total_unique_rules": 0,
        "rejected_reactor_validation": 0,
        "rejected_popularity": 0,
        "passed": 0,
    }

    for cgr in all_rules_stats:
        filter_stats["total_unique_rules"] += 1
        eligible_indices = eligible_rules_stats.get(cgr, [])
        if not eligible_indices:
            filter_stats["rejected_reactor_validation"] += 1
            continue
        if len(eligible_indices) < min_popularity:
            filter_stats["rejected_popularity"] += 1
            continue
        filter_stats["passed"] += 1
        passed.append((cgr_to_rule[cgr], eligible_indices))

    passed.sort(key=lambda x: -len(x[1]))
    return passed, filter_stats
