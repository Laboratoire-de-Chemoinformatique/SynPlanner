"""Summaries of rule extraction and filtering."""

import logging
from pathlib import Path

from synplan.chem.reaction.curation.reaction_result import (
    ErrorEntry,
)
from synplan.utils.files import (
    RawReactionReader,
    extract_origin_fields,
    write_error_row,
)

logger = logging.getLogger("synplan.chem.reaction.rules.extraction")


def rule_filter_summary(stats: dict[str, int]) -> list[str]:
    total = stats.get("total_unique_rules", 0)
    if not total:
        return []
    lines = [f"Rule filtering ({total} unique rules extracted):"]
    for key, label in (
        ("rejected_reactor_validation", "no validation-eligible occurrences"),
        ("rejected_popularity", "below min popularity"),
        ("passed", "passed all filters"),
    ):
        count = stats.get(key, 0)
        if count or key == "passed":
            lines.append(f"  {label}: {count} ({count * 100 / total:.1f}%)")
    return lines


def audit_summary(counts, heading):
    if not counts:
        return []
    return [
        heading,
        *(
            f"  {stage}/{etype}={count}"
            for (stage, etype), count in counts.most_common()
        ),
    ]


def reaction_summary(n_processed, sorted_rules, n_errors, n_multi_product):
    n_covered = len({index for _, indices in sorted_rules for index in indices})
    if n_processed:
        summary_lines = [
            f"Finished: processed {n_processed}, extracted {len(sorted_rules)} rules "
            f"from {n_covered} reactions ({n_covered * 100 / n_processed:.1f}%), "
            f"failed {n_errors}"
        ]
    else:
        summary_lines = [f"Finished: processed 0 reactions, failed {n_errors}"]
    if n_multi_product and n_processed:
        summary_lines.append(
            f"Reactions skipped (multi-product): {n_multi_product} "
            f"({n_multi_product * 100 / n_processed:.1f}%)"
        )
    return summary_lines


def report_extraction(results, sorted_rules, filter_stats, paths):
    """Report one completed extraction with its error and audit paths."""
    error_path, audit_path = paths
    summary_lines = reaction_summary(
        results.processed,
        sorted_rules,
        sum(results.error_counts.values()),
        filter_stats.get("skipped_multi_product", 0),
    )
    summary_lines.extend(rule_filter_summary(filter_stats))
    summary_lines.extend(audit_summary(results.error_counts, "Extraction errors:"))
    summary_lines.extend(
        audit_summary(
            results.audit_counts,
            f"Non-retained reactions: {sum(results.audit_counts.values())}",
        )
    )
    for path, label in (
        (error_path, "Errors written to"),
        (audit_path, "Reaction audit written to"),
    ):
        if path is not None:
            summary_lines.append(f"{label}: {path}")
    summary = "\n".join(summary_lines)
    print(summary)
    logger.info(summary)


def write_reaction_audit_file(
    audit_file_path: Path,
    reaction_data_path: str,
    audit_entries_by_index: dict[int, ErrorEntry],
) -> None:
    """Write a per-reaction audit TSV, sorted by input line index.

    The audit row carries the original SMILES/source from the *input* file
    so it is reproducible against the user's data, plus the stage, error
    type and message captured during extraction or post-sort filtering.
    """
    with open(audit_file_path, "w", encoding="utf-8") as audit_file:
        audit_file.write(
            "# reaction_index\toriginal_smiles\tsource_info\tstage\t"
            "error_type\terror_message\n"
        )
        if not audit_entries_by_index:
            return
        raw_reader = RawReactionReader(reaction_data_path)
        for index, raw_item in enumerate(raw_reader):
            entry = audit_entries_by_index.get(index)
            if entry is None:
                continue
            if entry.original:
                original, source_info = entry.original, entry.source_info
            else:
                original, source_info = extract_origin_fields(
                    raw_item, raw_reader.format
                )
            audit_file.write(f"{index}\t")
            write_error_row(
                audit_file,
                original,
                source_info,
                entry.stage,
                entry.error_type,
                entry.message,
            )
