"""Ordered rule support, per-reaction audit and output for one extraction run.

Workers provide serialized records. Only the parent knows which occurrences
survive the global popularity threshold and what policy index each rule gets.
"""

import json
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from importlib.metadata import version
from io import TextIOWrapper
from pathlib import Path
from typing import TextIO

from synplan.chem.reaction.curation.reaction_result import (
    ErrorEntry,
    ExtractedRuleRecord,
    ExtractionBatchResult,
)
from synplan.chem.reaction.rules.config import RuleExtractionConfig
from synplan.chem.reaction.rules.vocabulary import file_digest
from synplan.utils.files import (
    RawReactionReader,
    extract_origin_fields,
    load_rule_index_mapping_tsv,
    tsv_safe,
    write_error_row,
)

logger = logging.getLogger(f"{__package__}.extraction")

RuleOccurrence = tuple[str, str | None]


@dataclass
class ExtractionResults:
    """The reduction of a stream of batches, in original input order."""

    all_rules: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))
    eligible_rules: dict[str, list[int]] = field(
        default_factory=lambda: defaultdict(list)
    )
    representatives: dict[str, ExtractedRuleRecord] = field(default_factory=dict)
    occurrences: dict[int, list[RuleOccurrence]] = field(default_factory=dict)
    audit: dict[int, ErrorEntry] = field(default_factory=dict)
    audit_counts: Counter = field(default_factory=Counter)
    error_counts: Counter = field(default_factory=Counter)
    processed: int = 0
    multi_product: int = 0

    def consume(
        self,
        batch: ExtractionBatchResult,
        *,
        products_file: TextIO | None = None,
        stereo_file: TextIO | None = None,
        error_file: TextIO | None = None,
    ) -> int:
        """Ingest once; count each input as a rule source, error or skip."""
        for index, records, _product in batch.rule_records:
            _update_rules_statistics(
                self.all_rules,
                self.eligible_rules,
                self.representatives,
                index,
                records,
            )
            self.occurrences[index] = [
                (record.cgr_key, record.reactor_validation) for record in records
            ]
        for entries, counts in (
            (batch.errors, self.error_counts),
            (batch.audit_entries, self.audit_counts),
        ):
            for entry in entries:
                self._record_audit(entry, counts)
        self.write_batch(batch, products_file, stereo_file, error_file)
        self.multi_product += batch.n_multi_product
        count = len(batch.rule_records) + len(batch.errors) + len(batch.audit_entries)
        self.processed += count
        return count

    @staticmethod
    def write_batch(batch, products_file, stereo_file, error_file):
        if stereo_file is not None:
            stereo_file.writelines(
                json.dumps(record, sort_keys=True) + "\n"
                for record in batch.stereo_records
            )
        if products_file is not None:
            products_file.writelines(
                f"{index}\t{product}\n" for index, _, product in batch.rule_records
            )
        if error_file is not None:
            for entry in batch.errors:
                write_error_row(
                    error_file,
                    entry.original,
                    entry.source_info,
                    entry.stage,
                    entry.error_type,
                    entry.message,
                )

    def _record_audit(self, entry: ErrorEntry, counts: Counter) -> None:
        if entry.line_number is not None:
            self.audit[entry.line_number] = entry
        counts[(entry.stage, entry.error_type)] += 1

    def _filter(self, min_popularity: int):
        rules, stats = sort_rules(
            self.all_rules, self.eligible_rules, self.representatives, min_popularity
        )
        stats["skipped_multi_product"] = self.multi_product
        retained = {index for _, indices in rules for index in indices}
        # Only now do we know which reactions lost *every* occurrence.
        for index, occurrences in self.occurrences.items():
            if index not in retained and index not in self.audit:
                entry = _make_rule_filter_audit_entry(
                    index, occurrences, self.eligible_rules, min_popularity
                )
                self._record_audit(entry, self.audit_counts)
        return rules, stats

    def write(
        self,
        config: RuleExtractionConfig,
        reaction_data_path: str,
        base: str,
        products_file: TextIO,
        *,
        error_path: Path | None,
        audit_path: Path | None,
    ) -> None:
        """Report all outputs against the same final vocabulary and input indices."""
        rules, stats = self._filter(config.min_popularity)
        if audit_path is not None:
            _write_reaction_audit_file(audit_path, reaction_data_path, self.audit)
        _write_vocabulary(base, rules, reaction_data_path, config)
        print_extraction_summary(
            self.processed,
            rules,
            stats,
            self.error_counts,
            error_path,
            audit_counts=self.audit_counts,
            audit_file_path=audit_path,
        )
        _write_policy_data(base, products_file)


def _update_rules_statistics(
    all_rules_statistics: dict,
    eligible_rules_statistics: dict,
    cgr_to_rule: dict,
    index: int,
    rule_records: list[ExtractedRuleRecord],
) -> None:
    """Update all-occurrence and eligible-occurrence rule support.

    Deduplication is performed by ``cgr_key``, which is canonical with
    respect to atom numbering (see
    :func:`synplan.chem.utils.canonical_query_cgr_key`) — so chemically
    identical rules from different workers collapse here at ingest time.
    All occurrences are retained for unique-rule/filter accounting. Only
    occurrences with validation disabled or passed contribute to popularity
    and output indices. The first such eligible record becomes the canonical
    representative, so a failed first occurrence cannot poison later support.
    """
    for rule_record in rule_records:
        cgr_key = rule_record.cgr_key
        all_rules_statistics[cgr_key].append(index)
        if rule_record.reactor_validation in (None, "passed"):
            eligible_rules_statistics[cgr_key].append(index)
            cgr_to_rule.setdefault(cgr_key, rule_record)


def process_extraction_result(
    result: ExtractionBatchResult,
    all_rules_statistics: dict,
    eligible_rules_statistics: dict,
    cgr_to_rule: dict,
    error_file: TextIOWrapper | None = None,
    error_counts: Counter | None = None,
    multi_product_count: list[int] | None = None,
    products_file: TextIOWrapper | None = None,
    audit_entries_by_index: dict[int, ErrorEntry] | None = None,
    reaction_rule_occurrences_by_index: dict[int, list[RuleOccurrence]] | None = None,
    audit_counts: Counter | None = None,
    stereo_file: TextIOWrapper | None = None,
) -> int:
    """Process a single ExtractionBatchResult, updating rules statistics.

    :param result: ExtractionBatchResult returned by a worker.
    :param all_rules_statistics: All reaction indices observed for each CGR key.
    :param eligible_rules_statistics: Validation-eligible indices for each CGR key.
    :param cgr_to_rule: CGR keys mapped to their first eligible rule record.
    :param error_file: Optional file handle to write failed reactions.
    :param error_counts: Optional counter to accumulate error categories.
    :param multi_product_count: Single-element list used as mutable accumulator.
    :param products_file: Optional file handle to write ``reaction_id\\tproduct_smiles``.
    :param audit_entries_by_index: Optional mapping populated with informational
        per-reaction audit entries (multi-product skips, no-rules-extracted,
        parse errors). Used to build the final audit file in input-line order.
    :param reaction_rule_occurrences_by_index: Optional compact per-reaction
        occurrence metadata. Each tuple stores the rule CGR key and validation
        outcome. Used after :func:`sort_rules` to attribute filtering to each
        occurrence.
    :param audit_counts: Optional counter to accumulate audit-entry categories.
    :return: Number of reactions processed in this batch (for progress bar).
    """
    # Compatibility for callers reducing into their own containers. The pipeline
    # keeps one ExtractionResults for its entire run instead.
    results = ExtractionResults(
        all_rules_statistics, eligible_rules_statistics, cgr_to_rule
    )
    if reaction_rule_occurrences_by_index is not None:
        results.occurrences = reaction_rule_occurrences_by_index
    if audit_entries_by_index is not None:
        results.audit = audit_entries_by_index
    if error_counts is not None:
        results.error_counts = error_counts
    if audit_counts is not None:
        results.audit_counts = audit_counts
    count = results.consume(
        result,
        products_file=products_file,
        stereo_file=stereo_file,
        error_file=error_file,
    )
    if multi_product_count is not None:
        multi_product_count[0] += results.multi_product
    return count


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


def _filtered_rule_reason(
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


def _make_rule_filter_audit_entry(
    index: int,
    rule_occurrences: list[RuleOccurrence],
    eligible_rules_statistics: dict,
    min_popularity: int,
) -> ErrorEntry:
    """Build an audit entry for a reaction whose extracted rules all got filtered."""
    reason_counts = Counter(
        _filtered_rule_reason(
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


def _write_reaction_audit_file(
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


def _rule_filter_summary(stats: dict[str, int]) -> list[str]:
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


def print_extraction_summary(
    n_processed: int,
    sorted_rules: list[tuple[ExtractedRuleRecord, list[int]]],
    filter_stats: dict[str, int],
    error_counts: Counter,
    error_file_path: Path | None,
    audit_counts: Counter | None = None,
    audit_file_path: Path | None = None,
) -> None:
    """Print a categorized summary of rule extraction results."""
    summary_lines = reaction_summary(
        n_processed,
        sorted_rules,
        sum(error_counts.values()),
        filter_stats.get("skipped_multi_product", 0),
    )
    summary_lines.extend(_rule_filter_summary(filter_stats))
    summary_lines.extend(audit_summary(error_counts, "Extraction errors:"))
    summary_lines.extend(
        audit_summary(
            audit_counts,
            f"Non-retained reactions: {sum((audit_counts or {}).values())}",
        )
    )
    for path, label in (
        (error_file_path, "Errors written to"),
        (audit_file_path, "Reaction audit written to"),
    ):
        if path is not None:
            summary_lines.append(f"{label}: {path}")
    summary = "\n".join(summary_lines)
    print(summary)
    logger.info(summary)


def _write_vocabulary(base, sorted_rules, reaction_data_path, config):
    rules_tsv_path = f"{base}.tsv"
    with open(rules_tsv_path, "w", encoding="utf-8") as tsv_file:
        tsv_file.write("rule_smarts\tpopularity\treaction_indices\n")
        for rule, indices in sorted_rules:
            tsv_file.write(
                f"{rule.rule_smarts}\t{len(indices)}\t{','.join(map(str, indices))}\n"
            )

    manifest = {
        "schema": "synplan-rules/2",
        "stereo_schema": 1,
        "preserve_stereo": not config.ignore_stereo,
        "chython_version": version("chython-synplan"),
        "input_sha256": file_digest(reaction_data_path),
        "rules_sha256": file_digest(rules_tsv_path),
        "source_stereo_file": f"{base}.stereo.jsonl",
        "rule_count": len(sorted_rules),
        "policy_compatibility": "requires the exact ordered rule vocabulary used for training",
    }
    Path(f"{base}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def _write_policy_data(base: str, products_file: TextIO) -> None:
    """Replay product SMILES from the spool in input order, without re-parsing."""
    policy_data_path = f"{base}_policy_data.tsv"
    reaction_rule_pairs = load_rule_index_mapping_tsv(f"{base}.tsv")
    n_mapped = 0
    with open(policy_data_path, "w", encoding="utf-8") as out:
        out.write("product_smiles\trule_id\n")
        for line in products_file:
            reaction_id_str, product_smi = line.rstrip("\n").split("\t", 1)
            for rule_id in reaction_rule_pairs.get(int(reaction_id_str), ()):
                out.write(f"{product_smi}\t{rule_id}\n")
                n_mapped += 1

    n_expected = sum(len(rule_ids) for rule_ids in reaction_rule_pairs.values())
    print(
        f"Policy training data: {n_mapped}/{n_expected} examples written to "
        f"{policy_data_path}"
    )
