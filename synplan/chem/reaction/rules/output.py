"""Ordered rule support, per-reaction audit and output for one extraction run.

Workers provide serialized records. Only the parent knows which occurrences
survive the global popularity threshold and what policy index each rule gets.
"""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import TextIO

from synplan.chem.reaction.curation.reaction_result import (
    ErrorEntry,
    ExtractedRuleRecord,
    ExtractionBatchResult,
)
from synplan.chem.reaction.rules.config import RuleExtractionConfig
from synplan.chem.reaction.rules.filtering import (
    RuleOccurrence,
    make_rule_filter_audit_entry,
    sort_rules,
)
from synplan.chem.reaction.rules.reporting import (
    report_extraction,
    write_reaction_audit_file,
)
from synplan.chem.reaction.rules.vocabulary import file_digest
from synplan.utils.files import (
    load_rule_index_mapping_tsv,
    write_error_row,
)


@dataclass(frozen=True)
class OutputPaths:
    reaction_data: str
    base: str
    error: Path | None
    audit: Path | None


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

    def record_support(self, index, rule_records):
        """Keep all occurrences and select the first validation-eligible representative."""
        for rule_record in rule_records:
            cgr_key = rule_record.cgr_key
            self.all_rules[cgr_key].append(index)
            if rule_record.reactor_validation in (None, "passed"):
                self.eligible_rules[cgr_key].append(index)
                self.representatives.setdefault(cgr_key, rule_record)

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
            self.record_support(index, records)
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
                entry = make_rule_filter_audit_entry(
                    index, occurrences, self.eligible_rules, min_popularity
                )
                self._record_audit(entry, self.audit_counts)
        return rules, stats

    def write(
        self,
        config: RuleExtractionConfig,
        paths: OutputPaths,
        products_file: TextIO,
    ) -> None:
        """Report all outputs against the same final vocabulary and input indices."""
        rules, stats = self._filter(config.min_popularity)
        if paths.audit is not None:
            write_reaction_audit_file(paths.audit, paths.reaction_data, self.audit)
        _write_vocabulary(paths.base, rules, paths.reaction_data, config)
        report_extraction(self, rules, stats, (paths.error, paths.audit))
        _write_policy_data(paths.base, products_file)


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
