"""Ground-Truth Flywheel: diffing, rule diagnosis/mining, backtesting, and adoption."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .ast_engine import PredicateCompiler, TriState, collect_leaves, evaluate_ast
from .binding import BindingIndex
from .fact_graph import FactExtractor
from .ontology import Ontology

if TYPE_CHECKING:
    from ..ports.interfaces import LLMPort
    from .dual_brain import AuditRunResult, Rule


@dataclass
class GroundTruthFeedback:
    """Real-world outcome / final human verdict used to drive the flywheel."""

    run_id: str
    record_id: str
    truth_decision: str  # "PASS" | "FAIL"
    reason: str
    missed_rule_hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "record_id": self.record_id,
            "truth_decision": self.truth_decision,
            "reason": self.reason,
            "missed_rule_hint": self.missed_rule_hint,
        }


@dataclass
class RuleProposal:
    """Candidate rule fix or new rule draft produced by the flywheel."""

    proposal_id: str
    kind: str  # "RULE_FIX" | "NEW_RULE_DRAFT" | "ALIAS_SUGGESTION"
    diff_tag: str  # "MATCH" | "FALSE_NEGATIVE_MISSED" | "FALSE_POSITIVE_STRICT"
    target_rule_id: str | None
    summary: str
    suggested_rule: dict[str, Any]
    status: str = "PENDING"  # "PENDING" | "BACKTESTED" | "ADOPTED" | "REJECTED"
    backtest_report: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "kind": self.kind,
            "diff_tag": self.diff_tag,
            "target_rule_id": self.target_rule_id,
            "summary": self.summary,
            "suggested_rule": dict(self.suggested_rule),
            "status": self.status,
            "backtest_report": dict(self.backtest_report),
        }


def compute_diff_tag(ai_decision: str, truth_decision: str) -> str:
    """Classify discrepancy between AI decision and ground-truth verdict."""
    ai_norm = ai_decision.upper()
    truth_norm = truth_decision.upper()
    if ai_norm == truth_norm:
        return "MATCH"
    if ai_norm in {"PASS", "WARN"} and truth_norm == "FAIL":
        return "FALSE_NEGATIVE_MISSED"
    if ai_norm == "FAIL" and truth_norm == "PASS":
        return "FALSE_POSITIVE_STRICT"
    return "DIFF_OTHER"


class FlywheelLoop:
    """Closes the loop from ground-truth feedback to backtested rule adoption."""

    def __init__(self, ontology: Ontology, llm_port: LLMPort) -> None:
        self.ontology = ontology
        self.llm_port = llm_port

    def record_feedback(
        self,
        audit_run: AuditRunResult,
        feedback: GroundTruthFeedback,
        existing_rules: list[Rule],
    ) -> RuleProposal | None:
        diff_tag = compute_diff_tag(audit_run.overall_decision, feedback.truth_decision)
        if diff_tag == "MATCH":
            return None

        proposal_dict = self.llm_port.propose_rule_change(
            ontology=self.ontology,
            audit_run=audit_run,
            feedback=feedback,
            diff_tag=diff_tag,
            existing_rules=existing_rules,
        )
        kind = proposal_dict.get("kind") or (
            "NEW_RULE_DRAFT" if diff_tag == "FALSE_NEGATIVE_MISSED" else "RULE_FIX"
        )
        return RuleProposal(
            proposal_id=f"prop_{uuid.uuid4().hex[:8]}",
            kind=kind,
            diff_tag=diff_tag,
            target_rule_id=proposal_dict.get("target_rule_id"),
            summary=proposal_dict.get("summary", feedback.reason),
            suggested_rule=proposal_dict.get("suggested_rule", {}),
            status="PENDING",
        )

    def backtest_proposal(
        self,
        proposal: RuleProposal,
        historical_records: list[dict[str, Any]],
        labeled_truths: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Replay a candidate rule against historical FactGraphs without calling LLMs."""
        compiler = PredicateCompiler(self.ontology)
        extractor = FactExtractor(self.ontology)

        precond = proposal.suggested_rule.get("precondition", "")
        ast = compiler.compile(precond)
        leaves = collect_leaves(ast)
        unmapped = sorted({leaf.raw_phrase for leaf in leaves if not leaf.mapped})

        matched_records = 0
        unknown_records = 0
        pruned_records = 0
        potential_regressions = 0
        target_hits = 0
        proposed_sev = str(proposal.suggested_rule.get("severity", "FAIL")).upper()

        for rec in historical_records:
            fg = extractor.extract(rec)
            state = evaluate_ast(ast, fg)
            rec_id = str(rec.get("record_id") or rec.get("id") or rec.get("order_id") or "")
            truth = (labeled_truths or {}).get(rec_id, "").upper()

            if state is TriState.TRUE:
                matched_records += 1
                if truth == "PASS" and proposed_sev == "FAIL":
                    potential_regressions += 1
                elif truth == "FAIL":
                    target_hits += 1
            elif state is TriState.UNKNOWN:
                unknown_records += 1
            else:
                pruned_records += 1

        total = len(historical_records)
        report: dict[str, Any] = {
            "total_historical": total,
            "matched_count": matched_records,
            "unknown_count": unknown_records,
            "pruned_count": pruned_records,
            "unmapped_phrases": unmapped,
            "all_mapped": len(unmapped) == 0,
            "potential_regressions": potential_regressions,
            "target_hits": target_hits,
            "safe_to_adopt": len(unmapped) == 0 and total > 0 and potential_regressions == 0,
        }
        proposal.backtest_report = report
        proposal.status = "BACKTESTED"
        return report

    def suggest_alias_patches(self, rules: list[Rule]) -> list[RuleProposal]:
        """Generate ALIAS_SUGGESTION proposals for unmapped phrases in active rules."""
        cov = BindingIndex(rules).coverage_report()
        proposals: list[RuleProposal] = []
        for phrase in cov.get("unmapped_phrases", []):
            proposals.append(
                RuleProposal(
                    proposal_id=f"prop_{uuid.uuid4().hex[:8]}",
                    kind="ALIAS_SUGGESTION",
                    diff_tag="UNMAPPED_TERM",
                    target_rule_id=None,
                    summary=f"Bind unmapped phrase '{phrase}' to an ontology property to eliminate UNKNOWN fallback.",
                    suggested_rule={"unmapped_phrase": phrase},
                    status="PENDING",
                )
            )
        return proposals

    def adopt_proposal(
        self,
        proposal: RuleProposal,
        rules: list[Rule],
    ) -> list[Rule]:
        """Apply an approved proposal to the active rule list."""
        from .dual_brain import Rule

        compiler = PredicateCompiler(self.ontology)
        spec = proposal.suggested_rule
        updated = list(rules)

        if proposal.target_rule_id:
            for r in updated:
                if r.id == proposal.target_rule_id:
                    r.name = spec.get("name", r.name)
                    r.precondition = spec.get("precondition", r.precondition)
                    r.check = spec.get("check", r.check)
                    r.body = spec.get("body", r.body)
                    r.severity = spec.get("severity", r.severity)
                    r.version += 1
                    r.compile(compiler)
                    proposal.status = "ADOPTED"
                    return updated

        new_rule = Rule(
            id=spec.get("id") or f"R_FW_{uuid.uuid4().hex[:4].upper()}",
            name=spec.get("name", "Flywheel Mined Rule"),
            domain=self.ontology.domain,
            precondition=spec.get("precondition", ""),
            check=spec.get("check", ""),
            body=spec.get("body", proposal.summary),
            severity=spec.get("severity", "FAIL"),
            enabled=True,
            version=1,
        )
        new_rule.compile(compiler)
        updated.append(new_rule)
        proposal.status = "ADOPTED"
        return updated
