"""Dual-Brain execution engine: 0ms 3-valued Left-Brain gate + LLM Right Brain."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .ast_engine import ASTNode, PredicateCompiler, TriState, evaluate_ast
from .fact_graph import ConstraintEngine, FactExtractor, FactGraph
from .ontology import Ontology

if TYPE_CHECKING:
    from ..ports.interfaces import LLMPort, ParserPort


@dataclass
class Rule:
    """Governed business rule with natural-language precondition, optional L1 check, and judgment body."""

    id: str
    name: str
    domain: str
    precondition: str
    body: str
    severity: str = "FAIL"  # "FAIL" | "WARN"
    enabled: bool = True
    version: int = 1
    check: str = ""
    compiled_ast: ASTNode | None = None
    compiled_check_ast: ASTNode | None = None

    @property
    def execution_mode(self) -> str:
        return "symbolic" if self.check.strip() else "semantic"

    def compile(self, compiler: PredicateCompiler) -> ASTNode | None:
        self.compiled_ast = compiler.compile(self.precondition)
        self.compiled_check_ast = compiler.compile(self.check) if self.check.strip() else None
        return self.compiled_ast

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "domain": self.domain,
            "precondition": self.precondition,
            "check": self.check,
            "execution_mode": self.execution_mode,
            "body": self.body,
            "severity": self.severity,
            "enabled": self.enabled,
            "version": self.version,
            "compiled_ast": self.compiled_ast.to_dict() if self.compiled_ast else None,
            "compiled_check_ast": self.compiled_check_ast.to_dict() if self.compiled_check_ast else None,
        }


@dataclass
class AuditItemResult:
    """Judgment outcome for a single rule on a record."""

    rule_id: str
    rule_name: str
    decision: str  # "PASSED" | "FAILED" | "WARN"
    reason: str
    evidence: list[str] = field(default_factory=list)
    gate_state: str = "TRUE"
    resolved_by: str = "RIGHT_BRAIN"

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "rule_name": self.rule_name,
            "decision": self.decision,
            "reason": self.reason,
            "evidence": list(self.evidence),
            "gate_state": self.gate_state,
            "resolved_by": self.resolved_by,
        }


@dataclass
class AuditRunResult:
    """Full Dual-Brain audit trace for a single record."""

    run_id: str
    record_id: str
    domain: str
    overall_decision: str  # "PASS" | "WARN" | "FAIL"
    left_brain_pruned_rules: list[str] = field(default_factory=list)
    left_brain_passed_rules: list[str] = field(default_factory=list)
    left_brain_unknown_rules: list[str] = field(default_factory=list)
    left_brain_resolved_rules: list[str] = field(default_factory=list)
    precheck_findings: list[dict[str, Any]] = field(default_factory=list)
    item_results: list[AuditItemResult] = field(default_factory=list)
    fact_graph: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "record_id": self.record_id,
            "domain": self.domain,
            "overall_decision": self.overall_decision,
            "left_brain_pruned_rules": list(self.left_brain_pruned_rules),
            "left_brain_passed_rules": list(self.left_brain_passed_rules),
            "left_brain_unknown_rules": list(self.left_brain_unknown_rules),
            "left_brain_resolved_rules": list(self.left_brain_resolved_rules),
            "precheck_findings": list(self.precheck_findings),
            "item_results": [i.to_dict() for i in self.item_results],
            "fact_graph": self.fact_graph,
            "metrics": dict(self.metrics),
            "elapsed_ms": self.elapsed_ms,
        }


class DualBrainEngine:
    """Orchestrates FactGraph extraction, 0ms Left-Brain gating, and LLM Right-Brain audit."""

    def __init__(
        self,
        ontology: Ontology,
        llm_port: LLMPort,
        parser_port: ParserPort | None = None,
    ) -> None:
        self.ontology = ontology
        self.llm_port = llm_port
        self.parser_port = parser_port
        self.compiler = PredicateCompiler(ontology)

    def update_ontology(self, ontology: Ontology) -> None:
        self.ontology = ontology
        self.compiler = PredicateCompiler(ontology)

    def compile_rules(self, rules: list[Rule]) -> None:
        for rule in rules:
            rule.compile(self.compiler)

    def audit(self, record: dict[str, Any], rules: list[Rule]) -> AuditRunResult:
        t0 = time.perf_counter()
        record_id = str(
            record.get("record_id")
            or record.get("id")
            or record.get("order_id")
            or uuid.uuid4().hex[:8]
        )

        # 1. Extract transient FactGraph & run deterministic constraints
        extractor = FactExtractor(self.ontology)
        fact_graph: FactGraph = extractor.extract(record)
        precheck_findings = ConstraintEngine(self.ontology).run(fact_graph)

        # 2. Parse optional attachments if ParserPort is provided
        attachment_text = ""
        attachments = record.get("attachments")
        if attachments and self.parser_port is not None:
            attachment_text = self.parser_port.parse(attachments)

        # 3. Left-Brain 0ms 3-valued AST gate + L1 Symbolic-First execution
        pruned: list[str] = []
        passed: list[str] = []
        unknown: list[str] = []
        left_resolved: list[str] = []
        left_items: list[AuditItemResult] = []
        survivors: list[tuple[Rule, str]] = []
        enabled_count = 0

        for rule in rules:
            if not rule.enabled:
                continue
            enabled_count += 1
            if rule.compiled_ast is None and rule.precondition.strip():
                rule.compile(self.compiler)
            if rule.compiled_check_ast is None and rule.check.strip():
                rule.compiled_check_ast = self.compiler.compile(rule.check)

            state = evaluate_ast(rule.compiled_ast, fact_graph)
            if state is TriState.FALSE:
                pruned.append(rule.id)
            elif state is TriState.UNKNOWN:
                unknown.append(rule.id)
                survivors.append((rule, state.value))
            else:
                passed.append(rule.id)
                if rule.check.strip() and rule.compiled_check_ast is not None:
                    check_state = evaluate_ast(rule.compiled_check_ast, fact_graph)
                    if check_state is TriState.TRUE:
                        left_resolved.append(rule.id)
                        left_items.append(
                            AuditItemResult(
                                rule_id=rule.id,
                                rule_name=rule.name,
                                decision="PASSED",
                                reason=f"Left-Brain L1 symbolic check passed: {rule.check}",
                                evidence=[rule.check],
                                gate_state="TRUE",
                                resolved_by="LEFT_BRAIN_SYMBOLIC",
                            )
                        )
                        continue
                    if check_state is TriState.FALSE:
                        left_resolved.append(rule.id)
                        left_items.append(
                            AuditItemResult(
                                rule_id=rule.id,
                                rule_name=rule.name,
                                decision="FAILED" if rule.severity == "FAIL" else "WARN",
                                reason=f"Left-Brain L1 symbolic check failed: {rule.check}",
                                evidence=[rule.check],
                                gate_state="TRUE",
                                resolved_by="LEFT_BRAIN_SYMBOLIC",
                            )
                        )
                        continue
                survivors.append((rule, state.value))

        # 4. Right-Brain LLM audit on surviving rules (append L1 results afterwards)
        item_results: list[AuditItemResult] = []
        if survivors:
            raw_items = self.llm_port.audit_rules(
                record=record,
                fact_graph=fact_graph,
                rules=[r for r, _ in survivors],
                precheck_findings=precheck_findings,
                attachment_text=attachment_text,
            )
            gate_map = {r.id: st for r, st in survivors}
            for item in raw_items:
                item.gate_state = gate_map.get(item.rule_id, "TRUE")
                item.resolved_by = "RIGHT_BRAIN"
                item_results.append(item)
        item_results.extend(left_items)

        # 5. Aggregate overall decision: FAIL > WARN > PASS
        overall = "PASS"
        if any(f.get("status") == "FAILED" for f in precheck_findings):
            overall = "FAIL"
        for item in item_results:
            if item.decision == "FAILED":
                overall = "FAIL"
                break
            if item.decision == "WARN" and overall != "FAIL":
                overall = "WARN"

        llm_reduced = len(pruned) + len(left_resolved)
        metrics = {
            "total_rules": enabled_count,
            "pruned_count": len(pruned),
            "left_resolved_count": len(left_resolved),
            "right_brain_count": len(survivors),
            "llm_reduction_pct": round((llm_reduced / enabled_count) * 100.0, 1) if enabled_count else 0.0,
        }

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return AuditRunResult(
            run_id=f"run_{uuid.uuid4().hex[:10]}",
            record_id=record_id,
            domain=self.ontology.domain,
            overall_decision=overall,
            left_brain_pruned_rules=pruned,
            left_brain_passed_rules=passed,
            left_brain_unknown_rules=unknown,
            left_brain_resolved_rules=left_resolved,
            precheck_findings=precheck_findings,
            item_results=item_results,
            fact_graph=fact_graph.to_dict(),
            metrics=metrics,
            elapsed_ms=elapsed_ms,
        )
