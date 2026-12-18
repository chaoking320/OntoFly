"""Dual-Brain execution engine: 0ms 3-valued Left-Brain gate + LLM Right Brain."""

from __future__ import annotations

import asyncio
import inspect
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
    decision: str  # "PASSED" | "FAILED" | "WARN" | "NEEDS_REVIEW"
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
    overall_decision: str  # "PASS" | "WARN" | "NEEDS_REVIEW" | "FAIL"
    left_brain_pruned_rules: list[str] = field(default_factory=list)
    left_brain_passed_rules: list[str] = field(default_factory=list)
    left_brain_unknown_rules: list[str] = field(default_factory=list)
    left_brain_resolved_rules: list[str] = field(default_factory=list)
    precheck_findings: list[dict[str, Any]] = field(default_factory=list)
    item_results: list[AuditItemResult] = field(default_factory=list)
    fact_graph: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    elapsed_ms: float = 0.0
    llm_mode: str = "unknown"
    llm_degraded: bool = False
    warnings: list[str] = field(default_factory=list)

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
            "llm_mode": self.llm_mode,
            "llm_degraded": self.llm_degraded,
            "warnings": list(self.warnings),
        }


_VALID_ITEM_DECISIONS = {"PASSED", "FAILED", "WARN", "NEEDS_REVIEW"}
_VALID_UNKNOWN_POLICIES = {"ROUTE_TO_LLM", "NEEDS_REVIEW", "FAIL_CLOSED"}


class DualBrainEngine:
    """Orchestrates stateless FactGraph extraction, 0ms Left-Brain gating, and LLM Right-Brain audit."""

    def __init__(
        self,
        ontology: Ontology,
        llm_port: LLMPort,
        parser_port: ParserPort | None = None,
        unknown_policy: str = "ROUTE_TO_LLM",
    ) -> None:
        if unknown_policy not in _VALID_UNKNOWN_POLICIES:
            raise ValueError(
                f"Invalid unknown_policy '{unknown_policy}'. Must be one of {sorted(_VALID_UNKNOWN_POLICIES)}."
            )
        self.ontology = ontology
        self.llm_port = llm_port
        self.parser_port = parser_port
        self.unknown_policy = unknown_policy
        self.compiler = PredicateCompiler(ontology)

    def update_ontology(self, ontology: Ontology) -> None:
        self.ontology = ontology
        self.compiler = PredicateCompiler(ontology)

    def compile_rules(self, rules: list[Rule]) -> None:
        for rule in rules:
            rule.compile(self.compiler)

    async def aaudit(
        self,
        record: dict[str, Any],
        rules: list[Rule],
        precedents: dict[str, list[dict[str, Any]]] | None = None,
    ) -> AuditRunResult:
        """Async wrapper around stateless audit() for ASGI / FastAPI / LangGraph hosts."""
        return await asyncio.to_thread(self.audit, record, rules, precedents)

    def audit(
        self,
        record: dict[str, Any],
        rules: list[Rule],
        precedents: dict[str, list[dict[str, Any]]] | None = None,
    ) -> AuditRunResult:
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

        # 3. Left-Brain 0ms 3-valued AST gate + L1 Symbolic-First execution (stateless over rules)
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
            ast = (
                rule.compiled_ast
                if rule.compiled_ast is not None
                else (self.compiler.compile(rule.precondition) if rule.precondition.strip() else None)
            )
            check_ast = (
                rule.compiled_check_ast
                if rule.compiled_check_ast is not None
                else (self.compiler.compile(rule.check) if rule.check.strip() else None)
            )

            state = evaluate_ast(ast, fact_graph)
            if state is TriState.FALSE:
                pruned.append(rule.id)
            elif state is TriState.UNKNOWN:
                unknown.append(rule.id)
                if self.unknown_policy == "FAIL_CLOSED":
                    left_resolved.append(rule.id)
                    left_items.append(
                        AuditItemResult(
                            rule_id=rule.id,
                            rule_name=rule.name,
                            decision="FAILED",
                            reason="Left-Brain FAIL_CLOSED policy: missing or unmapped precondition field.",
                            evidence=[rule.precondition],
                            gate_state="UNKNOWN",
                            resolved_by="LEFT_BRAIN_FAIL_CLOSED",
                        )
                    )
                elif self.unknown_policy == "NEEDS_REVIEW":
                    left_resolved.append(rule.id)
                    left_items.append(
                        AuditItemResult(
                            rule_id=rule.id,
                            rule_name=rule.name,
                            decision="NEEDS_REVIEW",
                            reason="Left-Brain NEEDS_REVIEW policy: missing or unmapped precondition field.",
                            evidence=[rule.precondition],
                            gate_state="UNKNOWN",
                            resolved_by="LEFT_BRAIN_UNKNOWN",
                        )
                    )
                else:
                    survivors.append((rule, state.value))
            else:
                passed.append(rule.id)
                if rule.check.strip() and check_ast is not None:
                    check_state = evaluate_ast(check_ast, fact_graph)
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
                    if self.unknown_policy == "FAIL_CLOSED":
                        left_resolved.append(rule.id)
                        left_items.append(
                            AuditItemResult(
                                rule_id=rule.id,
                                rule_name=rule.name,
                                decision="FAILED",
                                reason=f"Left-Brain FAIL_CLOSED policy: L1 check '{rule.check}' evaluated to UNKNOWN.",
                                evidence=[rule.check],
                                gate_state="UNKNOWN",
                                resolved_by="LEFT_BRAIN_FAIL_CLOSED",
                            )
                        )
                        continue
                    if self.unknown_policy == "NEEDS_REVIEW":
                        left_resolved.append(rule.id)
                        left_items.append(
                            AuditItemResult(
                                rule_id=rule.id,
                                rule_name=rule.name,
                                decision="NEEDS_REVIEW",
                                reason=f"Left-Brain NEEDS_REVIEW policy: L1 check '{rule.check}' evaluated to UNKNOWN.",
                                evidence=[rule.check],
                                gate_state="UNKNOWN",
                                resolved_by="LEFT_BRAIN_UNKNOWN",
                            )
                        )
                        continue
                survivors.append((rule, state.value))

        # 4. Right-Brain LLM audit on surviving rules (append L1 results afterwards)
        item_results: list[AuditItemResult] = []
        warnings: list[str] = []
        if getattr(fact_graph, "unknown_enum_values", None):
            warnings.append(
                f"Unrecognized strict-enum value(s): {fact_graph.unknown_enum_values}; routed via UNKNOWN policy."
            )
        if survivors:
            audit_fn = self.llm_port.audit_rules
            kwargs: dict[str, Any] = {
                "record": record,
                "fact_graph": fact_graph,
                "rules": [r for r, _ in survivors],
                "precheck_findings": precheck_findings,
                "attachment_text": attachment_text,
            }
            try:
                sig = inspect.signature(audit_fn)
                if "precedents" in sig.parameters:
                    kwargs["precedents"] = precedents
            except (TypeError, ValueError):
                pass

            raw_items = audit_fn(**kwargs)
            survivor_map = {r.id: (r, st) for r, st in survivors}
            seen_ids: set[str] = set()
            fallback_dec = "FAILED" if self.unknown_policy == "FAIL_CLOSED" else "NEEDS_REVIEW"

            for item in raw_items:
                if item.rule_id not in survivor_map:
                    warnings.append(f"Ignored Right-Brain output for non-survivor rule '{item.rule_id}'.")
                    continue
                if item.rule_id in seen_ids:
                    continue
                seen_ids.add(item.rule_id)

                dec = str(item.decision or "").upper().strip()
                if dec not in _VALID_ITEM_DECISIONS:
                    warnings.append(
                        f"Invalid Right-Brain decision '{item.decision}' for rule '{item.rule_id}'; "
                        f"reconciled as {fallback_dec}."
                    )
                    item.decision = fallback_dec
                    item.reason = f"{item.reason} [Invalid decision '{dec}' reconciled as {fallback_dec}]".strip()
                else:
                    item.decision = dec

                item.gate_state = survivor_map[item.rule_id][1]
                item.resolved_by = "RIGHT_BRAIN"
                item_results.append(item)

            for r_id, (rule, st) in survivor_map.items():
                if r_id in seen_ids:
                    continue
                warnings.append(f"Right-Brain omitted survivor rule '{r_id}'; reconciled as {fallback_dec}.")
                item_results.append(
                    AuditItemResult(
                        rule_id=rule.id,
                        rule_name=rule.name,
                        decision=fallback_dec,
                        reason=(
                            f"Right-Brain omitted rule '{rule.id}'; reconciled as {fallback_dec} "
                            "(fail-safe: never silently PASS)."
                        ),
                        evidence=["right_brain_missing_item"],
                        gate_state=st,
                        resolved_by="RIGHT_BRAIN_MISSING_RECONCILED",
                    )
                )
        item_results.extend(left_items)

        llm_mode = str(getattr(self.llm_port, "llm_mode", "custom"))
        llm_degraded = bool(getattr(self.llm_port, "last_degraded", False))
        last_err = str(getattr(self.llm_port, "last_error", "") or "")
        if llm_degraded and last_err:
            warnings.append(f"LLM degraded: {last_err}")

        # 5. Aggregate overall decision: FAIL > NEEDS_REVIEW > WARN > PASS
        overall = "PASS"
        if any(f.get("status") == "FAILED" for f in precheck_findings):
            overall = "FAIL"
        for item in item_results:
            if item.decision == "FAILED":
                overall = "FAIL"
                break
            if item.decision == "NEEDS_REVIEW" and overall not in {"FAIL"}:
                overall = "NEEDS_REVIEW"
            elif item.decision == "WARN" and overall not in {"FAIL", "NEEDS_REVIEW"}:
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
            llm_mode=llm_mode,
            llm_degraded=llm_degraded,
            warnings=warnings,
        )
