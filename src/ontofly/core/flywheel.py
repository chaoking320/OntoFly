"""Ground-Truth Flywheel: diffing, rule diagnosis/mining, backtesting, and adoption."""

from __future__ import annotations

from datetime import datetime, timezone
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .ast_engine import PredicateCompiler, TriState, collect_leaves, evaluate_ast
from .binding import BindingIndex
from .fact_graph import FactExtractor, FactGraph
from .ontology import Ontology

if TYPE_CHECKING:
    from ..ports.interfaces import LLMPort, StoragePort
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
class Precedent:
    """L4 Precedent Memory: human-overridden case stored using non-identifier features."""

    precedent_id: str
    domain: str
    rule_id: str | None
    record_id: str
    ai_decision: str
    truth_decision: str
    reason: str
    features: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "precedent_id": self.precedent_id,
            "domain": self.domain,
            "rule_id": self.rule_id,
            "record_id": self.record_id,
            "ai_decision": self.ai_decision,
            "truth_decision": self.truth_decision,
            "reason": self.reason,
            "features": dict(self.features),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Precedent:
        return cls(
            precedent_id=data["precedent_id"],
            domain=data["domain"],
            rule_id=data.get("rule_id"),
            record_id=data.get("record_id", ""),
            ai_decision=data.get("ai_decision", ""),
            truth_decision=data.get("truth_decision", ""),
            reason=data.get("reason", ""),
            features=dict(data.get("features", {})),
            created_at=data.get("created_at", ""),
        )


def extract_non_identifier_features(
    ontology: Ontology,
    fact_graph_entities: dict[str, Any],
) -> dict[str, Any]:
    """Extract only dimension & metric features from FactGraph, excluding identifier & text fields."""
    features: dict[str, Any] = {}
    for ent_name, ent_val in fact_graph_entities.items():
        ent_def = ontology.entities.get(ent_name)
        if not ent_def:
            continue
        rows = ent_val if isinstance(ent_val, list) else ([ent_val] if isinstance(ent_val, dict) else [])
        if not rows:
            continue
        sample = rows[0]
        for prop_name, prop_def in ent_def.properties.items():
            if prop_def.effective_role() in {"identifier", "text"}:
                continue
            if prop_name in sample and sample[prop_name] is not None:
                features[f"{ent_name}.{prop_name}"] = sample[prop_name]
    return features


@dataclass
class RuleProposal:
    """Candidate rule fix, new rule draft, alias patch, or L2->L1 distillation produced by the flywheel."""

    proposal_id: str
    kind: str  # "RULE_FIX" | "NEW_RULE_DRAFT" | "ALIAS_SUGGESTION" | "DISTILL_TO_SYMBOLIC"
    diff_tag: str  # "MATCH" | "FALSE_NEGATIVE_MISSED" | "FALSE_POSITIVE_STRICT" | "DISTILLATION_READY"
    target_rule_id: str | None
    summary: str
    suggested_rule: dict[str, Any]
    status: str = "PENDING"  # "PENDING" | "BACKTESTED" | "ADOPTED" | "REJECTED"
    backtest_report: dict[str, Any] = field(default_factory=dict)
    mode: str = "LLM_MINED"
    confidence: float = 0.0
    support: int = 1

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
            "mode": self.mode,
            "confidence": self.confidence,
            "support": self.support,
        }


def compute_diff_tag(ai_decision: str, truth_decision: str) -> str:
    """Classify discrepancy between AI decision and ground-truth verdict."""
    ai_norm = ai_decision.upper()
    truth_norm = truth_decision.upper()
    if ai_norm == truth_norm:
        return "MATCH"
    if ai_norm in {"PASS", "WARN", "NEEDS_REVIEW"} and truth_norm == "FAIL":
        return "FALSE_NEGATIVE_MISSED"
    if ai_norm == "FAIL" and truth_norm == "PASS":
        return "FALSE_POSITIVE_STRICT"
    if ai_norm == "NEEDS_REVIEW" and truth_norm == "PASS":
        return "REVIEW_RESOLVED_PASS"
    return "DIFF_OTHER"


class FlywheelLoop:
    """4-Layer Knowledge Flywheel: L1 Alias -> L2 Contrastive Mining -> L3 L2->L1 Distillation -> L4 Precedents."""

    def __init__(
        self,
        ontology: Ontology,
        llm_port: LLMPort,
        storage_port: StoragePort | None = None,
    ) -> None:
        self.ontology = ontology
        self.llm_port = llm_port
        self.storage_port = storage_port
        self.precedents: list[Precedent] = []
        if storage_port is not None and hasattr(storage_port, "list_precedents"):
            try:
                self.precedents = list(storage_port.list_precedents(ontology.domain))
            except Exception:
                self.precedents = []

    def retrieve_precedents(
        self,
        fact_graph: FactGraph,
        rule_id: str | None = None,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Retrieve top-K L4 precedents ranked by rule match + non-identifier feature overlap."""
        cur_features = extract_non_identifier_features(self.ontology, fact_graph.entities)
        scored: list[tuple[int, Precedent]] = []
        for p in self.precedents:
            if rule_id is not None and p.rule_id not in {rule_id, None}:
                continue
            score = 2 if (rule_id is not None and p.rule_id == rule_id) else 0
            for k, v in p.features.items():
                if k in cur_features and cur_features[k] == v:
                    score += 1
            scored.append((score, p))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [p.to_dict() for _, p in scored[:top_k]]

    def record_feedback(
        self,
        audit_run: AuditRunResult,
        feedback: GroundTruthFeedback,
        existing_rules: list[Rule],
    ) -> RuleProposal | None:
        diff_tag = compute_diff_tag(audit_run.overall_decision, feedback.truth_decision)
        if diff_tag == "MATCH":
            return None

        # L4: Always record human-override precedent with non-identifier features
        features = extract_non_identifier_features(
            self.ontology, (audit_run.fact_graph or {}).get("entities", {})
        )
        failed_or_review = next(
            (it.rule_id for it in audit_run.item_results if it.decision in {"FAILED", "NEEDS_REVIEW", "WARN"}),
            None,
        )
        precedent = Precedent(
            precedent_id=f"prec_{uuid.uuid4().hex[:8]}",
            domain=self.ontology.domain,
            rule_id=failed_or_review,
            record_id=feedback.record_id,
            ai_decision=audit_run.overall_decision,
            truth_decision=feedback.truth_decision,
            reason=feedback.reason,
            features=features,
        )
        self.precedents.append(precedent)
        if self.storage_port is not None and hasattr(self.storage_port, "save_precedent"):
            self.storage_port.save_precedent(self.ontology.domain, precedent)

        if diff_tag == "REVIEW_RESOLVED_PASS":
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
            mode=str(proposal_dict.get("mode", "LLM_MINED")),
            confidence=float(proposal_dict.get("confidence", 0.7)),
            support=int(proposal_dict.get("support", 1)),
        )

    def _has_identifier_leaf(self, ast: Any) -> bool:
        for leaf in collect_leaves(ast):
            refs: list[tuple[str | None, str | None]] = [(leaf.entity, leaf.prop)]
            for _, ref_ent, ref_prop, _ in getattr(leaf, "extra_refs", []) or []:
                refs.append((ref_ent, ref_prop))
            for ent_name, prop_name in refs:
                if ent_name and prop_name:
                    ent = self.ontology.entities.get(ent_name)
                    prop = ent.properties.get(prop_name) if ent else None
                    if prop and prop.effective_role() == "identifier":
                        return True
        return False

    def evolve_batch(
        self,
        audit_runs: list[AuditRunResult],
        feedbacks: list[GroundTruthFeedback],
        existing_rules: list[Rule],
        historical_records: list[dict[str, Any]],
        labeled_truths: dict[str, str] | None = None,
        min_support: int = 2,
    ) -> list[RuleProposal]:
        """L2 Contrastive Batch Mining: discover generalizable rules across multiple missed cases vs PASS cases."""
        run_map = {r.run_id: r for r in audit_runs}
        missed_runs: list[tuple[AuditRunResult, GroundTruthFeedback]] = []
        for fb in feedbacks:
            run = run_map.get(fb.run_id)
            if run and compute_diff_tag(run.overall_decision, fb.truth_decision) == "FALSE_NEGATIVE_MISSED":
                missed_runs.append((run, fb))
        if len(missed_runs) < min_support:
            return []

        extractor = FactExtractor(self.ontology)
        neg_features = [
            extract_non_identifier_features(self.ontology, (r.fact_graph or {}).get("entities", {}))
            for r, _ in missed_runs
        ]
        pos_features: list[dict[str, Any]] = []
        truth_map = labeled_truths or {}
        for rec in historical_records:
            rec_id = str(rec.get("record_id") or rec.get("id") or rec.get("order_id") or "")
            if truth_map.get(rec_id, "").upper() == "PASS":
                fg = extractor.extract(rec)
                pos_features.append(extract_non_identifier_features(self.ontology, fg.entities))

        # Candidate single-feature clauses (dimension == val or metric > threshold)
        candidates: list[tuple[str, int]] = []
        all_keys = {k for feat in neg_features for k in feat}
        for key in sorted(all_keys):
            ent_name, prop_name = key.split(".", 1)
            prop_def = self.ontology.entities[ent_name].properties[prop_name]
            alias = prop_def.aliases[0] if prop_def.aliases else prop_name
            neg_vals = [f[key] for f in neg_features if key in f]
            pos_vals = [f[key] for f in pos_features if key in f]
            if prop_def.effective_role() == "dimension":
                for val in {v for v in neg_vals if isinstance(v, (str, bool))}:
                    neg_hits = sum(1 for v in neg_vals if v == val)
                    pos_hits = sum(1 for v in pos_vals if v == val)
                    if neg_hits >= min_support and pos_hits == 0:
                        val_str = "true" if val is True else ("false" if val is False else str(val))
                        candidates.append((f"{alias} = {val_str}", neg_hits))
            elif prop_def.effective_role() == "metric":
                nums_neg = [float(v) for v in neg_vals if isinstance(v, (int, float))]
                nums_pos = [float(v) for v in pos_vals if isinstance(v, (int, float))]
                if len(nums_neg) >= min_support and nums_pos:
                    min_neg = min(nums_neg)
                    max_pos = max(nums_pos)
                    if min_neg > max_pos:
                        thresh = round((min_neg + max_pos) / 2.0, 2)
                        candidates.append((f"{alias} > {thresh}", len(nums_neg)))

        proposals: list[RuleProposal] = []
        hints = "; ".join(sorted({fb.missed_rule_hint or fb.reason for _, fb in missed_runs if (fb.missed_rule_hint or fb.reason)}))
        for clause, sup in candidates:
            prop = RuleProposal(
                proposal_id=f"prop_{uuid.uuid4().hex[:8]}",
                kind="NEW_RULE_DRAFT",
                diff_tag="FALSE_NEGATIVE_MISSED",
                target_rule_id=None,
                summary=f"Contrastive batch mining ({sup} missed cases): {clause}",
                suggested_rule={
                    "name": f"Batch Guard: {clause[:28]}",
                    "precondition": clause,
                    "body": f"Enforce check from batch ground-truth mining: {hints}",
                    "severity": "FAIL",
                },
                mode="CONTRASTIVE_MINED",
                confidence=round(sup / len(missed_runs), 2),
                support=sup,
            )
            bt = self.backtest_proposal(prop, historical_records, labeled_truths=labeled_truths)
            if not bt.get("overfitting_warning"):
                proposals.append(prop)

        proposals.sort(
            key=lambda p: (
                p.backtest_report.get("potential_regressions", 0) == 0,
                p.backtest_report.get("precision", 0.0),
                p.support,
            ),
            reverse=True,
        )
        return proposals

    def propose_distillation(
        self,
        rule: Rule,
        labeled_samples: list[tuple[dict[str, Any], str]],
        min_samples: int = 4,
        min_agreement: float = 0.95,
    ) -> RuleProposal | None:
        """L3 Semantic-to-Symbolic Distillation: compile an L2 LLM rule into a 0ms L1 check expression."""
        if rule.check.strip():
            return None

        compiler = PredicateCompiler(self.ontology)
        extractor = FactExtractor(self.ontology)
        pre_ast = compiler.compile(rule.precondition)

        triggered: list[tuple[FactGraph, str]] = []
        for rec, truth in labeled_samples:
            fg = extractor.extract(rec)
            if evaluate_ast(pre_ast, fg) is TriState.TRUE:
                triggered.append((fg, truth.upper()))

        if len(triggered) < min_samples:
            return None

        # Build candidate check expressions over non-identifier scalar & collection-aggregate properties
        candidate_exprs: list[str] = []
        scalar_props: list[tuple[str, str, Any]] = []
        for ent_name, ent_def in self.ontology.entities.items():
            if ent_def.is_collection:
                for prop_name, prop_def in ent_def.properties.items():
                    if prop_def.effective_role() == "metric":
                        max_vals = sorted(
                            {
                                max(float(v) for v in fg.get_values(ent_name, prop_name))
                                for fg, _ in triggered
                                if fg.get_values(ent_name, prop_name)
                            }
                        )
                        for i in range(len(max_vals) - 1):
                            mid = round((max_vals[i] + max_vals[i + 1]) / 2.0, 2)
                            candidate_exprs.append(f"MAX({ent_name}.{prop_name}) <= {mid}")
                        sum_vals = sorted(
                            {
                                sum(float(v) for v in fg.get_values(ent_name, prop_name))
                                for fg, _ in triggered
                                if fg.get_values(ent_name, prop_name)
                            }
                        )
                        for i in range(len(sum_vals) - 1):
                            mid = round((sum_vals[i] + sum_vals[i + 1]) / 2.0, 2)
                            candidate_exprs.append(f"SUM({ent_name}.{prop_name}) <= {mid}")
                continue
            for prop_name, prop_def in ent_def.properties.items():
                if prop_def.effective_role() in {"identifier", "text"}:
                    continue
                scalar_props.append((ent_name, prop_name, prop_def))
                alias = prop_def.aliases[0] if prop_def.aliases else prop_name
                if prop_def.type == "boolean":
                    candidate_exprs.append(f"{alias} = true")
                    candidate_exprs.append(f"{alias} = false")
                elif prop_def.effective_role() == "dimension":
                    vals = {
                        v
                        for fg, _ in triggered
                        for v in fg.get_values(ent_name, prop_name)
                        if isinstance(v, str)
                    }
                    for v in sorted(vals):
                        candidate_exprs.append(f"{alias} = {v}")
                        candidate_exprs.append(f"{alias} != {v}")
                elif prop_def.effective_role() == "metric":
                    nums = sorted(
                        {
                            float(v)
                            for fg, _ in triggered
                            for v in fg.get_values(ent_name, prop_name)
                            if isinstance(v, (int, float))
                        }
                    )
                    for i in range(len(nums) - 1):
                        mid = round((nums[i] + nums[i + 1]) / 2.0, 2)
                        candidate_exprs.append(f"{alias} <= {mid}")
                        candidate_exprs.append(f"{alias} >= {mid}")

        # Same-type field-to-field candidates (e.g. shipping_city == reg_city)
        for i in range(len(scalar_props)):
            for j in range(i + 1, len(scalar_props)):
                _, _, p1 = scalar_props[i]
                _, _, p2 = scalar_props[j]
                if p1.type == p2.type:
                    a1 = p1.aliases[0] if p1.aliases else p1.name
                    a2 = p2.aliases[0] if p2.aliases else p2.name
                    candidate_exprs.append(f"{a1} = {a2}")
                    candidate_exprs.append(f"{a1} != {a2}")

        best: tuple[float, int, str] | None = None
        for expr in candidate_exprs:
            ast = compiler.compile(expr)
            if ast is None:
                continue
            agree = 0
            regressions = 0
            resolved = 0
            for fg, truth in triggered:
                st = evaluate_ast(ast, fg)
                if st is TriState.UNKNOWN:
                    continue
                resolved += 1
                pred = "PASS" if st is TriState.TRUE else "FAIL"
                if pred == truth:
                    agree += 1
                elif truth == "PASS" and pred == "FAIL":
                    regressions += 1
            if resolved != len(triggered) or regressions > 0:
                continue
            agreement = agree / len(triggered)
            if agreement >= min_agreement:
                if best is None or agreement > best[0]:
                    best = (agreement, len(triggered), expr)

        if best is None:
            return None

        agreement, sample_cnt, best_expr = best
        return RuleProposal(
            proposal_id=f"prop_{uuid.uuid4().hex[:8]}",
            kind="DISTILL_TO_SYMBOLIC",
            diff_tag="DISTILLATION_READY",
            target_rule_id=rule.id,
            summary=f"Distilled L2 semantic rule '{rule.name}' into 0ms L1 check: {best_expr} ({agreement * 100:.1f}% agreement)",
            suggested_rule={
                "check": best_expr,
                "agreement": round(agreement, 4),
                "sample_count": sample_cnt,
            },
            status="BACKTESTED",
            backtest_report={
                "total_historical": sample_cnt,
                "agreement": round(agreement, 4),
                "potential_regressions": 0,
                "safe_to_adopt": True,
            },
            mode="DISTILLED",
            confidence=round(agreement, 4),
            support=sample_cnt,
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
        total_fail_labels = sum(1 for v in (labeled_truths or {}).values() if v.upper() == "FAIL")
        precision = round(target_hits / matched_records, 3) if (matched_records and labeled_truths) else (1.0 if matched_records else 0.0)
        recall = round(target_hits / total_fail_labels, 3) if total_fail_labels else 0.0
        has_id_leaf = self._has_identifier_leaf(ast)
        overfitting_warning = has_id_leaf or (matched_records == 1 and total > 2)

        report: dict[str, Any] = {
            "total_historical": total,
            "matched_count": matched_records,
            "unknown_count": unknown_records,
            "pruned_count": pruned_records,
            "unmapped_phrases": unmapped,
            "all_mapped": len(unmapped) == 0,
            "potential_regressions": potential_regressions,
            "target_hits": target_hits,
            "precision": precision,
            "recall": recall,
            "overfitting_warning": overfitting_warning,
            "safe_to_adopt": len(unmapped) == 0 and total > 0 and potential_regressions == 0 and not has_id_leaf,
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
        require_backtest: bool = False,
    ) -> list[Rule]:
        """Apply an approved proposal to the active rule list."""
        from .dual_brain import Rule

        if require_backtest and not (proposal.backtest_report and proposal.backtest_report.get("safe_to_adopt")):
            raise ValueError("Proposal must pass backtest with safe_to_adopt=True before adoption.")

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
