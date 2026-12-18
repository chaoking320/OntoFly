"""Zero-dependency HTTP server for the built-in OntoFly Studio UI."""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import re
import threading
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ..adapters.standalone import (
    DemoMockLLMAdapter,
    OpenAICompatLLMAdapter,
    PlainTextParserAdapter,
    SQLiteStorageAdapter,
    SymbolicOnlyLLMAdapter,
)
from ..core.ast_engine import PredicateCompiler, collect_leaves
from ..core.binding import BindingIndex
from ..core.dual_brain import AuditItemResult, AuditRunResult, DualBrainEngine, Rule
from ..core.fact_graph import FactExtractor
from ..core.flywheel import FlywheelLoop, GroundTruthFeedback, RuleProposal, compute_diff_tag
from ..core.ontology import ConstraintDef, EntityDef, Ontology, PropertyDef, RelationDef
from ..core.pack import load_domain_pack
from ..demos import get_ecommerce_demo, get_expense_demo, get_workorder_demo

_HTML_PATH = Path(__file__).parent / "index.html"
_COMMUNITY_QR_PATH = Path(__file__).parent / "assets" / "community-qr.png"
_FAVICON_SVG = (
    b"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 128 128'>"
    b"<rect x='4' y='4' width='120' height='120' rx='28' fill='#060913' stroke='#38bdf8' stroke-width='3'/>"
    b"<path d='M32 28 A46 46 0 0 1 104 46' fill='none' stroke='#38bdf8' stroke-width='6' stroke-linecap='round'/>"
    b"<path d='M106 80 A46 46 0 0 1 36 100' fill='none' stroke='#10b981' stroke-width='6' stroke-linecap='round'/>"
    b"<path d='M64 38 L88 80 L40 80 Z' fill='none' stroke='#818cf8' stroke-width='4'/>"
    b"<circle cx='64' cy='38' r='9' fill='#38bdf8'/>"
    b"<circle cx='88' cy='80' r='9' fill='#818cf8'/>"
    b"<circle cx='40' cy='80' r='9' fill='#10b981'/></svg>"
)
_DEFAULT_AGENT_PACK = Path(__file__).resolve().parents[3] / "examples" / "agent_guardrail_pack.json"
MAX_BODY_BYTES = 1_048_576  # 1 MiB request cap
MAX_HISTORY = 200
_STUDIO_LOGGER = logging.getLogger("ontofly.studio")
_METADATA_HOSTS = {"169.254.169.254", "metadata.google.internal", "metadata.goog"}


def _audit_run_from_dict(d: dict[str, Any]) -> AuditRunResult:
    """Rehydrate a persisted AuditRunResult from SQLite JSON."""
    items = [
        AuditItemResult(
            rule_id=str(it.get("rule_id", "")),
            rule_name=str(it.get("rule_name", "")),
            decision=str(it.get("decision", "NEEDS_REVIEW")),
            reason=str(it.get("reason", "")),
            evidence=list(it.get("evidence", [])),
            gate_state=str(it.get("gate_state", "TRUE")),
            resolved_by=str(it.get("resolved_by", "RIGHT_BRAIN")),
        )
        for it in d.get("item_results", [])
        if isinstance(it, dict)
    ]
    return AuditRunResult(
        run_id=str(d.get("run_id", "")),
        record_id=str(d.get("record_id", "")),
        domain=str(d.get("domain", "")),
        overall_decision=str(d.get("overall_decision", "PASS")),
        precheck_findings=list(d.get("precheck_findings", [])),
        left_brain_pruned_rules=list(d.get("left_brain_pruned_rules", [])),
        left_brain_resolved_rules=list(d.get("left_brain_resolved_rules", [])),
        left_brain_passed_rules=list(d.get("left_brain_passed_rules", [])),
        left_brain_unknown_rules=list(d.get("left_brain_unknown_rules", [])),
        item_results=items,
        metrics=dict(d.get("metrics", {})),
        elapsed_ms=float(d.get("elapsed_ms", 0.0)),
        fact_graph=dict(d.get("fact_graph", {})),
        llm_mode=str(d.get("llm_mode", "unknown")),
        llm_degraded=bool(d.get("llm_degraded", False)),
        warnings=list(d.get("warnings", [])),
    )


class _PayloadTooLargeError(Exception):
    """Raised when an HTTP request exceeds MAX_BODY_BYTES."""


def _validate_llm_base_url(url: str) -> str:
    """Validate LLM Base URL against SSRF to cloud metadata / link-local / non-HTTP schemes."""
    parsed = urlparse((url or "").strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Invalid LLM base_url: only http/https URLs with a valid hostname are allowed.")
    host = parsed.hostname.lower().strip(".")
    if host in _METADATA_HOSTS:
        raise ValueError("Blocked LLM base_url host: cloud metadata endpoints are not allowed.")
    try:
        ip_obj = ipaddress.ip_address(host)
        if ip_obj.is_link_local or ip_obj.is_multicast or ip_obj.is_unspecified:
            raise ValueError("Blocked LLM base_url IP: link-local or unspecified addresses are not allowed.")
    except ValueError as exc:
        if "Blocked LLM base_url" in str(exc):
            raise
    return url.strip().rstrip("/")


class StudioState:
    """Thread-safe in-memory + SQLite state backing the Studio UI."""

    def __init__(
        self,
        initial_domain: str = "expense",
        db_path: str = ":memory:",
        pack_path: str | None = None,
        public_demo: bool | None = None,
    ) -> None:
        self._lock = threading.Lock()
        if public_demo is None:
            self.public_demo = os.getenv("ONTOFLY_PUBLIC_DEMO", "").strip().lower() in {"1", "true", "yes"}
        else:
            self.public_demo = bool(public_demo)
        self.storage = SQLiteStorageAdapter(db_path)
        openai_adapter = OpenAICompatLLMAdapter()
        self._openai_api_key = openai_adapter.api_key
        self.llm_mode = "openai_compat" if openai_adapter.api_key else "demo_stub"
        self.llm: Any = openai_adapter if openai_adapter.api_key else DemoMockLLMAdapter()
        self.llm_config: dict[str, Any] = {
            "mode": self.llm_mode,
            "model": openai_adapter.model,
            "base_url": openai_adapter.base_url,
            "api_key_configured": bool(openai_adapter.api_key),
        }
        self.parser = PlainTextParserAdapter()
        self.domains: dict[str, dict[str, Any]] = {}
        self.runs: dict[str, list[AuditRunResult]] = {}
        self.proposals: dict[str, list[RuleProposal]] = {}
        self.feedbacks: dict[str, list[GroundTruthFeedback]] = {}

        self._pack_path = pack_path
        custom_domain = self._load_all_domains()
        if custom_domain:
            initial_domain = custom_domain
        self.current_domain = initial_domain if initial_domain in self.domains else "expense"

    def _load_all_domains(self, load_existing: bool = True) -> str | None:
        self.domains.clear()
        self.runs.clear()
        self.proposals.clear()
        self.feedbacks.clear()
        self._register_domain_data(get_expense_demo(), load_existing=load_existing)
        self._register_domain_data(get_workorder_demo(), load_existing=load_existing)
        self._register_domain_data(get_ecommerce_demo(), load_existing=load_existing)
        if _DEFAULT_AGENT_PACK.exists():
            self._register_domain_data(load_domain_pack(_DEFAULT_AGENT_PACK), load_existing=load_existing)
        if self._pack_path:
            custom_data = load_domain_pack(self._pack_path)
            self._register_domain_data(custom_data, load_existing=load_existing)
            return str(custom_data["domain"])
        return None

    def _register_domain_data(self, demo: dict[str, Any], load_existing: bool = True) -> None:
        onto = demo["ontology"]
        name = onto.domain
        rules: list[Rule] = demo["rules"]
        saved_onto = self.storage.load_ontology(name) if load_existing else None
        if saved_onto is not None:
            onto = saved_onto
            saved_rules = self.storage.load_rules(name)
            if saved_rules:
                rules = saved_rules
            restored_proposals = self.storage.list_proposals(name)
            restored_runs = [_audit_run_from_dict(r) for r in reversed(self.storage.list_audit_runs(name))]
        else:
            self.storage.save_ontology(onto)
            self.storage.save_rules(name, rules)
            restored_proposals = []
            restored_runs = []

        engine = DualBrainEngine(onto, self.llm, self.parser)
        engine.compile_rules(rules)
        bindings = BindingIndex(rules)
        self.domains[name] = {
            "ontology": onto,
            "rules": rules,
            "records": demo.get("records", []),
            "labeled_truths": demo.get("labeled_truths", {}),
            "distillation_samples": demo.get("distillation_samples", []),
            "engine": engine,
            "flywheel": FlywheelLoop(onto, self.llm, storage_port=self.storage),
            "bindings": bindings,
        }
        self.runs[name] = restored_runs[-MAX_HISTORY:]
        self.proposals[name] = restored_proposals[-MAX_HISTORY:]
        self.feedbacks[name] = []

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            d = self.domains[self.current_domain]
            d["bindings"].rebuild(d["rules"])
            cov = d["bindings"].coverage_report()
            props = self.proposals[self.current_domain]
            return {
                "current_domain": self.current_domain,
                "available_domains": list(self.domains.keys()),
                "public_demo": self.public_demo,
                "llm_mode": self.llm_mode,
                "llm_config": dict(self.llm_config),
                "ontology": d["ontology"].to_dict(),
                "ontology_versions": self.storage.list_ontology_versions(self.current_domain),
                "coverage": cov,
                "rules": [r.to_dict() for r in d["rules"]],
                "sample_records": d["records"],
                "runs": [r.to_dict() for r in self.runs[self.current_domain][-10:]],
                "proposals": [p.to_dict() for p in props],
                "precedents": [p.to_dict() for p in d["flywheel"].precedents[-20:]],
                "feedback_count": len(self.feedbacks[self.current_domain]),
                "flywheel_stats": {
                    "l1_unmapped": cov["unmapped_count"],
                    "l2_proposals": sum(1 for p in props if p.kind in {"NEW_RULE_DRAFT", "RULE_FIX"}),
                    "l3_distilled": sum(1 for p in props if p.kind == "DISTILL_TO_SYMBOLIC"),
                    "l4_precedents": len(d["flywheel"].precedents),
                },
            }

    def configure_llm(
        self,
        mode: str,
        api_key: str = "",
        base_url: str = "",
        model: str = "",
    ) -> dict[str, Any]:
        """Hot-swap the active LLMPort mode in memory (never exposes raw API keys)."""
        with self._lock:
            norm = (mode or "").strip().lower()
            if norm not in {"demo_stub", "symbolic_only", "openai_compat"}:
                raise ValueError(f"Unsupported LLM mode '{mode}'. Use demo_stub, symbolic_only, or openai_compat.")

            if norm == "demo_stub":
                self.llm = DemoMockLLMAdapter()
                self.llm_mode = "demo_stub"
                self.llm_config = {
                    "mode": "demo_stub",
                    "model": self.llm_config.get("model", "gpt-4o-mini"),
                    "base_url": self.llm_config.get("base_url", "https://api.openai.com/v1"),
                    "api_key_configured": bool(self._openai_api_key),
                }
            elif norm == "symbolic_only":
                self.llm = SymbolicOnlyLLMAdapter()
                self.llm_mode = "symbolic_only"
                self.llm_config = {
                    "mode": "symbolic_only",
                    "model": self.llm_config.get("model", "gpt-4o-mini"),
                    "base_url": self.llm_config.get("base_url", "https://api.openai.com/v1"),
                    "api_key_configured": bool(self._openai_api_key),
                }
            else:
                if self.public_demo:
                    raise PermissionError(
                        "Custom remote LLM endpoints are disabled on the shared public demo to prevent SSRF. "
                        "Run `ontofly serve` locally to connect your own API key."
                    )
                effective_key = api_key.strip() or self._openai_api_key
                if not effective_key:
                    raise ValueError("API key is required for openai_compat mode.")
                effective_base = _validate_llm_base_url(
                    base_url.strip() or self.llm_config.get("base_url", "https://api.openai.com/v1")
                )
                self._openai_api_key = effective_key
                effective_model = model.strip() or self.llm_config.get("model", "gpt-4o-mini")
                self.llm = OpenAICompatLLMAdapter(
                    api_key=effective_key,
                    base_url=effective_base,
                    model=effective_model,
                )
                self.llm_mode = "openai_compat"
                self.llm_config = {
                    "mode": "openai_compat",
                    "model": effective_model,
                    "base_url": effective_base,
                    "api_key_configured": True,
                }

            for dom_data in self.domains.values():
                dom_data["engine"].llm_port = self.llm
                dom_data["flywheel"].llm_port = self.llm
        return self.get_snapshot()

    def switch_domain(self, domain: str) -> dict[str, Any]:
        with self._lock:
            if domain not in self.domains:
                raise ValueError(f"Unknown domain: {domain}")
            self.current_domain = domain
        return self.get_snapshot()

    def reset(self) -> dict[str, Any]:
        """Reset all demo domains, persisted storage, runs, and proposals back to initial state."""
        with self._lock:
            self.storage.clear_domain()
            self._load_all_domains(load_existing=False)
            if self.current_domain not in self.domains:
                self.current_domain = "expense"
        return self.get_snapshot()

    def _sync_ontology_change(self, d: dict[str, Any]) -> None:
        onto = d["ontology"]
        self.storage.save_ontology(onto)
        d["engine"].update_ontology(onto)
        d["engine"].compile_rules(d["rules"])
        d["bindings"].rebuild(d["rules"])

    def add_alias(self, entity: str, prop: str, alias: str, value_alias: tuple[str, str] | None = None) -> dict[str, Any]:
        with self._lock:
            d = self.domains[self.current_domain]
            d["ontology"].add_alias(entity, prop, alias, value_alias=value_alias)
            self._sync_ontology_change(d)
        return self.get_snapshot()

    def delete_alias(self, entity: str, prop: str, alias: str) -> dict[str, Any]:
        with self._lock:
            d = self.domains[self.current_domain]
            d["ontology"].delete_alias(entity, prop, alias)
            self._sync_ontology_change(d)
        return self.get_snapshot()

    def delete_value_alias(self, entity: str, prop: str, alias_key: str) -> dict[str, Any]:
        with self._lock:
            d = self.domains[self.current_domain]
            d["ontology"].delete_value_alias(entity, prop, alias_key)
            self._sync_ontology_change(d)
        return self.get_snapshot()

    def add_property(
        self,
        entity: str,
        prop_name: str,
        prop_type: str = "string",
        aliases: list[str] | None = None,
        role: str = "",
        required: bool = False,
        value_aliases: dict[str, str] | None = None,
        strict_values: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            d = self.domains[self.current_domain]
            onto = d["ontology"]
            cleaned_name = prop_name.strip()
            if not cleaned_name:
                raise ValueError("Property name cannot be empty.")
            ent = onto.entities.get(entity)
            existing_prop = ent.properties.get(cleaned_name) if ent else None
            merged_aliases = [a.strip() for a in (aliases or []) if str(a).strip()]
            if not merged_aliases and existing_prop is not None:
                merged_aliases = list(existing_prop.aliases)
            if value_aliases is not None:
                merged_val_aliases = {
                    str(k).strip(): str(v).strip()
                    for k, v in value_aliases.items()
                    if str(k).strip() and str(v).strip()
                }
            elif existing_prop is not None:
                merged_val_aliases = dict(existing_prop.value_aliases)
            else:
                merged_val_aliases = {}
            resolved_strict = (
                bool(strict_values)
                if strict_values is not None
                else (existing_prop.strict_values if existing_prop else False)
            )
            onto.add_property(
                entity,
                PropertyDef(
                    name=cleaned_name,
                    type=prop_type,
                    aliases=merged_aliases,
                    value_aliases=merged_val_aliases,
                    source_keys=list(existing_prop.source_keys) if existing_prop else [cleaned_name],
                    required=bool(required),
                    role=role.strip(),
                    strict_values=resolved_strict,
                ),
            )
            self._sync_ontology_change(d)
        return self.get_snapshot()

    def delete_property(self, entity: str, prop_name: str) -> dict[str, Any]:
        with self._lock:
            d = self.domains[self.current_domain]
            d["ontology"].delete_property(entity, prop_name)
            self._sync_ontology_change(d)
        return self.get_snapshot()

    def upsert_entity(
        self,
        name: str,
        aliases: list[str] | None = None,
        is_collection: bool = False,
        source_keys: list[str] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            d = self.domains[self.current_domain]
            cleaned = name.strip()
            if not cleaned:
                raise ValueError("Entity name cannot be empty.")
            clean_aliases = [a.strip() for a in (aliases or []) if str(a).strip()]
            clean_sk = [s.strip() for s in (source_keys or []) if str(s).strip()] or [cleaned.lower()]
            d["ontology"].upsert_entity(
                EntityDef(
                    name=cleaned,
                    aliases=clean_aliases,
                    is_collection=bool(is_collection),
                    source_keys=clean_sk,
                )
            )
            self._sync_ontology_change(d)
        return self.get_snapshot()

    def delete_entity(self, name: str) -> dict[str, Any]:
        with self._lock:
            d = self.domains[self.current_domain]
            d["ontology"].delete_entity(name)
            self._sync_ontology_change(d)
        return self.get_snapshot()

    def add_relation(
        self,
        name: str,
        source_entity: str,
        target_entity: str,
        description: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            d = self.domains[self.current_domain]
            d["ontology"].add_relation(
                RelationDef(
                    name=name,
                    source_entity=source_entity,
                    target_entity=target_entity,
                    description=description,
                )
            )
            self._sync_ontology_change(d)
        return self.get_snapshot()

    def delete_relation(self, name: str, source_entity: str, target_entity: str) -> dict[str, Any]:
        with self._lock:
            d = self.domains[self.current_domain]
            d["ontology"].delete_relation(name, source_entity, target_entity)
            self._sync_ontology_change(d)
        return self.get_snapshot()

    def add_constraint(self, constraint_data: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            d = self.domains[self.current_domain]
            cid = str(constraint_data.get("id", "")).strip() or f"C_{uuid.uuid4().hex[:4].upper()}"
            cname = str(constraint_data.get("name", "")).strip() or cid
            ckind = str(constraint_data.get("kind", "")).strip()
            cfg = dict(constraint_data.get("config") or {})
            msg = str(constraint_data.get("message", "")).strip()
            d["ontology"].add_constraint(
                ConstraintDef(id=cid, name=cname, kind=ckind, config=cfg, message=msg)
            )
            self._sync_ontology_change(d)
        return self.get_snapshot()

    def delete_constraint(self, constraint_id: str) -> dict[str, Any]:
        with self._lock:
            d = self.domains[self.current_domain]
            d["ontology"].delete_constraint(constraint_id)
            self._sync_ontology_change(d)
        return self.get_snapshot()

    def suggest_grounding(self, phrase: str) -> dict[str, Any]:
        with self._lock:
            onto = self.domains[self.current_domain]["ontology"]
            return {"phrase": phrase, "suggestions": onto.suggest_alias_matches(phrase, top_k=3)}

    def upsert_rule(self, rule_data: dict[str, Any]) -> dict[str, Any]:
        """Create or update a business rule and recompile AST + bindings."""
        with self._lock:
            d = self.domains[self.current_domain]
            onto = d["ontology"]
            name = str(rule_data.get("name", "")).strip()
            precondition = str(rule_data.get("precondition", "")).strip()
            if not name or not precondition:
                raise ValueError("Rule 'name' and 'precondition' are required.")
            check = str(rule_data.get("check", "")).strip()
            body = str(rule_data.get("body", "")).strip() or name
            severity = str(rule_data.get("severity", "FAIL")).upper()
            if severity not in {"FAIL", "WARN"}:
                severity = "FAIL"
            enabled = bool(rule_data.get("enabled", True))
            rule_id = str(rule_data.get("id", "")).strip()

            compiler = PredicateCompiler(onto)
            existing = next((r for r in d["rules"] if r.id == rule_id), None) if rule_id else None
            if existing is not None:
                existing.name = name
                existing.precondition = precondition
                existing.check = check
                existing.body = body
                existing.severity = severity
                existing.enabled = enabled
                existing.version += 1
                existing.compile(compiler)
            else:
                new_id = rule_id or f"R_USR_{uuid.uuid4().hex[:4].upper()}"
                new_rule = Rule(
                    id=new_id,
                    name=name,
                    domain=self.current_domain,
                    precondition=precondition,
                    check=check,
                    body=body,
                    severity=severity,
                    enabled=enabled,
                    version=1,
                )
                new_rule.compile(compiler)
                d["rules"].append(new_rule)

            d["bindings"].rebuild(d["rules"])
            self.storage.save_rules(self.current_domain, d["rules"])
        return self.get_snapshot()

    def toggle_rule(self, rule_id: str, enabled: bool) -> dict[str, Any]:
        with self._lock:
            d = self.domains[self.current_domain]
            target = next((r for r in d["rules"] if r.id == rule_id), None)
            if target is None:
                raise ValueError(f"Rule not found: {rule_id}")
            target.enabled = bool(enabled)
            self.storage.save_rules(self.current_domain, d["rules"])
        return self.get_snapshot()

    def delete_rule(self, rule_id: str) -> dict[str, Any]:
        with self._lock:
            d = self.domains[self.current_domain]
            before = len(d["rules"])
            d["rules"] = [r for r in d["rules"] if r.id != rule_id]
            if len(d["rules"]) == before:
                raise ValueError(f"Rule not found: {rule_id}")
            d["bindings"].rebuild(d["rules"])
            self.storage.save_rules(self.current_domain, d["rules"])
        return self.get_snapshot()

    def compile_precondition(self, precondition: str) -> dict[str, Any]:
        with self._lock:
            onto = self.domains[self.current_domain]["ontology"]
            ast = PredicateCompiler(onto).compile(precondition)
            leaves = [l.to_dict() for l in collect_leaves(ast)]
            return {"ast": ast.to_dict() if ast else None, "leaves": leaves}

    def run_audit(self, record: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            domain = self.current_domain
            d = self.domains[domain]
            onto = d["ontology"]
            rules = list(d["rules"])
            engine = d["engine"]
            fg = FactExtractor(onto).extract(record)
            prec_map: dict[str, list[dict[str, Any]]] = {}
            for r in rules:
                if not r.enabled:
                    continue
                hits = d["flywheel"].retrieve_precedents(fg, rule_id=r.id, top_k=3)
                if hits:
                    prec_map[r.id] = hits

        res = engine.audit(record, rules, precedents=prec_map or None)

        with self._lock:
            self.runs[domain].append(res)
            if len(self.runs[domain]) > MAX_HISTORY:
                self.runs[domain] = self.runs[domain][-MAX_HISTORY:]
            self.storage.save_audit_run(res)
        out = res.to_dict()
        out["recalled_precedents_count"] = sum(len(v) for v in prec_map.values())
        return out

    def submit_feedback(self, run_id: str, truth_decision: str, reason: str, hint: str = "") -> dict[str, Any]:
        with self._lock:
            d = self.domains[self.current_domain]
            target_run = next((r for r in self.runs[self.current_domain] if r.run_id == run_id), None)
            if target_run is None:
                raise ValueError(f"Audit run not found: {run_id}")
            diff_tag = compute_diff_tag(target_run.overall_decision, truth_decision)
            fb = GroundTruthFeedback(
                run_id=run_id,
                record_id=target_run.record_id,
                truth_decision=truth_decision,
                reason=reason,
                missed_rule_hint=hint,
            )
            if diff_tag != "MATCH":
                self.feedbacks[self.current_domain].append(fb)
                if len(self.feedbacks[self.current_domain]) > MAX_HISTORY:
                    self.feedbacks[self.current_domain] = self.feedbacks[self.current_domain][-MAX_HISTORY:]
            prop = d["flywheel"].record_feedback(target_run, fb, d["rules"])
            if len(d["flywheel"].precedents) > MAX_HISTORY:
                d["flywheel"].precedents = d["flywheel"].precedents[-MAX_HISTORY:]
            if prop is None:
                return {
                    "matched": diff_tag == "MATCH",
                    "diff_tag": diff_tag,
                    "precedent_captured": diff_tag != "MATCH",
                    "proposal": None,
                }
            self.proposals[self.current_domain].append(prop)
            if len(self.proposals[self.current_domain]) > MAX_HISTORY:
                self.proposals[self.current_domain] = self.proposals[self.current_domain][-MAX_HISTORY:]
            self.storage.save_proposal(self.current_domain, prop)
            return {
                "matched": False,
                "diff_tag": diff_tag,
                "precedent_captured": True,
                "proposal": prop.to_dict(),
            }

    def run_distillation(self) -> dict[str, Any]:
        """L3 Flywheel: scan L2 semantic rules and distill high-agreement 0ms L1 check proposals."""
        with self._lock:
            d = self.domains[self.current_domain]
            samples: list[tuple[dict[str, Any], str]] = list(d.get("distillation_samples", []))
            truth_map = d.get("labeled_truths") or {}
            for rec in d["records"]:
                rec_id = str(rec.get("record_id") or rec.get("id") or rec.get("order_id") or "")
                truth = truth_map.get(rec_id, "").upper()
                if truth in {"PASS", "FAIL"}:
                    samples.append((rec, truth))

            existing_targets = {
                p.target_rule_id
                for p in self.proposals[self.current_domain]
                if p.kind == "DISTILL_TO_SYMBOLIC" and p.status != "REJECTED"
            }
            created: list[dict[str, Any]] = []
            for r in d["rules"]:
                if not r.enabled or r.check.strip() or r.id in existing_targets:
                    continue
                prop = d["flywheel"].propose_distillation(r, samples, min_samples=4, min_agreement=0.95)
                if prop is not None:
                    self.proposals[self.current_domain].append(prop)
                    self.storage.save_proposal(self.current_domain, prop)
                    created.append(prop.to_dict())
        return {"created": created, "snapshot": self.get_snapshot()}

    def run_alias_scan(self) -> dict[str, Any]:
        """L1 Flywheel: scan active rules for unmapped terms and propose alias patches."""
        with self._lock:
            d = self.domains[self.current_domain]
            existing_phrases = {
                p.suggested_rule.get("unmapped_phrase")
                for p in self.proposals[self.current_domain]
                if p.kind == "ALIAS_SUGGESTION"
            }
            created: list[dict[str, Any]] = []
            for prop in d["flywheel"].suggest_alias_patches(d["rules"]):
                phrase = prop.suggested_rule.get("unmapped_phrase")
                if phrase not in existing_phrases:
                    self.proposals[self.current_domain].append(prop)
                    self.storage.save_proposal(self.current_domain, prop)
                    created.append(prop.to_dict())
        return {"created": created, "snapshot": self.get_snapshot()}

    def run_batch_evolve(self) -> dict[str, Any]:
        """L2 Contrastive Batch Mining across accumulated feedbacks & historical PASS records."""
        with self._lock:
            d = self.domains[self.current_domain]
            fbs = self.feedbacks[self.current_domain]
            mined = d["flywheel"].evolve_batch(
                self.runs[self.current_domain],
                fbs,
                d["rules"],
                d["records"],
                labeled_truths=d.get("labeled_truths"),
                min_support=2,
            )
            existing_preconds = {
                p.suggested_rule.get("precondition")
                for p in self.proposals[self.current_domain]
                if p.mode == "CONTRASTIVE_MINED"
            }
            created: list[dict[str, Any]] = []
            for prop in mined:
                pc = prop.suggested_rule.get("precondition")
                if pc not in existing_preconds:
                    self.proposals[self.current_domain].append(prop)
                    self.storage.save_proposal(self.current_domain, prop)
                    created.append(prop.to_dict())
        return {"created": created, "feedback_count": len(fbs), "snapshot": self.get_snapshot()}

    def backtest_proposal(self, proposal_id: str) -> dict[str, Any]:
        with self._lock:
            d = self.domains[self.current_domain]
            prop = next((p for p in self.proposals[self.current_domain] if p.proposal_id == proposal_id), None)
            if prop is None:
                raise ValueError(f"Proposal not found: {proposal_id}")
            report = d["flywheel"].backtest_proposal(
                prop,
                d["records"],
                labeled_truths=d.get("labeled_truths"),
            )
            self.storage.save_proposal(self.current_domain, prop)
            return {"proposal": prop.to_dict(), "report": report}

    def adopt_proposal(self, proposal_id: str) -> dict[str, Any]:
        with self._lock:
            d = self.domains[self.current_domain]
            prop = next((p for p in self.proposals[self.current_domain] if p.proposal_id == proposal_id), None)
            if prop is None:
                raise ValueError(f"Proposal not found: {proposal_id}")
            d["rules"] = d["flywheel"].adopt_proposal(prop, d["rules"])
            d["bindings"].rebuild(d["rules"])
            self.storage.save_rules(self.current_domain, d["rules"])
            self.storage.save_proposal(self.current_domain, prop)
        return self.get_snapshot()

    def export_pack(self) -> tuple[str, dict[str, Any]]:
        """Serialize current domain ontology, rules, sample records, and labeled truths."""
        with self._lock:
            d = self.domains[self.current_domain]
            safe_dom = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.current_domain).strip("_") or "domain"
            payload = {
                "domain": self.current_domain,
                "ontology": d["ontology"].to_dict(),
                "rules": [
                    {
                        "id": r.id,
                        "name": r.name,
                        "domain": r.domain,
                        "precondition": r.precondition,
                        "check": r.check,
                        "body": r.body,
                        "severity": r.severity,
                        "enabled": r.enabled,
                        "version": r.version,
                    }
                    for r in d["rules"]
                ],
                "records": list(d.get("records", [])),
                "labeled_truths": dict(d.get("labeled_truths", {})),
            }
            return f"{safe_dom}_pack.json", payload

    def import_pack(self, data: dict[str, Any]) -> dict[str, Any]:
        """Validate and load a JSON domain pack into StudioState."""
        if not isinstance(data, dict):
            raise ValueError("Domain pack must be a JSON object.")
        raw_onto = data.get("ontology")
        if not isinstance(raw_onto, dict) or not raw_onto.get("entities"):
            raise ValueError("Domain pack must include a non-empty 'ontology.entities' object.")

        onto_data = dict(raw_onto)
        domain = str(data.get("domain") or onto_data.get("domain") or "").strip()
        if not domain:
            raise ValueError("Domain pack must specify a non-empty 'domain' name.")
        onto_data["domain"] = domain
        ontology = Ontology.from_dict(onto_data)

        rules: list[Rule] = []
        for item in data.get("rules", []):
            if not isinstance(item, dict):
                raise ValueError("Each rule in domain pack must be an object.")
            rules.append(
                Rule(
                    id=str(item["id"]),
                    name=str(item["name"]),
                    domain=str(item.get("domain") or domain),
                    precondition=str(item.get("precondition", "")),
                    check=str(item.get("check", "")),
                    body=str(item.get("body", "")),
                    severity=str(item.get("severity", "FAIL")),
                    enabled=bool(item.get("enabled", True)),
                    version=int(item.get("version", 1)),
                )
            )

        pack_dict = {
            "domain": domain,
            "ontology": ontology,
            "rules": rules,
            "records": list(data.get("records", [])),
            "labeled_truths": {str(k): str(v) for k, v in dict(data.get("labeled_truths", {})).items()},
        }
        with self._lock:
            self._register_domain_data(pack_dict)
            self.current_domain = domain
        return self.get_snapshot()


def create_studio_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    initial_domain: str = "expense",
    db_path: str = ":memory:",
    pack_path: str | None = None,
    public_demo: bool | None = None,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer hosting the OntoFly Studio SPA and APIs."""
    state = StudioState(
        initial_domain=initial_domain,
        db_path=db_path,
        pack_path=pack_path,
        public_demo=public_demo,
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_security_headers(self, no_store: bool = False) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            self.send_header("Referrer-Policy", "no-referrer")
            if no_store:
                self.send_header("Cache-Control", "no-store")

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self._send_security_headers(no_store=True)
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header") from exc
            if length < 0:
                raise ValueError("Negative Content-Length header")
            if length > MAX_BODY_BYTES:
                raise _PayloadTooLargeError(f"Request body exceeds {MAX_BODY_BYTES} bytes limit")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON request body must be an object")
            return data

        def do_GET(self) -> None:
            if self.path == "/" or self.path == "/index.html":
                html = _HTML_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self._send_security_headers()
                self.end_headers()
                self.wfile.write(html)
                return
            if self.path == "/favicon.ico":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/svg+xml")
                self.send_header("Content-Length", str(len(_FAVICON_SVG)))
                self._send_security_headers()
                self.end_headers()
                self.wfile.write(_FAVICON_SVG)
                return
            if self.path == "/assets/community-qr.png":
                if not _COMMUNITY_QR_PATH.exists():
                    self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                    return
                img = _COMMUNITY_QR_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(img)))
                self._send_security_headers()
                self.end_headers()
                self.wfile.write(img)
                return
            if self.path == "/api/state":
                self._send_json(state.get_snapshot())
                return
            if self.path == "/api/pack/export":
                filename, payload = state.export_pack()
                body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                self.send_header("Content-Length", str(len(body)))
                self._send_security_headers(no_store=True)
                self.end_headers()
                self.wfile.write(body)
                return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            origin = self.headers.get("Origin")
            host_hdr = self.headers.get("Host")
            if origin and host_hdr:
                origin_host = urlparse(origin).netloc.lower()
                if origin_host != host_hdr.lower():
                    self._send_json({"error": "Cross-origin POST forbidden"}, status=HTTPStatus.FORBIDDEN)
                    return

            ctype = self.headers.get("Content-Type", "")
            if ctype and not ctype.lower().startswith("application/json"):
                self._send_json(
                    {"error": "Unsupported Media Type: expected application/json"},
                    status=HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                )
                return

            try:
                body = self._read_json()
                if self.path == "/api/switch-domain":
                    self._send_json(state.switch_domain(body["domain"]))
                elif self.path == "/api/reset":
                    self._send_json(state.reset())
                elif self.path == "/api/ontology/alias":
                    va = tuple(body["value_alias"]) if body.get("value_alias") else None
                    self._send_json(state.add_alias(body["entity"], body["prop"], body["alias"], va))
                elif self.path == "/api/ontology/alias/delete":
                    self._send_json(state.delete_alias(body["entity"], body["prop"], body["alias"]))
                elif self.path == "/api/ontology/value-alias/delete":
                    self._send_json(state.delete_value_alias(body["entity"], body["prop"], body["alias_key"]))
                elif self.path == "/api/ontology/property":
                    self._send_json(
                        state.add_property(
                            body["entity"],
                            body["prop_name"],
                            body.get("prop_type", "string"),
                            body.get("aliases", []),
                            role=body.get("role", ""),
                            required=bool(body.get("required", False)),
                            value_aliases=body.get("value_aliases"),
                            strict_values=body.get("strict_values"),
                        )
                    )
                elif self.path == "/api/ontology/property/delete":
                    self._send_json(state.delete_property(body["entity"], body["prop_name"]))
                elif self.path == "/api/ontology/entity/upsert":
                    self._send_json(
                        state.upsert_entity(
                            body["name"],
                            aliases=body.get("aliases", []),
                            is_collection=bool(body.get("is_collection", False)),
                            source_keys=body.get("source_keys"),
                        )
                    )
                elif self.path == "/api/ontology/entity/delete":
                    self._send_json(state.delete_entity(body["name"]))
                elif self.path == "/api/ontology/relation/add":
                    self._send_json(
                        state.add_relation(
                            body["name"],
                            body["source_entity"],
                            body["target_entity"],
                            description=body.get("description", ""),
                        )
                    )
                elif self.path == "/api/ontology/relation/delete":
                    self._send_json(
                        state.delete_relation(body["name"], body["source_entity"], body["target_entity"])
                    )
                elif self.path == "/api/ontology/constraint/add":
                    self._send_json(state.add_constraint(body))
                elif self.path == "/api/ontology/constraint/delete":
                    self._send_json(state.delete_constraint(body["constraint_id"]))
                elif self.path == "/api/ontology/suggest":
                    self._send_json(state.suggest_grounding(body.get("phrase", "")))
                elif self.path == "/api/rules/upsert":
                    self._send_json(state.upsert_rule(body))
                elif self.path == "/api/rules/toggle":
                    self._send_json(state.toggle_rule(body["rule_id"], bool(body.get("enabled", True))))
                elif self.path == "/api/rules/delete":
                    self._send_json(state.delete_rule(body["rule_id"]))
                elif self.path == "/api/compile":
                    self._send_json(state.compile_precondition(body.get("precondition", "")))
                elif self.path == "/api/audit":
                    self._send_json(state.run_audit(body["record"]))
                elif self.path == "/api/feedback":
                    self._send_json(
                        state.submit_feedback(
                            body["run_id"],
                            body["truth_decision"],
                            body.get("reason", ""),
                            body.get("missed_rule_hint", ""),
                        )
                    )
                elif self.path == "/api/llm/config":
                    self._send_json(
                        state.configure_llm(
                            body.get("mode", ""),
                            api_key=body.get("api_key", ""),
                            base_url=body.get("base_url", ""),
                            model=body.get("model", ""),
                        )
                    )
                elif self.path == "/api/flywheel/distill":
                    self._send_json(state.run_distillation())
                elif self.path == "/api/flywheel/alias-scan":
                    self._send_json(state.run_alias_scan())
                elif self.path == "/api/flywheel/evolve":
                    self._send_json(state.run_batch_evolve())
                elif self.path == "/api/proposals/backtest":
                    self._send_json(state.backtest_proposal(body["proposal_id"]))
                elif self.path == "/api/proposals/adopt":
                    self._send_json(state.adopt_proposal(body["proposal_id"]))
                elif self.path == "/api/pack/import":
                    self._send_json(state.import_pack(body))
                else:
                    self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except _PayloadTooLargeError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            except PermissionError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.FORBIDDEN)
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except Exception:
                _STUDIO_LOGGER.exception("Unhandled error on POST %s", self.path)
                self._send_json({"error": "Internal server error"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    return ThreadingHTTPServer((host, port), Handler)


def serve_studio(
    host: str = "127.0.0.1",
    port: int = 8765,
    domain: str = "expense",
    db_path: str = ":memory:",
    pack_path: str | None = None,
    public_demo: bool | None = None,
) -> None:
    server = create_studio_server(
        host=host,
        port=port,
        initial_domain=domain,
        db_path=db_path,
        pack_path=pack_path,
        public_demo=public_demo,
    )
    print(f"OntoFly Studio running at http://{host}:{port} (domain={domain})")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
