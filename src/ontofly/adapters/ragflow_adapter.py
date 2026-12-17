"""Official RAGFlow Adapter: drop-in bridge from OntoFly SPI ports to RAGFlow internals.

No RAGFlow imports occur at module import time; objects are duck-typed so
OntoFly remains 100% decoupled and testable outside a RAGFlow deployment.
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from typing import Any, Iterator

from ..core.dual_brain import AuditItemResult, AuditRunResult, DualBrainEngine, Rule
from ..core.fact_graph import FactGraph
from ..core.flywheel import GroundTruthFeedback
from ..core.ontology import Ontology
from ..ports.interfaces import StoragePort
from .standalone import (
    InMemorySearchAdapter,
    PlainTextParserAdapter,
    SQLiteStorageAdapter,
    SymbolicOnlyLLMAdapter,
    ThreadLockAdapter,
)

_logger = logging.getLogger("ontofly.ragflow")


class RAGFlowLLMAdapter:
    """Adapts RAGFlow's LLMBundle (`.chat(system, history, gen_conf)`) to LLMPort."""

    llm_mode = "ragflow_llm_bundle"

    def __init__(self, llm_bundle: Any) -> None:
        self.llm_bundle = llm_bundle
        self.last_degraded = False
        self.last_error = ""
        self._fallback = SymbolicOnlyLLMAdapter()

    def audit_rules(
        self,
        record: dict[str, Any],
        fact_graph: FactGraph,
        rules: list[Rule],
        precheck_findings: list[dict[str, Any]],
        attachment_text: str = "",
        precedents: dict[str, list[dict[str, Any]]] | None = None,
    ) -> list[AuditItemResult]:
        self.last_degraded = False
        self.last_error = ""
        if self.llm_bundle is None:
            self.last_degraded = True
            self.last_error = "RAGFlow LLMBundle is None"
            return self._fallback.audit_rules(record, fact_graph, rules, precheck_findings, attachment_text, precedents=precedents)

        user_payload: dict[str, Any] = {
            "record": record,
            "fact_graph": fact_graph.entities,
            "precheck_findings": precheck_findings,
            "attachment_text": attachment_text,
            "rules": [{"id": r.id, "name": r.name, "body": r.body} for r in rules],
        }
        if precedents:
            user_payload["precedents_by_rule"] = precedents
        prompt = json.dumps(user_payload, ensure_ascii=False)
        raw = self.llm_bundle.chat(
            system=(
                "Audit the record against each rule. Return JSON: "
                "{\"items\": [{\"rule_id\": str, \"decision\": \"PASSED\"|\"FAILED\"|\"WARN\"|\"NEEDS_REVIEW\", "
                "\"reason\": str, \"evidence\": [str]}]}."
            ),
            history=[{"role": "user", "content": prompt}],
            gen_conf={"temperature": 0.1},
        )
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else raw
            rule_map = {r.id: r for r in rules}
            return [
                AuditItemResult(
                    rule_id=item["rule_id"],
                    rule_name=rule_map[item["rule_id"]].name if item["rule_id"] in rule_map else item["rule_id"],
                    decision=item.get("decision", "NEEDS_REVIEW"),
                    reason=item.get("reason", ""),
                    evidence=list(item.get("evidence", [])),
                )
                for item in parsed.get("items", [])
            ]
        except Exception as exc:
            _logger.warning("RAGFlowLLMAdapter failed to parse response: %s", exc)
            self.last_degraded = True
            self.last_error = str(exc)
            return self._fallback.audit_rules(record, fact_graph, rules, precheck_findings, attachment_text, precedents=precedents)

    def propose_rule_change(
        self,
        ontology: Ontology,
        audit_run: AuditRunResult,
        feedback: GroundTruthFeedback,
        diff_tag: str,
        existing_rules: list[Rule],
    ) -> dict[str, Any]:
        if self.llm_bundle is None:
            return self._fallback.propose_rule_change(ontology, audit_run, feedback, diff_tag, existing_rules)

        raw = self.llm_bundle.chat(
            system=(
                "Propose a rule fix or new rule grounded in the ontology schema. "
                "Return JSON with kind, target_rule_id, summary, suggested_rule."
            ),
            history=[
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "schema": ontology.to_schema_prompt(),
                            "diff_tag": diff_tag,
                            "feedback": feedback.to_dict(),
                        },
                        ensure_ascii=False,
                    ),
                }
            ],
            gen_conf={"temperature": 0.1},
        )
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else raw
            if isinstance(parsed, dict) and "suggested_rule" in parsed:
                return parsed
        except Exception as exc:
            _logger.warning("RAGFlowLLMAdapter propose_rule_change failed: %s", exc)
            self.last_degraded = True
            self.last_error = str(exc)
        return self._fallback.propose_rule_change(ontology, audit_run, feedback, diff_tag, existing_rules)


class RAGFlowParserAdapter:
    """Adapts RAGFlow's DeepDoc OCR / RedNoteParser to ParserPort."""

    def __init__(self, ocr_parser: Any) -> None:
        self.ocr_parser = ocr_parser
        self._fallback = PlainTextParserAdapter()

    def parse(self, attachments: Any) -> str:
        if self.ocr_parser is None:
            return self._fallback.parse(attachments)
        if hasattr(self.ocr_parser, "parse"):
            return str(self.ocr_parser.parse(attachments))
        if callable(self.ocr_parser):
            return str(self.ocr_parser(attachments))
        return self._fallback.parse(attachments)


class RAGFlowSearchAdapter:
    """Adapts RAGFlow's ESConnection / rule index to SearchPort."""

    def __init__(self, es_conn: Any = None, index_name: str = "ontofly_rules") -> None:
        self.es_conn = es_conn
        self.index_name = index_name
        self._fallback = InMemorySearchAdapter()

    def index_rules(self, domain: str, rules: list[Rule]) -> None:
        self._fallback.index_rules(domain, rules)
        if self.es_conn is not None and hasattr(self.es_conn, "bulk_index"):
            docs = [
                {
                    "id": r.id,
                    "domain": domain,
                    "name": r.name,
                    "precondition": r.precondition,
                    "body": r.body,
                }
                for r in rules
            ]
            self.es_conn.bulk_index(self.index_name, docs)

    def search_rules(self, domain: str, query: str = "") -> list[Rule]:
        return self._fallback.search_rules(domain, query)


class RAGFlowLockAdapter:
    """Adapts RAGFlow's RedisDistributedLock factory to LockPort."""

    def __init__(self, lock_factory: Any = None) -> None:
        self.lock_factory = lock_factory
        self._fallback = ThreadLockAdapter()

    @contextmanager
    def acquire(self, key: str, timeout: float = 10.0) -> Iterator[None]:
        if self.lock_factory is None:
            with self._fallback.acquire(key, timeout):
                yield
            return

        dist_lock = self.lock_factory(key, timeout=timeout)
        with dist_lock:
            yield


def build_ragflow_engine(
    ontology: Ontology,
    rules: list[Rule],
    llm_bundle: Any = None,
    ocr_parser: Any = None,
    es_conn: Any = None,
    redis_lock_factory: Any = None,
    storage: StoragePort | None = None,
) -> DualBrainEngine:
    """Factory that wires RAGFlow components into a ready-to-use DualBrainEngine."""
    store = storage or SQLiteStorageAdapter(":memory:")
    store.save_ontology(ontology)
    store.save_rules(ontology.domain, rules)

    search = RAGFlowSearchAdapter(es_conn=es_conn)
    search.index_rules(ontology.domain, rules)

    lock = RAGFlowLockAdapter(lock_factory=redis_lock_factory)
    with lock.acquire(f"compile:{ontology.domain}"):
        engine = DualBrainEngine(
            ontology=ontology,
            llm_port=RAGFlowLLMAdapter(llm_bundle),
            parser_port=RAGFlowParserAdapter(ocr_parser),
        )
        engine.compile_rules(rules)
    return engine
