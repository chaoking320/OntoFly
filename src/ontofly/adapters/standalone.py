"""Zero-dependency standalone adapters (SQLite, InMemory, Heuristic/OpenAI LLM)."""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from typing import Any, Iterator

from ..core.dual_brain import AuditItemResult, AuditRunResult, Rule
from ..core.fact_graph import FactGraph
from ..core.flywheel import GroundTruthFeedback, Precedent, RuleProposal
from ..core.ontology import Ontology

_logger = logging.getLogger("ontofly.llm")


class LLMInvocationError(RuntimeError):
    """Raised when an LLM call fails and fallback_to_review is disabled."""


class SQLiteStorageAdapter:
    """Thread-safe SQLite-backed StoragePort using WAL mode & per-operation connections for file DBs."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._is_memory = db_path == ":memory:"
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(":memory:", check_same_thread=False) if self._is_memory else None
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if self._is_memory:
            assert self._conn is not None
            with self._lock:
                yield self._conn
            return
        conn = sqlite3.connect(self._db_path, timeout=30.0)
        try:
            conn.execute("PRAGMA busy_timeout=5000;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            if not self._is_memory:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS onto_versions (
                    domain TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    schema_json TEXT NOT NULL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (domain, version)
                );
                CREATE TABLE IF NOT EXISTS onto_rules (
                    domain TEXT NOT NULL,
                    rule_id TEXT NOT NULL,
                    rule_json TEXT NOT NULL,
                    PRIMARY KEY (domain, rule_id)
                );
                CREATE TABLE IF NOT EXISTS onto_runs (
                    run_id TEXT PRIMARY KEY,
                    domain TEXT NOT NULL,
                    run_json TEXT NOT NULL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS onto_proposals (
                    proposal_id TEXT PRIMARY KEY,
                    domain TEXT NOT NULL,
                    proposal_json TEXT NOT NULL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS onto_precedents (
                    precedent_id TEXT PRIMARY KEY,
                    domain TEXT NOT NULL,
                    rule_id TEXT,
                    precedent_json TEXT NOT NULL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            if self._is_memory:
                conn.commit()

    def save_ontology(self, ontology: Ontology) -> int:
        payload = json.dumps(ontology.to_dict(), ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO onto_versions (domain, version, schema_json)
                VALUES (?, ?, ?)
                """,
                (ontology.domain, ontology.version, payload),
            )
            if self._is_memory:
                conn.commit()
        return ontology.version

    def load_ontology(self, domain: str) -> Ontology | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT schema_json FROM onto_versions
                WHERE domain = ? ORDER BY version DESC LIMIT 1
                """,
                (domain,),
            ).fetchone()
        if not row:
            return None
        return Ontology.from_dict(json.loads(row[0]))

    def list_ontology_versions(self, domain: str) -> list[int]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT version FROM onto_versions WHERE domain = ? ORDER BY version ASC",
                (domain,),
            ).fetchall()
        return [int(r[0]) for r in rows]

    def rollback_ontology(self, domain: str, version: int) -> Ontology | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT schema_json FROM onto_versions WHERE domain = ? AND version = ?",
                (domain, version),
            ).fetchone()
        if not row:
            return None
        onto = Ontology.from_dict(json.loads(row[0]))
        versions = self.list_ontology_versions(domain)
        next_ver = (max(versions) + 1) if versions else version + 1
        onto.version = next_ver
        self.save_ontology(onto)
        return onto

    def save_rules(self, domain: str, rules: list[Rule]) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM onto_rules WHERE domain = ?", (domain,))
            for r in rules:
                raw = {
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
                conn.execute(
                    "INSERT INTO onto_rules (domain, rule_id, rule_json) VALUES (?, ?, ?)",
                    (domain, r.id, json.dumps(raw, ensure_ascii=False)),
                )
            if self._is_memory:
                conn.commit()

    def load_rules(self, domain: str) -> list[Rule]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT rule_json FROM onto_rules WHERE domain = ?", (domain,)
            ).fetchall()
        out: list[Rule] = []
        for (raw_json,) in rows:
            d = json.loads(raw_json)
            out.append(
                Rule(
                    id=d["id"],
                    name=d["name"],
                    domain=d["domain"],
                    precondition=d["precondition"],
                    check=d.get("check", ""),
                    body=d["body"],
                    severity=d.get("severity", "FAIL"),
                    enabled=bool(d.get("enabled", True)),
                    version=int(d.get("version", 1)),
                )
            )
        return out

    def save_audit_run(self, run: AuditRunResult) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO onto_runs (run_id, domain, run_json) VALUES (?, ?, ?)",
                (run.run_id, run.domain, json.dumps(run.to_dict(), ensure_ascii=False)),
            )
            if self._is_memory:
                conn.commit()

    def list_audit_runs(self, domain: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT run_json FROM onto_runs WHERE domain = ? ORDER BY created_at DESC LIMIT 20",
                (domain,),
            ).fetchall()
        return [json.loads(r[0]) for r in rows]

    def save_proposal(self, domain: str, proposal: RuleProposal) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO onto_proposals (proposal_id, domain, proposal_json) VALUES (?, ?, ?)",
                (proposal.proposal_id, domain, json.dumps(proposal.to_dict(), ensure_ascii=False)),
            )
            if self._is_memory:
                conn.commit()

    def list_proposals(self, domain: str) -> list[RuleProposal]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT proposal_json FROM onto_proposals WHERE domain = ? ORDER BY created_at DESC",
                (domain,),
            ).fetchall()
        out: list[RuleProposal] = []
        for (raw,) in rows:
            d = json.loads(raw)
            out.append(
                RuleProposal(
                    proposal_id=d["proposal_id"],
                    kind=d["kind"],
                    diff_tag=d["diff_tag"],
                    target_rule_id=d.get("target_rule_id"),
                    summary=d["summary"],
                    suggested_rule=d.get("suggested_rule", {}),
                    status=d.get("status", "PENDING"),
                    backtest_report=d.get("backtest_report", {}),
                    mode=d.get("mode", "LLM_MINED"),
                    confidence=float(d.get("confidence", 0.0)),
                    support=int(d.get("support", 1)),
                )
            )
        return out

    def save_precedent(self, domain: str, precedent: Precedent) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO onto_precedents (precedent_id, domain, rule_id, precedent_json) VALUES (?, ?, ?, ?)",
                (precedent.precedent_id, domain, precedent.rule_id, json.dumps(precedent.to_dict(), ensure_ascii=False)),
            )
            if self._is_memory:
                conn.commit()

    def list_precedents(self, domain: str, rule_id: str | None = None) -> list[Precedent]:
        with self._connect() as conn:
            if rule_id is not None:
                rows = conn.execute(
                    "SELECT precedent_json FROM onto_precedents WHERE domain = ? AND rule_id = ? ORDER BY created_at DESC",
                    (domain, rule_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT precedent_json FROM onto_precedents WHERE domain = ? ORDER BY created_at DESC",
                    (domain,),
                ).fetchall()
        return [Precedent.from_dict(json.loads(r[0])) for r in rows]

    def clear_domain(self, domain: str | None = None) -> None:
        """Delete persisted ontology versions, rules, runs, proposals, and precedents."""
        tables = ("onto_versions", "onto_rules", "onto_runs", "onto_proposals", "onto_precedents")
        with self._connect() as conn:
            for tbl in tables:
                if domain is None:
                    conn.execute(f"DELETE FROM {tbl}")
                else:
                    conn.execute(f"DELETE FROM {tbl} WHERE domain = ?", (domain,))
            if self._is_memory:
                conn.commit()


class InMemorySearchAdapter:
    """In-memory SearchPort for zero-setup rule indexing and retrieval."""

    def __init__(self) -> None:
        self._store: dict[str, list[Rule]] = {}

    def index_rules(self, domain: str, rules: list[Rule]) -> None:
        self._store[domain] = list(rules)

    def search_rules(self, domain: str, query: str = "") -> list[Rule]:
        rules = self._store.get(domain, [])
        if not query.strip():
            return list(rules)
        q = query.strip().lower()
        return [
            r
            for r in rules
            if q in r.name.lower() or q in r.precondition.lower() or q in r.body.lower()
        ]


def _propose_non_identifier_draft(
    ontology: Ontology,
    audit_run: AuditRunResult,
    feedback: GroundTruthFeedback,
    diff_tag: str,
    existing_rules: list[Rule],
) -> dict[str, Any]:
    """Generate a low-confidence heuristic draft using ONLY non-identifier, non-text properties."""
    if diff_tag == "FALSE_NEGATIVE_MISSED":
        hint = feedback.missed_rule_hint or feedback.reason
        clauses: list[str] = []
        entities_data = (audit_run.fact_graph or {}).get("entities", {})
        for ent_name, ent_val in entities_data.items():
            ent_def = ontology.entities.get(ent_name)
            if not ent_def:
                continue
            sample_row = (
                ent_val[0]
                if isinstance(ent_val, list) and ent_val
                else (ent_val if isinstance(ent_val, dict) else {})
            )
            for prop_name, prop_def in ent_def.properties.items():
                if prop_def.effective_role() in {"identifier", "text"}:
                    continue
                if prop_name in sample_row and sample_row[prop_name] is not None:
                    val = sample_row[prop_name]
                    if isinstance(val, (str, bool)):
                        alias = prop_def.aliases[0] if prop_def.aliases else prop_name
                        val_str = "true" if val is True else ("false" if val is False else str(val))
                        clauses.append(f"{alias} = {val_str}")
                        break
            if len(clauses) >= 2:
                break

        if not clauses:
            for ent_def in ontology.entities.values():
                for prop_def in ent_def.properties.values():
                    if prop_def.effective_role() not in {"identifier", "text"}:
                        alias = prop_def.aliases[0] if prop_def.aliases else prop_def.name
                        val = next(iter(prop_def.value_aliases.values()), "true")
                        clauses.append(f"{alias} = {val}")
                        break
                if clauses:
                    break

        grounded_precond = " AND ".join(clauses)
        return {
            "kind": "NEW_RULE_DRAFT",
            "target_rule_id": None,
            "summary": f"Heuristic draft from ({feedback.record_id}): {feedback.reason}",
            "mode": "HEURISTIC_DRAFT",
            "confidence": 0.35,
            "support": 1,
            "suggested_rule": {
                "name": f"Flywheel Guard: {hint[:32]}",
                "precondition": grounded_precond,
                "body": f"Enforce check based on ground-truth feedback: {hint}",
                "severity": "FAIL",
            },
        }

    failed_item = next((it for it in audit_run.item_results if it.decision == "FAILED"), None)
    target_id = failed_item.rule_id if failed_item else (existing_rules[0].id if existing_rules else None)
    return {
        "kind": "RULE_FIX",
        "target_rule_id": target_id,
        "summary": f"Relax overly strict rule based on ground-truth ({feedback.record_id}): {feedback.reason}",
        "mode": "HEURISTIC_DRAFT",
        "confidence": 0.35,
        "support": 1,
        "suggested_rule": {
            "severity": "WARN",
            "body": f"Downgraded after human override: {feedback.reason}",
        },
    }


class SymbolicOnlyLLMAdapter:
    """Honest zero-LLM adapter: never fakes semantic reasoning or silently returns PASSED."""

    llm_mode = "symbolic_only"
    last_degraded = False
    last_error = ""

    def audit_rules(
        self,
        record: dict[str, Any],
        fact_graph: FactGraph,
        rules: list[Rule],
        precheck_findings: list[dict[str, Any]],
        attachment_text: str = "",
        precedents: dict[str, list[dict[str, Any]]] | None = None,
    ) -> list[AuditItemResult]:
        return [
            AuditItemResult(
                rule_id=rule.id,
                rule_name=rule.name,
                decision="NEEDS_REVIEW",
                reason=(
                    f"Symbolic-Only mode (no LLM configured): '{rule.name}' requires "
                    "LLM semantic reasoning or human review."
                ),
                evidence=["llm_mode=symbolic_only"],
            )
            for rule in rules
        ]

    def propose_rule_change(
        self,
        ontology: Ontology,
        audit_run: AuditRunResult,
        feedback: GroundTruthFeedback,
        diff_tag: str,
        existing_rules: list[Rule],
    ) -> dict[str, Any]:
        return _propose_non_identifier_draft(ontology, audit_run, feedback, diff_tag, existing_rules)


class DemoMockLLMAdapter:
    """Isolated deterministic stub for Studio UI & CLI demos (returns NEEDS_REVIEW for unmatched semantic rules)."""

    llm_mode = "demo_stub"
    last_degraded = False
    last_error = ""

    def audit_rules(
        self,
        record: dict[str, Any],
        fact_graph: FactGraph,
        rules: list[Rule],
        precheck_findings: list[dict[str, Any]],
        attachment_text: str = "",
        precedents: dict[str, list[dict[str, Any]]] | None = None,
    ) -> list[AuditItemResult]:
        corpus = json.dumps(
            {"record": record, "facts": fact_graph.entities, "attachment": attachment_text},
            ensure_ascii=False,
        ).lower()

        results: list[AuditItemResult] = []
        for rule in rules:
            decision = "NEEDS_REVIEW"
            reason = f"Demo stub cannot verify semantic rule '{rule.name}' without a real LLM; marked NEEDS_REVIEW."
            evidence: list[str] = ["llm_mode=demo_stub"]

            body_low = rule.body.lower()
            matched_demo_check = False

            # Check explicit attachment/remark requirements
            if "说明" in rule.body or "justification" in body_low or "approval" in body_low:
                matched_demo_check = True
                has_note = bool(
                    str(record.get("remark", "")).strip()
                    or str(record.get("justification", "")).strip()
                    or attachment_text.strip()
                )
                if not has_note:
                    decision = "FAILED" if rule.severity == "FAIL" else "WARN"
                    reason = f"Missing required justification/attachment: {rule.body}"
                    evidence = ["remark/justification is empty"]
                else:
                    decision = "PASSED"
                    reason = f"Verified justification/attachment present for '{rule.name}'."
                    evidence = ["remark/justification present"]

            # Check numeric cap mentioned in rule body if not caught by precheck
            cap_match = re.search(r"(?:不超过|<=|cap|limit)\s*(\d+(?:\.\d+)?)", rule.body, re.IGNORECASE)
            if cap_match and decision != "FAILED":
                matched_demo_check = True
                cap_val = float(cap_match.group(1))
                amounts = [
                    float(v)
                    for ent in fact_graph.entities.values()
                    for row in (ent if isinstance(ent, list) else [ent])
                    for k, v in row.items()
                    if "amount" in k.lower() and isinstance(v, (int, float))
                ]
                over = [a for a in amounts if a > cap_val]
                if over:
                    decision = "FAILED" if rule.severity == "FAIL" else "WARN"
                    reason = f"Amount {over} exceeds rule cap {cap_val}."
                    evidence = [f"amount={over} > {cap_val}"]
                elif amounts:
                    decision = "PASSED"
                    reason = f"Amount {amounts} within rule cap {cap_val}."
                    evidence = [f"amount={amounts} <= {cap_val}"]

            # Check workorder recurrence / inspection hint
            if "停机" in rule.body or "shutdown" in body_low or "replace" in body_low:
                matched_demo_check = True
                if "复位" in corpus and "更换" not in corpus and "replace" not in corpus:
                    decision = "WARN"
                    reason = "Only reset performed without root-cause inspection/replacement."
                    evidence = ["resolution mentions reset only"]
                else:
                    decision = "PASSED"
                    reason = f"Verified maintenance action for '{rule.name}'."
                    evidence = ["inspection/replacement present"]

            if not matched_demo_check:
                decision = "NEEDS_REVIEW"

            results.append(
                AuditItemResult(
                    rule_id=rule.id,
                    rule_name=rule.name,
                    decision=decision,
                    reason=reason,
                    evidence=evidence,
                )
            )
        return results

    def propose_rule_change(
        self,
        ontology: Ontology,
        audit_run: AuditRunResult,
        feedback: GroundTruthFeedback,
        diff_tag: str,
        existing_rules: list[Rule],
    ) -> dict[str, Any]:
        return _propose_non_identifier_draft(ontology, audit_run, feedback, diff_tag, existing_rules)


# Backward-compatible alias
HeuristicLLMAdapter = DemoMockLLMAdapter


def _strip_json_fences(content: str) -> str:
    """Strip optional markdown ```json ... ``` code fences around LLM JSON output."""
    text = (content or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


class OpenAICompatLLMAdapter:
    """Zero-dependency OpenAI-compatible HTTP LLMPort with retries, logging, and explicit degradation."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 20.0,
        max_retries: int = 2,
        retry_backoff: float = 0.5,
        fallback_to_review: bool = True,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = model or os.getenv("ONTOFLY_MODEL", "gpt-4o-mini")
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.retry_backoff = float(retry_backoff)
        self.fallback_to_review = bool(fallback_to_review)
        self.llm_mode = "openai_compat" if self.api_key else "symbolic_only"
        self._tls = threading.local()
        self._symbolic_fallback = SymbolicOnlyLLMAdapter()

    @property
    def last_degraded(self) -> bool:
        return bool(getattr(self._tls, "last_degraded", False))

    @last_degraded.setter
    def last_degraded(self, value: bool) -> None:
        self._tls.last_degraded = bool(value)

    @property
    def last_error(self) -> str:
        return str(getattr(self._tls, "last_error", ""))

    @last_error.setter
    def last_error(self, value: str) -> None:
        self._tls.last_error = str(value or "")

    def _chat_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any] | None:
        self.last_degraded = False
        self.last_error = ""
        if not self.api_key:
            return None

        url = f"{self.base_url}/chat/completions"
        payload = json.dumps(
            {
                "model": self.model,
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
        ).encode("utf-8")

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(
                url,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                content = _strip_json_fences(body["choices"][0]["message"]["content"])
                return json.loads(content)
            except urllib.error.HTTPError as exc:
                last_exc = exc
                _logger.warning(
                    "OpenAICompatLLMAdapter HTTP %s on attempt %d/%d: %s",
                    exc.code,
                    attempt + 1,
                    self.max_retries + 1,
                    exc,
                )
                if exc.code not in {429, 500, 502, 503, 504}:
                    break
            except (urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError, TimeoutError) as exc:
                last_exc = exc
                _logger.warning(
                    "OpenAICompatLLMAdapter error on attempt %d/%d: %s",
                    attempt + 1,
                    self.max_retries + 1,
                    exc,
                )

            if attempt < self.max_retries:
                time.sleep(self.retry_backoff * (2 ** attempt))

        self.last_degraded = True
        self.last_error = str(last_exc or "Unknown LLM error")
        if not self.fallback_to_review:
            raise LLMInvocationError(f"LLM invocation failed after retries: {self.last_error}")
        return None

    def audit_rules(
        self,
        record: dict[str, Any],
        fact_graph: FactGraph,
        rules: list[Rule],
        precheck_findings: list[dict[str, Any]],
        attachment_text: str = "",
        precedents: dict[str, list[dict[str, Any]]] | None = None,
    ) -> list[AuditItemResult]:
        if not self.api_key:
            self.llm_mode = "symbolic_only"
            return self._symbolic_fallback.audit_rules(
                record, fact_graph, rules, precheck_findings, attachment_text, precedents=precedents
            )

        self.llm_mode = "openai_compat"
        rules_payload = [{"id": r.id, "name": r.name, "body": r.body, "severity": r.severity} for r in rules]
        user_payload: dict[str, Any] = {
            "record": record,
            "fact_graph": fact_graph.entities,
            "precheck_findings": precheck_findings,
            "attachment_text": attachment_text,
            "rules": rules_payload,
        }
        if precedents:
            user_payload["precedents_by_rule"] = precedents

        res = self._chat_json(
            "You are a strict compliance auditor. Use precedents_by_rule if provided to align with historical human verdicts. "
            "Return JSON: {\"items\": [{\"rule_id\": str, \"decision\": \"PASSED\"|\"FAILED\"|\"WARN\"|\"NEEDS_REVIEW\", \"reason\": str, \"evidence\": [str]}]}.",
            json.dumps(user_payload, ensure_ascii=False),
        )
        if not res or "items" not in res:
            self.last_degraded = True
            if not self.last_error:
                self.last_error = "LLM response missing 'items' payload"
            if not self.fallback_to_review:
                raise LLMInvocationError(self.last_error)
            return self._symbolic_fallback.audit_rules(
                record, fact_graph, rules, precheck_findings, attachment_text, precedents=precedents
            )

        rule_map = {r.id: r for r in rules}
        out: list[AuditItemResult] = []
        for item in res["items"]:
            rid = item.get("rule_id", "")
            r = rule_map.get(rid)
            out.append(
                AuditItemResult(
                    rule_id=rid,
                    rule_name=r.name if r else rid,
                    decision=item.get("decision", "NEEDS_REVIEW"),
                    reason=item.get("reason", ""),
                    evidence=list(item.get("evidence", [])),
                )
            )
        return out

    def propose_rule_change(
        self,
        ontology: Ontology,
        audit_run: AuditRunResult,
        feedback: GroundTruthFeedback,
        diff_tag: str,
        existing_rules: list[Rule],
    ) -> dict[str, Any]:
        if not self.api_key:
            self.llm_mode = "symbolic_only"
            return self._symbolic_fallback.propose_rule_change(ontology, audit_run, feedback, diff_tag, existing_rules)

        self.llm_mode = "openai_compat"
        res = self._chat_json(
            "You are a knowledge flywheel rule engineer. Propose a generalizable rule fix or new rule grounded ONLY in non-identifier ontology properties. "
            "Return JSON with keys: kind, target_rule_id, summary, suggested_rule {name, precondition, body, severity}.",
            json.dumps(
                {
                    "ontology_schema": ontology.to_schema_prompt(),
                    "diff_tag": diff_tag,
                    "feedback": feedback.to_dict(),
                    "audit_run": audit_run.to_dict(),
                },
                ensure_ascii=False,
            ),
        )
        if not res or "suggested_rule" not in res:
            self.last_degraded = True
            if not self.last_error:
                self.last_error = "LLM response missing 'suggested_rule' payload"
            if not self.fallback_to_review:
                raise LLMInvocationError(self.last_error)
            return self._symbolic_fallback.propose_rule_change(ontology, audit_run, feedback, diff_tag, existing_rules)
        res.setdefault("mode", "LLM_MINED")
        return res


class PlainTextParserAdapter:
    """Default ParserPort extracting readable text from string/dict/list attachments."""

    def parse(self, attachments: Any) -> str:
        if isinstance(attachments, str):
            return attachments
        if isinstance(attachments, list):
            parts = []
            for item in attachments:
                if isinstance(item, dict):
                    parts.append(str(item.get("ocr_text") or item.get("text") or item))
                else:
                    parts.append(str(item))
            return "\n".join(parts)
        return json.dumps(attachments, ensure_ascii=False)


class ThreadLockAdapter:
    """In-process LockPort using threading.Lock."""

    def __init__(self) -> None:
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    @contextmanager
    def acquire(self, key: str, timeout: float = 10.0) -> Iterator[None]:
        with self._guard:
            lock = self._locks.setdefault(key, threading.Lock())
        acquired = lock.acquire(timeout=timeout)
        if not acquired:
            raise TimeoutError(f"Failed to acquire lock for {key}")
        try:
            yield
        finally:
            lock.release()
