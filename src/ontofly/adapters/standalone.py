"""Zero-dependency standalone adapters (SQLite, InMemory, Heuristic/OpenAI LLM)."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from typing import Any, Iterator

from ..core.dual_brain import AuditItemResult, AuditRunResult, Rule
from ..core.fact_graph import FactGraph
from ..core.flywheel import GroundTruthFeedback, RuleProposal
from ..core.ontology import Ontology


class SQLiteStorageAdapter:
    """SQLite-backed StoragePort with ontology version history & rollback."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._lock = threading.Lock()
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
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
                """
            )

    def save_ontology(self, ontology: Ontology) -> int:
        payload = json.dumps(ontology.to_dict(), ensure_ascii=False)
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO onto_versions (domain, version, schema_json)
                VALUES (?, ?, ?)
                """,
                (ontology.domain, ontology.version, payload),
            )
        return ontology.version

    def load_ontology(self, domain: str) -> Ontology | None:
        with self._lock:
            row = self._conn.execute(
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
        with self._lock:
            rows = self._conn.execute(
                "SELECT version FROM onto_versions WHERE domain = ? ORDER BY version ASC",
                (domain,),
            ).fetchall()
        return [int(r[0]) for r in rows]

    def rollback_ontology(self, domain: str, version: int) -> Ontology | None:
        with self._lock:
            row = self._conn.execute(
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
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM onto_rules WHERE domain = ?", (domain,))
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
                self._conn.execute(
                    "INSERT INTO onto_rules (domain, rule_id, rule_json) VALUES (?, ?, ?)",
                    (domain, r.id, json.dumps(raw, ensure_ascii=False)),
                )

    def load_rules(self, domain: str) -> list[Rule]:
        with self._lock:
            rows = self._conn.execute(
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
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO onto_runs (run_id, domain, run_json) VALUES (?, ?, ?)",
                (run.run_id, run.domain, json.dumps(run.to_dict(), ensure_ascii=False)),
            )

    def list_audit_runs(self, domain: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT run_json FROM onto_runs WHERE domain = ? ORDER BY created_at DESC LIMIT 20",
                (domain,),
            ).fetchall()
        return [json.loads(r[0]) for r in rows]

    def save_proposal(self, domain: str, proposal: RuleProposal) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO onto_proposals (proposal_id, domain, proposal_json) VALUES (?, ?, ?)",
                (proposal.proposal_id, domain, json.dumps(proposal.to_dict(), ensure_ascii=False)),
            )

    def list_proposals(self, domain: str) -> list[RuleProposal]:
        with self._lock:
            rows = self._conn.execute(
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
                )
            )
        return out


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


class HeuristicLLMAdapter:
    """Zero-API-key deterministic Right-Brain fallback for local demos & tests."""

    def audit_rules(
        self,
        record: dict[str, Any],
        fact_graph: FactGraph,
        rules: list[Rule],
        precheck_findings: list[dict[str, Any]],
        attachment_text: str = "",
    ) -> list[AuditItemResult]:
        corpus = json.dumps(
            {"record": record, "facts": fact_graph.entities, "attachment": attachment_text},
            ensure_ascii=False,
        ).lower()

        results: list[AuditItemResult] = []
        for rule in rules:
            decision = "PASSED"
            reason = f"Verified against FactGraph & record context for '{rule.name}'."
            evidence: list[str] = []

            body_low = rule.body.lower()
            # Check explicit attachment/remark requirements
            if ("说明" in rule.body or "justification" in body_low or "approval" in body_low):
                has_note = bool(
                    str(record.get("remark", "")).strip()
                    or str(record.get("justification", "")).strip()
                    or attachment_text.strip()
                )
                if not has_note:
                    decision = "FAILED" if rule.severity == "FAIL" else "WARN"
                    reason = f"Missing required justification/attachment: {rule.body}"
                    evidence.append("remark/justification is empty")

            # Check numeric cap mentioned in rule body if not caught by precheck
            cap_match = re.search(r"(?:不超过|<=|cap|limit)\s*(\d+(?:\.\d+)?)", rule.body, re.IGNORECASE)
            if cap_match and decision == "PASSED":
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
                    evidence.append(f"amount={over} > {cap_val}")

            # Check workorder recurrence / inspection hint
            if ("停机" in rule.body or "shutdown" in body_low or "replace" in body_low) and decision == "PASSED":
                if "复位" in corpus and "更换" not in corpus and "replace" not in corpus:
                    decision = "WARN"
                    reason = "Only reset performed without root-cause inspection/replacement."
                    evidence.append("resolution mentions reset only")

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
        if diff_tag == "FALSE_NEGATIVE_MISSED":
            hint = feedback.missed_rule_hint or feedback.reason
            clauses: list[str] = []
            entities_data = (audit_run.fact_graph or {}).get("entities", {})
            for ent_name, ent_val in entities_data.items():
                ent_def = ontology.entities.get(ent_name)
                if not ent_def:
                    continue
                sample_row = ent_val[0] if isinstance(ent_val, list) and ent_val else (ent_val if isinstance(ent_val, dict) else {})
                for prop_name, prop_def in ent_def.properties.items():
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
                first_ent = next(iter(ontology.entities.values()), None)
                if first_ent and first_ent.properties:
                    first_prop = next(iter(first_ent.properties.values()))
                    alias = first_prop.aliases[0] if first_prop.aliases else first_prop.name
                    val = next(iter(first_prop.value_aliases.values()), "true")
                    clauses.append(f"{alias} = {val}")

            grounded_precond = " AND ".join(clauses)
            return {
                "kind": "NEW_RULE_DRAFT",
                "target_rule_id": None,
                "summary": f"Mined from missed ground-truth ({feedback.record_id}): {feedback.reason}",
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
            "suggested_rule": {
                "severity": "WARN",
                "body": f"Downgraded after human override: {feedback.reason}",
            },
        }


class OpenAICompatLLMAdapter:
    """Zero-dependency OpenAI-compatible HTTP LLMPort (falls back cleanly if unconfigured)."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = model or os.getenv("ONTOFLY_MODEL", "gpt-4o-mini")
        self._fallback = HeuristicLLMAdapter()

    def _chat_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any] | None:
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
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
            return json.loads(content)
        except (urllib.error.URLError, KeyError, json.JSONDecodeError, TimeoutError):
            return None

    def audit_rules(
        self,
        record: dict[str, Any],
        fact_graph: FactGraph,
        rules: list[Rule],
        precheck_findings: list[dict[str, Any]],
        attachment_text: str = "",
    ) -> list[AuditItemResult]:
        if not self.api_key:
            return self._fallback.audit_rules(record, fact_graph, rules, precheck_findings, attachment_text)

        rules_payload = [{"id": r.id, "name": r.name, "body": r.body, "severity": r.severity} for r in rules]
        res = self._chat_json(
            "You are a strict compliance auditor. Return JSON: {\"items\": [{\"rule_id\": str, \"decision\": \"PASSED\"|\"FAILED\"|\"WARN\", \"reason\": str, \"evidence\": [str]}]}.",
            json.dumps(
                {
                    "record": record,
                    "fact_graph": fact_graph.entities,
                    "precheck_findings": precheck_findings,
                    "attachment_text": attachment_text,
                    "rules": rules_payload,
                },
                ensure_ascii=False,
            ),
        )
        if not res or "items" not in res:
            return self._fallback.audit_rules(record, fact_graph, rules, precheck_findings, attachment_text)

        rule_map = {r.id: r for r in rules}
        out: list[AuditItemResult] = []
        for item in res["items"]:
            rid = item.get("rule_id", "")
            r = rule_map.get(rid)
            out.append(
                AuditItemResult(
                    rule_id=rid,
                    rule_name=r.name if r else rid,
                    decision=item.get("decision", "PASSED"),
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
            return self._fallback.propose_rule_change(ontology, audit_run, feedback, diff_tag, existing_rules)

        res = self._chat_json(
            "You are a knowledge flywheel rule engineer. Propose a rule fix or new rule grounded ONLY in the given ontology schema. Return JSON with keys: kind, target_rule_id, summary, suggested_rule {name, precondition, body, severity}.",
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
            return self._fallback.propose_rule_change(ontology, audit_run, feedback, diff_tag, existing_rules)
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
