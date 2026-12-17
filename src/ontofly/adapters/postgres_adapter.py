"""Optional PostgreSQL StoragePort adapter (`pip install ontofly[postgres]`).

No `psycopg`/`psycopg2` package is imported at module import time; it is lazy-imported
when connecting if an external `conn_factory` is not injected.
"""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from typing import Any, Callable, Iterator

from ..core.dual_brain import AuditRunResult, Rule
from ..core.flywheel import Precedent, RuleProposal
from ..core.ontology import Ontology


class PostgresStorageAdapter:
    """PostgreSQL-backed StoragePort with versioned ontologies, rules, runs, proposals, and precedents."""

    def __init__(
        self,
        dsn: str | None = None,
        conn_factory: Callable[[], Any] | None = None,
        table_prefix: str = "ontofly_",
    ) -> None:
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", table_prefix):
            raise ValueError(
                f"Invalid table_prefix '{table_prefix}': must match [a-zA-Z_][a-zA-Z0-9_]*"
            )
        self.dsn = dsn or ""
        self._conn_factory = conn_factory
        self.table_prefix = table_prefix
        self._t_versions = f"{table_prefix}versions"
        self._t_rules = f"{table_prefix}rules"
        self._t_runs = f"{table_prefix}runs"
        self._t_proposals = f"{table_prefix}proposals"
        self._t_precedents = f"{table_prefix}precedents"
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[Any]:
        if self._conn_factory is not None:
            conn = self._conn_factory()
        else:
            driver = None
            try:
                import psycopg  # type: ignore[import-not-found]
                driver = psycopg
            except ImportError:
                try:
                    import psycopg2  # type: ignore[import-not-found]
                    driver = psycopg2
                except ImportError as exc:
                    raise ImportError(
                        "PostgresStorageAdapter requires the 'postgres' extra: pip install ontofly[postgres]"
                    ) from exc
            if not self.dsn:
                raise ValueError("PostgresStorageAdapter requires a PostgreSQL DSN or conn_factory.")
            conn = driver.connect(self.dsn)

        try:
            yield conn
            conn.commit()
        except Exception:
            if hasattr(conn, "rollback"):
                conn.rollback()
            raise
        finally:
            if hasattr(conn, "close"):
                conn.close()

    def _init_schema(self) -> None:
        ddl_stmts = [
            f"""
            CREATE TABLE IF NOT EXISTS {self._t_versions} (
                domain TEXT NOT NULL,
                version INTEGER NOT NULL,
                schema_json TEXT NOT NULL,
                created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (domain, version)
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS {self._t_rules} (
                domain TEXT NOT NULL,
                rule_id TEXT NOT NULL,
                rule_json TEXT NOT NULL,
                PRIMARY KEY (domain, rule_id)
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS {self._t_runs} (
                run_id TEXT PRIMARY KEY,
                domain TEXT NOT NULL,
                run_json TEXT NOT NULL,
                created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS {self._t_proposals} (
                proposal_id TEXT PRIMARY KEY,
                domain TEXT NOT NULL,
                proposal_json TEXT NOT NULL,
                created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS {self._t_precedents} (
                precedent_id TEXT PRIMARY KEY,
                domain TEXT NOT NULL,
                rule_id TEXT,
                precedent_json TEXT NOT NULL,
                created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
            )
            """,
        ]
        with self._connect() as conn:
            cur = conn.cursor()
            for stmt in ddl_stmts:
                cur.execute(stmt)

    def save_ontology(self, ontology: Ontology) -> int:
        payload = json.dumps(ontology.to_dict(), ensure_ascii=False)
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                f"""
                INSERT INTO {self._t_versions} (domain, version, schema_json)
                VALUES (%s, %s, %s)
                ON CONFLICT (domain, version) DO UPDATE SET schema_json = EXCLUDED.schema_json
                """,
                (ontology.domain, ontology.version, payload),
            )
        return ontology.version

    def load_ontology(self, domain: str) -> Ontology | None:
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                f"""
                SELECT schema_json FROM {self._t_versions}
                WHERE domain = %s ORDER BY version DESC LIMIT 1
                """,
                (domain,),
            )
            row = cur.fetchone()
        if not row:
            return None
        return Ontology.from_dict(json.loads(row[0]))

    def list_ontology_versions(self, domain: str) -> list[int]:
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                f"SELECT version FROM {self._t_versions} WHERE domain = %s ORDER BY version ASC",
                (domain,),
            )
            rows = cur.fetchall()
        return [int(r[0]) for r in rows]

    def rollback_ontology(self, domain: str, version: int) -> Ontology | None:
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                f"SELECT schema_json FROM {self._t_versions} WHERE domain = %s AND version = %s",
                (domain, version),
            )
            row = cur.fetchone()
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
            cur = conn.cursor()
            cur.execute(f"DELETE FROM {self._t_rules} WHERE domain = %s", (domain,))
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
                cur.execute(
                    f"""
                    INSERT INTO {self._t_rules} (domain, rule_id, rule_json)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (domain, rule_id) DO UPDATE SET rule_json = EXCLUDED.rule_json
                    """,
                    (domain, r.id, json.dumps(raw, ensure_ascii=False)),
                )

    def load_rules(self, domain: str) -> list[Rule]:
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                f"SELECT rule_json FROM {self._t_rules} WHERE domain = %s",
                (domain,),
            )
            rows = cur.fetchall()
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
            cur = conn.cursor()
            cur.execute(
                f"""
                INSERT INTO {self._t_runs} (run_id, domain, run_json)
                VALUES (%s, %s, %s)
                ON CONFLICT (run_id) DO UPDATE SET run_json = EXCLUDED.run_json
                """,
                (run.run_id, run.domain, json.dumps(run.to_dict(), ensure_ascii=False)),
            )

    def list_audit_runs(self, domain: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                f"SELECT run_json FROM {self._t_runs} WHERE domain = %s ORDER BY created_at DESC LIMIT 20",
                (domain,),
            )
            rows = cur.fetchall()
        return [json.loads(r[0]) for r in rows]

    def save_proposal(self, domain: str, proposal: RuleProposal) -> None:
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                f"""
                INSERT INTO {self._t_proposals} (proposal_id, domain, proposal_json)
                VALUES (%s, %s, %s)
                ON CONFLICT (proposal_id) DO UPDATE SET proposal_json = EXCLUDED.proposal_json
                """,
                (proposal.proposal_id, domain, json.dumps(proposal.to_dict(), ensure_ascii=False)),
            )

    def list_proposals(self, domain: str) -> list[RuleProposal]:
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                f"SELECT proposal_json FROM {self._t_proposals} WHERE domain = %s ORDER BY created_at DESC",
                (domain,),
            )
            rows = cur.fetchall()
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
            cur = conn.cursor()
            cur.execute(
                f"""
                INSERT INTO {self._t_precedents} (precedent_id, domain, rule_id, precedent_json)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (precedent_id) DO UPDATE SET precedent_json = EXCLUDED.precedent_json
                """,
                (precedent.precedent_id, domain, precedent.rule_id, json.dumps(precedent.to_dict(), ensure_ascii=False)),
            )

    def list_precedents(self, domain: str, rule_id: str | None = None) -> list[Precedent]:
        with self._connect() as conn:
            cur = conn.cursor()
            if rule_id is not None:
                cur.execute(
                    f"SELECT precedent_json FROM {self._t_precedents} WHERE domain = %s AND rule_id = %s ORDER BY created_at DESC",
                    (domain, rule_id),
                )
            else:
                cur.execute(
                    f"SELECT precedent_json FROM {self._t_precedents} WHERE domain = %s ORDER BY created_at DESC",
                    (domain,),
                )
            rows = cur.fetchall()
        return [Precedent.from_dict(json.loads(r[0])) for r in rows]
