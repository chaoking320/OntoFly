"""Comprehensive tests for OntoFly v0.5.0: optional Redis/Postgres plugins & Studio 4-layer flywheel."""

from __future__ import annotations

import json
import sqlite3
import threading
import urllib.error
import urllib.request
from typing import Any

import pytest

from ontofly.adapters.postgres_adapter import PostgresStorageAdapter
from ontofly.adapters.redis_adapter import RedisLockAdapter
from ontofly.core.dual_brain import AuditRunResult, Rule
from ontofly.core.flywheel import Precedent, RuleProposal
from ontofly.demos import get_expense_demo
from ontofly.studio.server import create_studio_server


class _MockRedisClient:
    def __init__(self) -> None:
        self.store: dict[str, str] = {}
        self._guard = threading.Lock()

    def set(self, key: str, value: str, nx: bool = False, px: int | None = None) -> bool:
        with self._guard:
            if nx and key in self.store:
                return False
            self.store[key] = value
            return True

    def get(self, key: str) -> str | None:
        with self._guard:
            return self.store.get(key)

    def delete(self, key: str) -> int:
        with self._guard:
            return 1 if self.store.pop(key, None) is not None else 0

    def eval(self, script: str, numkeys: int, key: str, token: str) -> int:
        with self._guard:
            if self.store.get(key) == token:
                del self.store[key]
                return 1
            return 0


class _SQLiteAsPGCursor:
    """Thin DB-API wrapper translating %s placeholders & TIMESTAMPTZ -> SQLite for unit testing."""

    def __init__(self, cur: sqlite3.Cursor) -> None:
        self._cur = cur

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        translated = sql.replace("%s", "?").replace("TIMESTAMPTZ", "DATETIME")
        self._cur.execute(translated, params)

    def fetchone(self) -> Any:
        return self._cur.fetchone()

    def fetchall(self) -> list[Any]:
        return self._cur.fetchall()


class _SQLiteAsPGConn:
    def __init__(self, shared_conn: sqlite3.Connection) -> None:
        self._conn = shared_conn

    def cursor(self) -> _SQLiteAsPGCursor:
        return _SQLiteAsPGCursor(self._conn.cursor())

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def close(self) -> None:
        # Keep shared in-memory SQLite alive across calls in test
        return


def test_redis_lock_adapter_acquire_release_and_timeout():
    client = _MockRedisClient()
    lock = RedisLockAdapter(client=client, poll_interval=0.01)

    with lock.acquire("onto:expense", timeout=0.5):
        assert "ontofly:lock:onto:expense" in client.store
        with pytest.raises(TimeoutError):
            with lock.acquire("onto:expense", timeout=0.05):
                pass
    assert "ontofly:lock:onto:expense" not in client.store

    # Missing redis package without injected client raises clear ImportError (if redis not installed)
    unconfigured = RedisLockAdapter()
    try:
        import redis  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="ontofly\\[redis\\]"):
            with unconfigured.acquire("k"):
                pass


def test_postgres_storage_adapter_crud_and_prefix_validation():
    with pytest.raises(ValueError, match="table_prefix"):
        PostgresStorageAdapter(dsn="postgres://u:p@h/db", table_prefix="bad-prefix;DROP")

    shared_mem = sqlite3.connect(":memory:")
    pg = PostgresStorageAdapter(conn_factory=lambda: _SQLiteAsPGConn(shared_mem), table_prefix="test_pg_")

    demo = get_expense_demo()
    onto = demo["ontology"]
    assert pg.save_ontology(onto) == 1
    onto.add_alias("ExpenseReport", "country", "目的地")
    assert pg.save_ontology(onto) == 2
    assert pg.list_ontology_versions("expense") == [1, 2]
    loaded = pg.load_ontology("expense")
    assert loaded is not None and loaded.version == 2
    rolled = pg.rollback_ontology("expense", 1)
    assert rolled is not None and rolled.version == 3

    pg.save_rules("expense", demo["rules"])
    assert len(pg.load_rules("expense")) == len(demo["rules"])

    run = AuditRunResult(run_id="run_pg_1", record_id="EXP-1", domain="expense", overall_decision="PASS")
    pg.save_audit_run(run)
    assert pg.list_audit_runs("expense")[0]["run_id"] == "run_pg_1"

    prop = RuleProposal(
        proposal_id="prop_pg_1",
        kind="DISTILL_TO_SYMBOLIC",
        diff_tag="DISTILLATION_READY",
        target_rule_id="R_EXP_01",
        summary="Distill R_EXP_01",
        suggested_rule={"check": "MAX(ExpenseLine.amount) <= 600.0"},
        mode="DISTILLED",
        confidence=1.0,
        support=4,
    )
    pg.save_proposal("expense", prop)
    assert pg.list_proposals("expense")[0].mode == "DISTILLED"

    prec = Precedent(
        precedent_id="prec_pg_1",
        domain="expense",
        rule_id="R_EXP_01",
        record_id="EXP-1",
        ai_decision="PASS",
        truth_decision="FAIL",
        reason="Missed hotel cap",
        features={"ExpenseReport.country": "Vietnam"},
    )
    pg.save_precedent("expense", prec)
    assert len(pg.list_precedents("expense", rule_id="R_EXP_01")) == 1


def test_studio_v05_llm_config_distillation_and_precedent_recall():
    server = create_studio_server(host="127.0.0.1", port=0, initial_domain="expense")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"

        def _post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
            req = urllib.request.Request(
                f"{base}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                return json.loads(resp.read().decode("utf-8"))

        # 1. Switch to symbolic_only and verify never leaks api_key
        snap = _post("/api/llm/config", {"mode": "symbolic_only"})
        assert snap["llm_mode"] == "symbolic_only"
        assert "api_key" not in snap["llm_config"]

        # Missing API key for openai_compat returns HTTP 400
        req_bad = urllib.request.Request(
            f"{base}/api/llm/config",
            data=json.dumps({"mode": "openai_compat", "api_key": ""}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req_bad)
        assert exc_info.value.code == 400

        # Switch back to demo_stub
        snap = _post("/api/llm/config", {"mode": "demo_stub"})
        assert snap["llm_mode"] == "demo_stub"

        # 2. L3 Distillation: scan R_EXP_01 -> MAX(ExpenseLine.amount) <= 600.0 -> adopt -> 0ms Left Brain!
        dist_res = _post("/api/flywheel/distill", {})
        created = dist_res["created"]
        assert any(p["kind"] == "DISTILL_TO_SYMBOLIC" and p["target_rule_id"] == "R_EXP_01" for p in created)
        r1_dist = next(p for p in created if p["target_rule_id"] == "R_EXP_01")
        assert "MAX(ExpenseLine.amount) <= 600" in r1_dist["suggested_rule"]["check"]

        adopted_snap = _post("/api/proposals/adopt", {"proposal_id": r1_dist["proposal_id"]})
        assert adopted_snap["flywheel_stats"]["l3_distilled"] >= 1

        # Re-audit EXP-2026-001 (VN Hotel 900): R_EXP_01 must now be resolved by LEFT_BRAIN_SYMBOLIC!
        audit_1 = _post("/api/audit", {"record": adopted_snap["sample_records"][0]})
        assert "R_EXP_01" in audit_1["left_brain_resolved_rules"]

        # 3. L4 Precedent capture on feedback & recall on subsequent audit
        audit_2 = _post("/api/audit", {"record": adopted_snap["sample_records"][1]})
        fb_res = _post(
            "/api/feedback",
            {"run_id": audit_2["run_id"], "truth_decision": "FAIL", "reason": "Meal over 200 without receipt"},
        )
        assert fb_res["matched"] is False

        with urllib.request.urlopen(f"{base}/api/state") as resp:
            st_after = json.loads(resp.read().decode("utf-8"))
        assert st_after["flywheel_stats"]["l4_precedents"] >= 1

        audit_2_again = _post("/api/audit", {"record": adopted_snap["sample_records"][1]})
        assert audit_2_again["recalled_precedents_count"] >= 1
    finally:
        server.shutdown()
        server.server_close()


def test_studio_security_hardening_ssrf_payload_cap_and_headers():
    # 1. Local server rejects SSRF base_url targets (HTTP 400) and oversized payload (HTTP 413)
    local_srv = create_studio_server(host="127.0.0.1", port=0, initial_domain="expense", public_demo=False)
    local_port = local_srv.server_address[1]
    t_local = threading.Thread(target=local_srv.serve_forever, daemon=True)
    t_local.start()
    try:
        base = f"http://127.0.0.1:{local_port}"
        with urllib.request.urlopen(f"{base}/api/state") as resp:
            assert resp.headers.get("X-Content-Type-Options") == "nosniff"
            assert resp.headers.get("X-Frame-Options") == "SAMEORIGIN"
            assert resp.headers.get("Cache-Control") == "no-store"

        for bad_url in ("http://169.254.169.254/latest/meta-data", "file:///etc/passwd"):
            req = urllib.request.Request(
                f"{base}/api/llm/config",
                data=json.dumps({"mode": "openai_compat", "api_key": "sk-test", "base_url": bad_url}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req)
            assert exc_info.value.code == 400

        req_big = urllib.request.Request(
            f"{base}/api/audit",
            data=b"{" + b" " * 1_100_000 + b"}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_big:
            urllib.request.urlopen(req_big)
        assert exc_big.value.code == 413
    finally:
        local_srv.shutdown()
        local_srv.server_close()

    # 2. Public demo mode blocks openai_compat (HTTP 403) while allowing symbolic_only / demo_stub
    pub_srv = create_studio_server(host="127.0.0.1", port=0, initial_domain="expense", public_demo=True)
    pub_port = pub_srv.server_address[1]
    t_pub = threading.Thread(target=pub_srv.serve_forever, daemon=True)
    t_pub.start()
    try:
        pub_base = f"http://127.0.0.1:{pub_port}"
        with urllib.request.urlopen(f"{pub_base}/api/state") as resp:
            st = json.loads(resp.read().decode("utf-8"))
            assert st["public_demo"] is True

        req_forbid = urllib.request.Request(
            f"{pub_base}/api/llm/config",
            data=json.dumps({"mode": "openai_compat", "api_key": "sk-test"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_forbid:
            urllib.request.urlopen(req_forbid)
        assert exc_forbid.value.code == 403

        req_sym = urllib.request.Request(
            f"{pub_base}/api/llm/config",
            data=json.dumps({"mode": "symbolic_only"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_sym) as resp:
            assert json.loads(resp.read().decode("utf-8"))["llm_mode"] == "symbolic_only"
    finally:
        pub_srv.shutdown()
        pub_srv.server_close()
