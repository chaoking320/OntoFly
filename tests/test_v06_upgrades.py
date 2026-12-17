"""Tests for OntoFly v0.6.0: exact phrase matching, alias conflict guard, auto-ground, and Studio Rules CRUD."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from typing import Any

import pytest

from ontofly.core.ast_engine import PredicateCompiler, TriState, evaluate_ast
from ontofly.core.fact_graph import FactExtractor
from ontofly.demos import get_expense_demo
from ontofly.studio.server import create_studio_server


def test_exact_phrase_matching_alias_conflict_and_auto_ground():
    demo = get_expense_demo()
    onto = demo["ontology"]
    compiler = PredicateCompiler(onto)
    fg = FactExtractor(onto).extract(demo["records"][0])

    # Exact match works
    assert onto.resolve_phrase("报销总金额") == ("ExpenseReport", "total_amount")
    assert onto.resolve_phrase("总金额") == ("ExpenseReport", "total_amount")

    # Typos / substring collisions must NOT false-bind!
    assert onto.resolve_phrase("报销1总金额") is None
    assert onto.resolve_phrase("历史总金额") is None
    assert evaluate_ast(compiler.compile("报销1总金额 > 5000"), fg) is TriState.UNKNOWN

    # Cross-property alias conflict must raise ValueError
    with pytest.raises(ValueError, match="already belongs to"):
        onto.add_alias("Invoice", "amount", "报销总金额")

    # Auto-ground similarity recommendation for unmapped phrase
    sugs = onto.suggest_alias_matches("打车时段", top_k=3)
    assert sugs
    assert (sugs[0]["entity"], sugs[0]["prop"]) == ("ExpenseLine", "taxi_time")


def test_studio_rules_crud_suggest_and_real_diff_feedback():
    server = create_studio_server(host="127.0.0.1", port=0, initial_domain="ecommerce")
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

        # 1. Suggest grounding
        sug_res = _post("/api/ontology/suggest", {"phrase": "收货地城市"})
        assert sug_res["suggestions"]
        assert sug_res["suggestions"][0]["prop"] == "shipping_city"

        # 2. Rules CRUD: create -> update -> toggle -> delete
        snap = _post(
            "/api/rules/upsert",
            {
                "name": "Custom City Rule",
                "precondition": "订单总额 > 3000",
                "check": "人工审批 = true",
                "body": "Orders above 3000 require approval.",
                "severity": "FAIL",
            },
        )
        custom_rule = next(r for r in snap["rules"] if r["name"] == "Custom City Rule")
        rid = custom_rule["id"]
        assert custom_rule["version"] == 1

        snap_upd = _post(
            "/api/rules/upsert",
            {
                "id": rid,
                "name": "Custom City Rule V2",
                "precondition": "订单总额 > 4000",
                "severity": "WARN",
            },
        )
        updated = next(r for r in snap_upd["rules"] if r["id"] == rid)
        assert updated["version"] == 2
        assert updated["severity"] == "WARN"

        snap_tog = _post("/api/rules/toggle", {"rule_id": rid, "enabled": False})
        assert next(r for r in snap_tog["rules"] if r["id"] == rid)["enabled"] is False

        snap_del = _post("/api/rules/delete", {"rule_id": rid})
        assert all(r["id"] != rid for r in snap_del["rules"])

        # 3. Matching feedback (FAIL on FAIL run) must NOT increment feedback_count
        audit_fail = _post("/api/audit", {"record": snap_del["sample_records"][1]})  # ORD-002 -> FAIL
        assert audit_fail["overall_decision"] == "FAIL"
        fb_match = _post(
            "/api/feedback",
            {"run_id": audit_fail["run_id"], "truth_decision": "FAIL", "reason": "Agree with FAIL"},
        )
        assert fb_match["matched"] is True

        with urllib.request.urlopen(f"{base}/api/state") as resp:
            st = json.loads(resp.read().decode("utf-8"))
        assert st["feedback_count"] == 0
    finally:
        server.shutdown()
        server.server_close()
