"""Regression tests for OntoFly core hardening (P0 fail-closed, dirty inputs, persistence, CSRF, MCP)."""

from __future__ import annotations

import io
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from ontofly.adapters.standalone import OpenAICompatLLMAdapter
from ontofly.core.dual_brain import AuditItemResult, DualBrainEngine, Rule
from ontofly.core.fact_graph import ConstraintEngine, FactExtractor
from ontofly.core.flywheel import FlywheelLoop, RuleProposal
from ontofly.core.ontology import ConstraintDef, EntityDef, Ontology, PropertyDef
from ontofly.demos import get_ecommerce_demo
from ontofly.mcp_server import MCPServer, serve_mcp
from ontofly.studio.server import StudioState, create_studio_server


class _PartialOrBadLLMAdapter:
    """Stub LLM returning empty/unknown/invalid-decision items to test fail-closed reconciliation."""

    llm_mode = "test_stub"

    def __init__(self, items: list[AuditItemResult]) -> None:
        self._items = items

    def audit_rules(self, **kwargs: Any) -> list[AuditItemResult]:
        return list(self._items)

    def propose_rule_change(self, **kwargs: Any) -> dict[str, Any]:
        return {}


def test_p0_1_right_brain_missing_and_invalid_decisions_fail_safe():
    ec = get_ecommerce_demo()
    onto = ec["ontology"]
    rules = [
        Rule(id="R_SEM_1", name="Semantic 1", domain="ecommerce", precondition="订单总额 > 100", body="Check 1"),
        Rule(id="R_SEM_2", name="Semantic 2", domain="ecommerce", precondition="订单总额 > 100", body="Check 2"),
    ]
    rec = ec["records"][0]  # total_amount = 600

    # 1. LLM returns [] for 2 surviving rules -> MUST NOT PASS (reconciled to NEEDS_REVIEW)
    eng = DualBrainEngine(onto, _PartialOrBadLLMAdapter([]), unknown_policy="ROUTE_TO_LLM")
    eng.compile_rules(rules)
    res_empty = eng.audit(rec, rules)
    assert res_empty.overall_decision == "NEEDS_REVIEW"
    assert len(res_empty.item_results) == 2
    assert all(it.resolved_by == "RIGHT_BRAIN_MISSING_RECONCILED" for it in res_empty.item_results)
    assert len(res_empty.warnings) >= 2

    # 2. Under FAIL_CLOSED, omitted / invalid decision / unknown rule_id must yield FAIL
    bad_items = [
        AuditItemResult(rule_id="R_UNKNOWN", rule_name="X", decision="PASSED", reason="hallucinated"),
        AuditItemResult(rule_id="R_SEM_1", rule_name="Semantic 1", decision="SURE_OK", reason="invalid enum"),
    ]
    eng_fc = DualBrainEngine(onto, _PartialOrBadLLMAdapter(bad_items), unknown_policy="FAIL_CLOSED")
    eng_fc.compile_rules(rules)
    res_fc = eng_fc.audit(rec, rules)
    assert res_fc.overall_decision == "FAIL"
    by_id = {it.rule_id: it for it in res_fc.item_results}
    assert "R_UNKNOWN" not in by_id
    assert by_id["R_SEM_1"].decision == "FAILED"
    assert by_id["R_SEM_2"].decision == "FAILED"


def test_p0_2_constraint_engine_dirty_numeric_values_return_failed_finding():
    onto = Ontology(
        domain="dirty_test",
        entities={
            "Order": EntityDef(
                name="Order",
                properties={
                    "total": PropertyDef(name="total", type="number"),
                    "cap": PropertyDef(name="cap", type="number"),
                },
            ),
            "Item": EntityDef(
                name="Item",
                is_collection=True,
                properties={"sub": PropertyDef(name="sub", type="number")},
            ),
        },
        constraints=[
            ConstraintDef(id="C_MAX", name="Max", kind="max_value", config={"entity": "Order", "prop": "total", "limit": 100}, message="Bad max"),
            ConstraintDef(id="C_MIN", name="Min", kind="min_value", config={"entity": "Order", "prop": "total", "limit": 1}, message="Bad min"),
            ConstraintDef(id="C_SUM", name="Sum", kind="sum_equals", config={"left_entity": "Order", "left_prop": "total", "right_entity": "Item", "right_prop": "sub"}, message="Bad sum"),
            ConstraintDef(id="C_CMP", name="Cmp", kind="field_compare", config={"left_entity": "Order", "left_prop": "total", "op": "<=", "right_entity": "Order", "right_prop": "cap"}, message="Bad cmp"),
        ],
    )
    fg = FactExtractor(onto).extract({"Order": {"total": "abc", "cap": True}, "Item": [{"sub": "10"}]})
    findings = {f["id"]: f for f in ConstraintEngine(onto).run(fg)}
    for cid in ("C_MAX", "C_MIN", "C_SUM", "C_CMP"):
        assert findings[cid]["status"] == "FAILED"


def test_p0_3_file_sqlite_persistence_and_reset_clears_db(tmp_path: Path):
    db_file = str(tmp_path / "studio_persist.db")
    st1 = StudioState(initial_domain="ecommerce", db_path=db_file)
    st1.upsert_entity("VIP", aliases=["会员"], is_collection=False)
    run = st1.run_audit(st1.domains["ecommerce"]["records"][0])
    st1.submit_feedback(run["run_id"], "FAIL", "Manual override persisted")
    assert len(st1.domains["ecommerce"]["flywheel"].precedents) == 1

    # Restart StudioState on same SQLite DB: VIP entity & precedent must survive
    st2 = StudioState(initial_domain="ecommerce", db_path=db_file)
    assert "VIP" in st2.domains["ecommerce"]["ontology"].entities
    assert len(st2.domains["ecommerce"]["flywheel"].precedents) == 1

    # Reset must wipe persisted precedents & custom entities cleanly
    snap_reset = st2.reset()
    assert "VIP" not in snap_reset["ontology"]["entities"]
    assert snap_reset["flywheel_stats"]["l4_precedents"] == 0
    assert len(st2.storage.list_precedents("ecommerce")) == 0


def test_openai_fence_stripping_and_thread_local_degradation():
    adapter = OpenAICompatLLMAdapter(api_key="sk-test", max_retries=0)
    fenced = '```json\n{"items": [{"rule_id": "R1", "decision": "PASSED", "reason": "ok", "evidence": []}]}\n```'

    class _FakeResp:
        def __init__(self, content: str) -> None:
            self._data = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")

        def read(self) -> bytes:
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    with patch("urllib.request.urlopen", return_value=_FakeResp(fenced)):
        parsed = adapter._chat_json("sys", "usr")
    assert parsed is not None and parsed["items"][0]["rule_id"] == "R1"

    # Thread-local degradation isolation
    adapter.last_degraded = True
    other_thread_val: list[bool] = []
    t = threading.Thread(target=lambda: other_thread_val.append(adapter.last_degraded))
    t.start()
    t.join()
    assert other_thread_val == [False]


def test_studio_csrf_content_type_and_origin_guards():
    server = create_studio_server(host="127.0.0.1", port=0, initial_domain="ecommerce")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        # 1. text/plain POST rejected with 415
        req_plain = urllib.request.Request(
            f"{base}/api/reset",
            data=b"{}",
            headers={"Content-Type": "text/plain"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_415:
            urllib.request.urlopen(req_plain)
        assert exc_415.value.code == 415

        # 2. Cross-origin POST rejected with 403
        req_csrf = urllib.request.Request(
            f"{base}/api/reset",
            data=b"{}",
            headers={"Content-Type": "application/json", "Origin": "https://evil.example.com"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_403:
            urllib.request.urlopen(req_csrf)
        assert exc_403.value.code == 403
    finally:
        server.shutdown()
        server.server_close()


def test_mcp_non_dict_json_does_not_crash_and_flywheel_rhs_id_check():
    stdin = io.StringIO('[]\n{"jsonrpc":"2.0","id":1,"method":"ping"}\n')
    stdout = io.StringIO()
    serve_mcp(domain="ecommerce", stdin=stdin, stdout=stdout)
    lines = [json.loads(line) for line in stdout.getvalue().strip().splitlines()]
    assert lines[0]["error"]["code"] == -32600
    assert lines[1]["result"] == {}

    ec = get_ecommerce_demo()
    fw = FlywheelLoop(ec["ontology"], _PartialOrBadLLMAdapter([]))
    from ontofly.core.ast_engine import PredicateCompiler

    # RHS identifier check via extra_refs
    ast = PredicateCompiler(ec["ontology"]).compile("收货城市 = 订单号")
    assert fw._has_identifier_leaf(ast) is True

    # require_backtest=True blocks un-backtested proposal
    prop = RuleProposal(
        proposal_id="p_untested",
        kind="NEW_RULE_DRAFT",
        diff_tag="FALSE_NEGATIVE_MISSED",
        target_rule_id=None,
        summary="Untested",
        suggested_rule={"precondition": "订单总额 > 100"},
    )
    with pytest.raises(ValueError, match="safe_to_adopt"):
        fw.adopt_proposal(prop, ec["rules"], require_backtest=True)


def test_value_normalization_chained_strict_enum_unknown_and_numeric_cleaning():
    from ontofly.core.ast_engine import PredicateCompiler, TriState, evaluate_ast
    from ontofly.demos import get_expense_demo

    # 1. Chained value_aliases ("越南" -> "VN" -> "Vietnam") & numeric cleaning ("¥1,200.50" -> 1200.5)
    onto = Ontology(
        domain="norm_test",
        entities={
            "Doc": EntityDef(
                name="Doc",
                properties={
                    "country": PropertyDef(
                        name="country",
                        type="string",
                        aliases=["出差国家"],
                        value_aliases={"越南": "VN", "VN": "Vietnam"},
                        strict_values=True,
                    ),
                    "amount": PropertyDef(name="amount", type="number", aliases=["金额"]),
                },
            )
        },
    )
    assert onto.normalize_value("Doc", "country", "越南") == "Vietnam"

    fg_ok = FactExtractor(onto).extract({"Doc": {"country": "越南", "amount": "¥1,200.50"}})
    assert fg_ok.get_values("Doc", "country") == ["Vietnam"]
    assert fg_ok.get_values("Doc", "amount") == [1200.5]
    assert not fg_ok.unknown_enum_values

    # 2. Strict-enum unknown value ("VNM") -> TriState.UNKNOWN (never FALSE) + warning in audit
    exp = get_expense_demo()
    exp_onto = exp["ontology"]
    fg_unk = FactExtractor(exp_onto).extract({"header": {"dest_country": "VNM", "total_amount": 900}})
    assert "ExpenseReport.country" in fg_unk.unknown_enum_values
    ast_vn = PredicateCompiler(exp_onto).compile("出差国家 = 越南")
    assert evaluate_ast(ast_vn, fg_unk) is TriState.UNKNOWN

    eng = DualBrainEngine(exp_onto, _PartialOrBadLLMAdapter([]))
    r1 = Rule(id="R_VN", name="VN", domain="expense", precondition="出差国家 = 越南", body="Check VN")
    eng.compile_rules([r1])
    res = eng.audit({"record_id": "X-VNM", "header": {"dest_country": "VNM", "total_amount": 900}}, [r1])
    assert res.overall_decision == "NEEDS_REVIEW"
    assert any("strict-enum" in w for w in res.warnings)

    # 3. Studio API value_aliases upsert & delete
    st = StudioState(initial_domain="ecommerce")
    snap = st.add_property(
        "Order",
        "user_type",
        prop_type="string",
        aliases=["用户类型"],
        role="dimension",
        value_aliases={"新用户": "new", "VIP新客": "new"},
        strict_values=True,
    )
    assert snap["ontology"]["entities"]["Order"]["properties"]["user_type"]["value_aliases"]["VIP新客"] == "new"
    snap2 = st.delete_value_alias("Order", "user_type", "VIP新客")
    assert "VIP新客" not in snap2["ontology"]["entities"]["Order"]["properties"]["user_type"]["value_aliases"]
