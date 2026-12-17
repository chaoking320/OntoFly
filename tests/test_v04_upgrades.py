"""Comprehensive tests for OntoFly v0.4.0 upgrades."""

from __future__ import annotations

import asyncio
import json
import threading
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pytest

from ontofly.adapters.standalone import (
    LLMInvocationError,
    OpenAICompatLLMAdapter,
    PlainTextParserAdapter,
    SQLiteStorageAdapter,
    SymbolicOnlyLLMAdapter,
)
from ontofly.cli import main as cli_main
from ontofly.core.ast_engine import PredicateCompiler, TriState, evaluate_ast
from ontofly.core.dual_brain import DualBrainEngine, Rule
from ontofly.core.fact_graph import ConstraintEngine, FactExtractor
from ontofly.core.flywheel import FlywheelLoop, GroundTruthFeedback
from ontofly.core.ontology import ConstraintDef, EntityDef, Ontology, PropertyDef
from ontofly.demos import get_ecommerce_demo, get_expense_demo


def test_enhanced_safe_dsl_field_compare_arith_aggregates_and_in():
    demo = get_expense_demo()
    onto = demo["ontology"]
    compiler = PredicateCompiler(onto)
    extractor = FactExtractor(onto)

    fg_vn = extractor.extract(demo["records"][0])  # Vietnam, total_amount=1800, trip_days=2, 2 lines (900 each), 2 invoices (900 each)

    # Arithmetic: 1800 <= 2 * 1000 -> TRUE; 1800 <= 2 * 500 -> FALSE
    assert evaluate_ast(compiler.compile("报销总金额 <= 出差天数 * 1000"), fg_vn) is TriState.TRUE
    assert evaluate_ast(compiler.compile("报销总金额 <= 出差天数 * 500"), fg_vn) is TriState.FALSE

    # Aggregates: SUM(Invoice.amount) == 1800, COUNT(Invoice) == 2, MAX(ExpenseLine.amount) == 900
    assert evaluate_ast(compiler.compile("SUM(Invoice.amount) = 报销总金额"), fg_vn) is TriState.TRUE
    assert evaluate_ast(compiler.compile("COUNT(Invoice) >= 2"), fg_vn) is TriState.TRUE
    assert evaluate_ast(compiler.compile("MAX(ExpenseLine.amount) > 700"), fg_vn) is TriState.TRUE
    assert evaluate_ast(compiler.compile("MIN(ExpenseLine.amount) < 1000"), fg_vn) is TriState.TRUE

    # IN (...) & CONTAINS
    assert evaluate_ast(compiler.compile("出差国家 IN (越南, 泰国)"), fg_vn) is TriState.TRUE
    assert evaluate_ast(compiler.compile("出差国家 IN (Japan, Korea)"), fg_vn) is TriState.FALSE

    # Missing field in arithmetic must degrade strictly to UNKNOWN (never 0)
    fg_missing_days = extractor.extract({"record_id": "X", "header": {"dest_country": "VN", "total_amount": 900}})
    assert evaluate_ast(compiler.compile("报销总金额 <= 出差天数 * 500"), fg_missing_days) is TriState.UNKNOWN

    # Field-to-field comparison on ecommerce
    ec = get_ecommerce_demo()
    ec_comp = PredicateCompiler(ec["ontology"])
    ec_ext = FactExtractor(ec["ontology"])
    fg_same = ec_ext.extract(ec["records"][0])
    fg_diff = ec_ext.extract(ec["records"][2])
    assert evaluate_ast(ec_comp.compile("收货城市 != 注册城市"), fg_same) is TriState.FALSE
    assert evaluate_ast(ec_comp.compile("收货城市 != 注册城市"), fg_diff) is TriState.TRUE


def test_required_auto_enforcement_and_expanded_constraints():
    ec = get_ecommerce_demo()
    onto = ec["ontology"]
    ext = FactExtractor(onto)
    ce = ConstraintEngine(onto)

    # ORD-004 is missing required user_type
    fg_missing = ext.extract(ec["records"][3])
    findings = {f["id"]: f for f in ce.run(fg_missing)}
    assert findings["REQ_Order_user_type"]["status"] == "FAILED"

    # Expanded constraint kinds: min_value, field_compare, count_max
    onto2 = Ontology(
        domain="test_c",
        entities={
            "Box": EntityDef(
                name="Box",
                properties={
                    "weight": PropertyDef(name="weight", type="number"),
                    "a": PropertyDef(name="a", type="string"),
                    "b": PropertyDef(name="b", type="string"),
                },
            ),
            "Item": EntityDef(name="Item", is_collection=True, properties={"sku": PropertyDef(name="sku")}),
        },
        constraints=[
            ConstraintDef(id="C_MIN", name="Min weight", kind="min_value", config={"entity": "Box", "prop": "weight", "limit": 10}, message="Too light"),
            ConstraintDef(id="C_CMP", name="A equals B", kind="field_compare", config={"left_entity": "Box", "left_prop": "a", "op": "==", "right_entity": "Box", "right_prop": "b"}, message="Mismatch"),
            ConstraintDef(id="C_CNT", name="Max items", kind="count_max", config={"entity": "Item", "limit": 1}, message="Too many items"),
        ],
    )
    fg2 = FactExtractor(onto2).extract({"weight": 5, "a": "x", "b": "y", "Item": [{"sku": "1"}, {"sku": "2"}]})
    res2 = {f["id"]: f for f in ConstraintEngine(onto2).run(fg2)}
    assert res2["C_MIN"]["status"] == "FAILED"
    assert res2["C_CMP"]["status"] == "FAILED"
    assert res2["C_CNT"]["status"] == "FAILED"

    # Invalid constraint config must raise ValueError (never silently skip)
    onto2.constraints.append(ConstraintDef(id="C_BAD", name="Bad", kind="unknown_kind", config={}))
    with pytest.raises(ValueError):
        ConstraintEngine(onto2).run(fg2)


def test_symbolic_only_and_fail_closed_safety():
    demo = get_expense_demo()
    onto = demo["ontology"]
    rules = demo["rules"]

    # SymbolicOnlyLLMAdapter must NEVER return PASSED for semantic/UNKNOWN rules
    engine_sym = DualBrainEngine(onto, SymbolicOnlyLLMAdapter(), PlainTextParserAdapter())
    engine_sym.compile_rules(rules)
    res = engine_sym.audit(demo["records"][1], rules)  # China Meal 320 -> R_EXP_04 UNKNOWN
    assert res.llm_mode == "symbolic_only"
    assert res.overall_decision == "NEEDS_REVIEW"
    assert all(it.decision != "PASSED" for it in res.item_results if it.resolved_by == "RIGHT_BRAIN")

    # unknown_policy="FAIL_CLOSED" must block UNKNOWN at Left Brain
    engine_fc = DualBrainEngine(onto, SymbolicOnlyLLMAdapter(), unknown_policy="FAIL_CLOSED")
    engine_fc.compile_rules(rules)
    res_fc = engine_fc.audit(demo["records"][1], rules)
    assert res_fc.overall_decision == "FAIL"
    r4 = next(it for it in res_fc.item_results if it.rule_id == "R_EXP_04")
    assert r4.resolved_by == "LEFT_BRAIN_FAIL_CLOSED"


def test_openai_adapter_retry_degradation_and_precedent_injection():
    demo = get_expense_demo()
    onto = demo["ontology"]
    rules = [demo["rules"][0]]  # R_EXP_01

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._data = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    # 1. Retry once on URLError then succeed + verify precedents injected into prompt
    calls = {"n": 0, "body": ""}

    def _flaky_urlopen(req, timeout=20):
        calls["n"] += 1
        calls["body"] = req.data.decode("utf-8")
        if calls["n"] == 1:
            raise urllib.error.URLError("transient network glitch")
        return _FakeResp({"choices": [{"message": {"content": json.dumps({"items": [{"rule_id": "R_EXP_01", "decision": "PASSED", "reason": "ok", "evidence": []}]})}}]})

    adapter = OpenAICompatLLMAdapter(api_key="test-key", max_retries=2, retry_backoff=0.01)
    engine = DualBrainEngine(onto, adapter)
    engine.compile_rules(rules)
    precedents = {"R_EXP_01": [{"record_id": "EXP-PREV", "truth_decision": "PASS", "reason": "Approved exception"}]}

    with patch("urllib.request.urlopen", side_effect=_flaky_urlopen):
        res = engine.audit(demo["records"][0], rules, precedents=precedents)

    assert calls["n"] == 2
    assert "precedents_by_rule" in calls["body"]
    assert res.overall_decision == "PASS"
    assert res.llm_degraded is False

    # 2. Explicit LLMInvocationError when fallback_to_review=False
    strict_adapter = OpenAICompatLLMAdapter(api_key="test-key", max_retries=1, retry_backoff=0.01, fallback_to_review=False)
    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("down")):
        with pytest.raises(LLMInvocationError):
            DualBrainEngine(onto, strict_adapter).audit(demo["records"][0], rules)

    # 3. Degraded NEEDS_REVIEW when fallback_to_review=True
    deg_adapter = OpenAICompatLLMAdapter(api_key="test-key", max_retries=1, retry_backoff=0.01, fallback_to_review=True)
    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("down")):
        res_deg = DualBrainEngine(onto, deg_adapter).audit(demo["records"][0], rules)
    assert res_deg.llm_degraded is True
    assert res_deg.overall_decision == "NEEDS_REVIEW"
    assert res_deg.warnings


def test_sqlite_wal_concurrent_writes_and_async_aaudit(tmp_path: Path):
    db_file = str(tmp_path / "ontofly_wal.db")
    store = SQLiteStorageAdapter(db_file)
    demo = get_expense_demo()
    store.save_ontology(demo["ontology"])
    store.save_rules("expense", demo["rules"])

    engine = DualBrainEngine(demo["ontology"], SymbolicOnlyLLMAdapter())
    engine.compile_rules(demo["rules"])

    # Async audit
    async_res = asyncio.run(engine.aaudit(demo["records"][2], demo["rules"]))
    assert async_res.overall_decision == "FAIL"

    # Concurrent multi-threaded writes
    errors: list[Exception] = []

    def _worker(idx: int) -> None:
        try:
            r = engine.audit(demo["records"][idx % len(demo["records"])], demo["rules"])
            store.save_audit_run(r)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(store.list_audit_runs("expense")) >= 16


def test_four_layer_flywheel_anti_overfit_batch_distill_and_precedent(tmp_path: Path):
    ec = get_ecommerce_demo()
    onto = ec["ontology"]
    store = SQLiteStorageAdapter(str(tmp_path / "fw.db"))
    llm = SymbolicOnlyLLMAdapter()
    fw = FlywheelLoop(onto, llm, storage_port=store)
    engine = DualBrainEngine(onto, llm)

    # 1. Single feedback must NEVER leak identifier fields (order_id / sku_id)
    r_dummy = Rule(id="R_SUB", name="Dummy", domain="ecommerce", precondition="订单总额 > 100", body="Check risk")
    engine.compile_rules([r_dummy])
    run1 = engine.audit(ec["records"][0], [r_dummy])
    fb1 = GroundTruthFeedback(run_id=run1.run_id, record_id="ORD-001", truth_decision="FAIL", reason="Missed risk", missed_rule_hint="risk")
    prop1 = fw.record_feedback(run1, fb1, [r_dummy])
    assert prop1 is not None
    assert "ORD-001" not in prop1.suggested_rule["precondition"]
    assert "SKU-A" not in prop1.suggested_rule["precondition"]
    assert prop1.mode == "HEURISTIC_DRAFT"

    # L4 Precedent must be persisted and retrievable
    assert len(store.list_precedents("ecommerce")) == 1
    fg1 = FactExtractor(onto).extract(ec["records"][0])
    recalled = fw.retrieve_precedents(fg1, top_k=2)
    assert len(recalled) == 1
    assert "Order.order_id" not in recalled[0]["features"]

    # 2. L2 Contrastive Batch Mining across multiple missed cases
    runs_batch = []
    fbs_batch = []
    for rec_idx in (1, 5):  # ORD-002 (6200) and ORD-006 (1800) vs ORD-001 (600, PASS)
        r_run = engine.audit(ec["records"][rec_idx], [r_dummy])
        runs_batch.append(r_run)
        fbs_batch.append(
            GroundTruthFeedback(
                run_id=r_run.run_id,
                record_id=r_run.record_id,
                truth_decision="FAIL",
                reason="High amount missed",
                missed_rule_hint="High amount",
            )
        )
    batch_props = fw.evolve_batch(
        runs_batch,
        fbs_batch,
        [r_dummy],
        [ec["records"][0], ec["records"][1], ec["records"][5]],
        labeled_truths={"ORD-001": "PASS", "ORD-002": "FAIL", "ORD-006": "FAIL"},
        min_support=2,
    )
    assert batch_props
    assert batch_props[0].mode == "CONTRASTIVE_MINED"
    assert batch_props[0].backtest_report["potential_regressions"] == 0

    # 3. L3 Semantic-to-Symbolic Distillation: compile an L2 rule into 0ms L1 check
    l2_rule = Rule(
        id="R_DISTILL_TEST",
        name="Cross-city ID check",
        domain="ecommerce",
        precondition="订单总额 > 100",
        check="",
        body="Verify identity when shipping city differs from reg city.",
        severity="FAIL",
    )
    labeled_samples = [
        (ec["records"][0], "PASS"),  # Shanghai == Shanghai
        (ec["records"][1], "PASS"),  # Beijing == Beijing
        (ec["records"][2], "FAIL"),  # Shenzhen != Hangzhou
        ({"record_id": "ORD-X1", "order": {"order_id": "ORD-X1", "total_amount": 300, "user_type": "returning", "shipping_city": "Chengdu", "reg_city": "Wuhan"}}, "FAIL"),
    ]
    distill_prop = fw.propose_distillation(l2_rule, labeled_samples, min_samples=4, min_agreement=0.95)
    assert distill_prop is not None
    assert distill_prop.kind == "DISTILL_TO_SYMBOLIC"
    assert distill_prop.mode == "DISTILLED"

    updated = fw.adopt_proposal(distill_prop, [l2_rule])
    assert updated[0].check != ""
    res_after = DualBrainEngine(onto, SymbolicOnlyLLMAdapter()).audit(ec["records"][2], updated)
    assert "R_DISTILL_TEST" in res_after.left_brain_resolved_rules
    assert res_after.overall_decision == "FAIL"


def test_ecommerce_order_6_of_6_and_cli_benchmark(capsys):
    ec = get_ecommerce_demo()
    engine = DualBrainEngine(ec["ontology"], SymbolicOnlyLLMAdapter())
    engine.compile_rules(ec["rules"])

    actual = {}
    for rec in ec["records"]:
        res = engine.audit(rec, ec["rules"])
        actual[res.record_id] = res.overall_decision

    assert actual == ec["labeled_truths"]

    rc = cli_main(["benchmark", "--domain", "ecommerce"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "ecommerce" in out
    assert "LLM Workload Reduction" in out
