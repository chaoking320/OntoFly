"""Tests for DualBrainEngine, FlywheelLoop, and Studio HTTP server."""

import json
import threading
import urllib.request

from ontofly.adapters.standalone import HeuristicLLMAdapter, PlainTextParserAdapter
from ontofly.core.dual_brain import DualBrainEngine
from ontofly.core.flywheel import FlywheelLoop
from ontofly.demos import get_expense_demo, get_workorder_demo
from ontofly.studio.server import create_studio_server


def test_dual_brain_and_flywheel_expense_and_workorder():
    for loader in (get_expense_demo, get_workorder_demo):
        demo = loader()
        onto = demo["ontology"]
        rules = demo["rules"]
        llm = HeuristicLLMAdapter()
        engine = DualBrainEngine(onto, llm, PlainTextParserAdapter())
        engine.compile_rules(rules)

        runs = [engine.audit(rec, rules) for rec in demo["records"]]
        assert len(runs) == len(demo["records"])
        assert runs[0].elapsed_ms >= 0

        # Run flywheel feedback on the target record
        target_fb = demo["feedback_sample"]
        target_run = next(r for r in runs if r.record_id == target_fb.record_id)
        target_fb.run_id = target_run.run_id

        fw = FlywheelLoop(onto, llm)
        prop = fw.record_feedback(target_run, target_fb, rules)
        assert prop is not None
        assert prop.diff_tag == "FALSE_NEGATIVE_MISSED"

        bt = fw.backtest_proposal(prop, demo["records"])
        assert bt["total_historical"] == len(demo["records"])

        updated = fw.adopt_proposal(prop, rules)
        assert prop.status == "ADOPTED"
        assert len(updated) >= len(rules)


def test_studio_http_server_endpoints():
    server = create_studio_server(host="127.0.0.1", port=0, initial_domain="expense")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/") as resp:
            assert resp.status == 200
            assert b"OntoFly Studio" in resp.read()

        with urllib.request.urlopen(f"{base}/api/state") as resp:
            state = json.loads(resp.read().decode("utf-8"))
            assert state["current_domain"] == "expense"
            assert state["coverage"]["unmapped_count"] == 1

        # Run audit via API
        req = urllib.request.Request(
            f"{base}/api/audit",
            data=json.dumps({"record": state["sample_records"][1]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            audit_res = json.loads(resp.read().decode("utf-8"))
            assert audit_res["record_id"] == "EXP-2026-002"
            run_id = audit_res["run_id"]

        # Hot-add alias via API and verify coverage reaches 100%
        req_alias = urllib.request.Request(
            f"{base}/api/ontology/alias",
            data=json.dumps(
                {"entity": "ExpenseReport", "prop": "country", "alias": "打车时段"}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_alias) as resp:
            new_state = json.loads(resp.read().decode("utf-8"))
            assert new_state["coverage"]["coverage_pct"] == 100.0

        # Submit feedback via API
        req_fb = urllib.request.Request(
            f"{base}/api/feedback",
            data=json.dumps(
                {"run_id": run_id, "truth_decision": "FAIL", "reason": "Receipt missing"}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_fb) as resp:
            fb_res = json.loads(resp.read().decode("utf-8"))
            assert fb_res["matched"] is False
            assert fb_res["proposal"]["status"] == "PENDING"
    finally:
        server.shutdown()
        server.server_close()
