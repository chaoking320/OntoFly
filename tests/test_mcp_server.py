"""Tests for the zero-dependency OntoFly MCP stdio server."""

import json

from ontofly.mcp_server import MCPServer


def test_mcp_server_initialize_list_and_call_tools():
    srv = MCPServer(domain="expense")

    init_resp = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "ontofly"
    assert init_resp["result"]["serverInfo"]["version"] == "0.7.0"

    # Notification should return None
    assert srv.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    tools_resp = srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert tools_resp is not None
    tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
    assert tool_names == {
        "ontofly_get_ontology",
        "ontofly_compile_precondition",
        "ontofly_audit",
        "ontofly_submit_feedback",
    }

    # 1. Inspect ontology
    onto_resp = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "ontofly_get_ontology", "arguments": {"domain": "expense"}},
        }
    )
    assert onto_resp is not None and onto_resp["result"]["isError"] is False
    onto_data = json.loads(onto_resp["result"]["content"][0]["text"])
    assert onto_data["domain"] == "expense"

    # 2. Compile precondition
    comp_resp = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "ontofly_compile_precondition",
                "arguments": {"precondition": "Country = Vietnam AND Category = Hotel"},
            },
        }
    )
    assert comp_resp is not None and comp_resp["result"]["isError"] is False
    comp_data = json.loads(comp_resp["result"]["content"][0]["text"])
    assert all(leaf["mapped"] for leaf in comp_data["leaves"])

    # 3. Audit record + 4. Submit feedback
    audit_resp = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "ontofly_audit",
                "arguments": {
                    "record": {
                        "record_id": "EXP-MCP-1",
                        "header": {"dest_country": "CN", "total_amount": 320, "trip_days": 2},
                        "lines": [{"category": "meal", "amount": 320}],
                        "invoices": [{"invoice_no": "INV-M1", "amount": 320}],
                        "remark": "Client lunch",
                    }
                },
            },
        }
    )
    assert audit_resp is not None and audit_resp["result"]["isError"] is False
    audit_data = json.loads(audit_resp["result"]["content"][0]["text"])
    run_id = audit_data["run_id"]

    fb_resp = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "ontofly_submit_feedback",
                "arguments": {
                    "run_id": run_id,
                    "truth_decision": "FAIL",
                    "reason": "Missing itemized receipt breakdown",
                },
            },
        }
    )
    assert fb_resp is not None and fb_resp["result"]["isError"] is False
    fb_data = json.loads(fb_resp["result"]["content"][0]["text"])
    assert fb_data["matched"] is False
    assert fb_data["proposal"]["status"] == "BACKTESTED"
