"""Zero-dependency Model Context Protocol (MCP) stdio server for OntoFly."""

from __future__ import annotations

import json
import sys
from typing import Any, TextIO

from .studio.server import StudioState

MCP_PROTOCOL_VERSION = "2024-11-05"

TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "ontofly_get_ontology",
        "description": (
            "Inspect the active OntoFly lightweight ontology (entities, aliases, relations, "
            "deterministic constraints) and rule AST mapping coverage."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "domain": {
                    "type": "string",
                    "description": "Optional domain to switch to (e.g. expense, workorder, agent_guardrail).",
                }
            },
        },
    },
    {
        "name": "ontofly_compile_precondition",
        "description": (
            "Compile a natural-language rule precondition into a 3-valued AST and check whether "
            "all phrases map cleanly to the ontology (or degrade safely to UNKNOWN)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "precondition": {
                    "type": "string",
                    "description": "Natural-language precondition (supports CN/EN, AND/OR/NOT, parentheses).",
                }
            },
            "required": ["precondition"],
        },
    },
    {
        "name": "ontofly_audit",
        "description": (
            "Run the OntoFly Dual-Brain guardrail audit on a JSON record: 0ms 3-valued AST pruning, "
            "L1 symbolic checks, deterministic cross-field constraints, and Right-Brain LLM audit."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "record": {
                    "type": "object",
                    "description": "Structured JSON payload (e.g. expense report, work order, or agent tool call).",
                },
                "domain": {
                    "type": "string",
                    "description": "Optional domain override before auditing.",
                },
            },
            "required": ["record"],
        },
    },
    {
        "name": "ontofly_submit_feedback",
        "description": (
            "Submit human/ground-truth feedback for an audit run_id to spin the Flywheel: "
            "diffs AI vs truth, proposes a grounded rule fix/draft, and runs historical backtest."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string", "description": "The run_id returned by ontofly_audit."},
                "truth_decision": {
                    "type": "string",
                    "enum": ["PASS", "FAIL"],
                    "description": "Ground-truth human verdict.",
                },
                "reason": {"type": "string", "description": "Explanation of why AI differed from ground truth."},
                "missed_rule_hint": {"type": "string", "description": "Optional hint for rule generation."},
            },
            "required": ["run_id", "truth_decision", "reason"],
        },
    },
]


class MCPServer:
    """Stateless-transport JSON-RPC 2.0 MCP server backed by StudioState."""

    def __init__(
        self,
        domain: str = "expense",
        pack_path: str | None = None,
        db_path: str = ":memory:",
    ) -> None:
        self.state = StudioState(initial_domain=domain, db_path=db_path, pack_path=pack_path)

    def handle_request(self, req: Any) -> dict[str, Any] | None:
        if not isinstance(req, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: JSON-RPC payload must be an object"},
            }
        method = req.get("method", "")
        req_id = req.get("id")
        params = req.get("params") or {}

        # Notifications have no id and expect no response
        if req_id is None:
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "ontofly", "version": "0.7.0"},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SPEC}}

        if method == "tools/call":
            name = params.get("name", "")
            args = params.get("arguments") or {}
            try:
                payload = self._call_tool(name, args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"error": str(exc)}, ensure_ascii=False)}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def _call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "ontofly_get_ontology":
            if args.get("domain"):
                self.state.switch_domain(str(args["domain"]))
            snap = self.state.get_snapshot()
            return {
                "domain": snap["current_domain"],
                "available_domains": snap["available_domains"],
                "coverage": snap["coverage"],
                "ontology": snap["ontology"],
            }

        if name == "ontofly_compile_precondition":
            return self.state.compile_precondition(str(args.get("precondition", "")))

        if name == "ontofly_audit":
            if args.get("domain"):
                self.state.switch_domain(str(args["domain"]))
            record = args.get("record")
            if not isinstance(record, dict):
                raise ValueError("`record` must be a JSON object.")
            return self.state.run_audit(record)

        if name == "ontofly_submit_feedback":
            fb_res = self.state.submit_feedback(
                run_id=str(args["run_id"]),
                truth_decision=str(args["truth_decision"]),
                reason=str(args.get("reason", "")),
                hint=str(args.get("missed_rule_hint", "")),
            )
            prop = fb_res.get("proposal")
            if prop and prop.get("proposal_id"):
                bt = self.state.backtest_proposal(prop["proposal_id"])
                return {"matched": False, "proposal": bt["proposal"], "backtest_report": bt["report"]}
            return fb_res

        raise ValueError(f"Unknown tool: {name}")


def serve_mcp(
    domain: str = "expense",
    pack_path: str | None = None,
    db_path: str = ":memory:",
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> None:
    """Run the newline-delimited JSON-RPC MCP stdio loop."""
    in_stream = stdin or sys.stdin
    out_stream = stdout or sys.stdout
    server = MCPServer(domain=domain, pack_path=pack_path, db_path=db_path)

    for raw_line in in_stream:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            out_stream.write(json.dumps(err, ensure_ascii=False) + "\n")
            out_stream.flush()
            continue

        resp = server.handle_request(req)
        if resp is not None:
            out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
            out_stream.flush()
