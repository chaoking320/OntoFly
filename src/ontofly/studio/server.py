"""Zero-dependency HTTP server for the built-in OntoFly Studio UI."""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..adapters.standalone import (
    DemoMockLLMAdapter,
    OpenAICompatLLMAdapter,
    PlainTextParserAdapter,
    SQLiteStorageAdapter,
)
from ..core.ast_engine import PredicateCompiler, collect_leaves
from ..core.binding import BindingIndex
from ..core.dual_brain import AuditRunResult, DualBrainEngine, Rule
from ..core.flywheel import FlywheelLoop, GroundTruthFeedback, RuleProposal
from ..core.ontology import PropertyDef
from ..core.pack import load_domain_pack
from ..demos import get_ecommerce_demo, get_expense_demo, get_workorder_demo

_HTML_PATH = Path(__file__).parent / "index.html"
_FAVICON_SVG = (
    b"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 128 128'>"
    b"<rect x='4' y='4' width='120' height='120' rx='28' fill='#060913' stroke='#38bdf8' stroke-width='3'/>"
    b"<path d='M32 28 A46 46 0 0 1 104 46' fill='none' stroke='#38bdf8' stroke-width='6' stroke-linecap='round'/>"
    b"<path d='M106 80 A46 46 0 0 1 36 100' fill='none' stroke='#10b981' stroke-width='6' stroke-linecap='round'/>"
    b"<path d='M64 38 L88 80 L40 80 Z' fill='none' stroke='#818cf8' stroke-width='4'/>"
    b"<circle cx='64' cy='38' r='9' fill='#38bdf8'/>"
    b"<circle cx='88' cy='80' r='9' fill='#818cf8'/>"
    b"<circle cx='40' cy='80' r='9' fill='#10b981'/></svg>"
)
_DEFAULT_AGENT_PACK = Path(__file__).resolve().parents[3] / "examples" / "agent_guardrail_pack.json"


class StudioState:
    """Thread-safe in-memory + SQLite state backing the Studio UI."""

    def __init__(
        self,
        initial_domain: str = "expense",
        db_path: str = ":memory:",
        pack_path: str | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.storage = SQLiteStorageAdapter(db_path)
        openai_adapter = OpenAICompatLLMAdapter()
        self.llm_mode = "openai" if openai_adapter.api_key else "demo_stub"
        self.llm = openai_adapter if openai_adapter.api_key else DemoMockLLMAdapter()
        self.parser = PlainTextParserAdapter()
        self.domains: dict[str, dict[str, Any]] = {}
        self.runs: dict[str, list[AuditRunResult]] = {}
        self.proposals: dict[str, list[RuleProposal]] = {}

        self._pack_path = pack_path
        custom_domain = self._load_all_domains()
        if custom_domain:
            initial_domain = custom_domain
        self.current_domain = initial_domain if initial_domain in self.domains else "expense"

    def _load_all_domains(self) -> str | None:
        self.domains.clear()
        self.runs.clear()
        self.proposals.clear()
        self._register_domain_data(get_expense_demo())
        self._register_domain_data(get_workorder_demo())
        self._register_domain_data(get_ecommerce_demo())
        if _DEFAULT_AGENT_PACK.exists():
            self._register_domain_data(load_domain_pack(_DEFAULT_AGENT_PACK))
        if self._pack_path:
            custom_data = load_domain_pack(self._pack_path)
            self._register_domain_data(custom_data)
            return str(custom_data["domain"])
        return None

    def _register_domain_data(self, demo: dict[str, Any]) -> None:
        onto = demo["ontology"]
        name = onto.domain
        rules: list[Rule] = demo["rules"]
        engine = DualBrainEngine(onto, self.llm, self.parser)
        engine.compile_rules(rules)
        bindings = BindingIndex(rules)
        self.storage.save_ontology(onto)
        self.storage.save_rules(name, rules)
        self.domains[name] = {
            "ontology": onto,
            "rules": rules,
            "records": demo.get("records", []),
            "labeled_truths": demo.get("labeled_truths", {}),
            "engine": engine,
            "flywheel": FlywheelLoop(onto, self.llm),
            "bindings": bindings,
        }
        self.runs[name] = []
        self.proposals[name] = []

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            d = self.domains[self.current_domain]
            d["bindings"].rebuild(d["rules"])
            return {
                "current_domain": self.current_domain,
                "available_domains": list(self.domains.keys()),
                "llm_mode": self.llm_mode,
                "ontology": d["ontology"].to_dict(),
                "ontology_versions": self.storage.list_ontology_versions(self.current_domain),
                "coverage": d["bindings"].coverage_report(),
                "rules": [r.to_dict() for r in d["rules"]],
                "sample_records": d["records"],
                "runs": [r.to_dict() for r in self.runs[self.current_domain][-10:]],
                "proposals": [p.to_dict() for p in self.proposals[self.current_domain]],
                "precedents": [p.to_dict() for p in d["flywheel"].precedents[-20:]],
            }

    def switch_domain(self, domain: str) -> dict[str, Any]:
        with self._lock:
            if domain not in self.domains:
                raise ValueError(f"Unknown domain: {domain}")
            self.current_domain = domain
        return self.get_snapshot()

    def reset(self) -> dict[str, Any]:
        """Reset all demo domains, runs, and proposals back to initial state."""
        with self._lock:
            self._load_all_domains()
            if self.current_domain not in self.domains:
                self.current_domain = "expense"
        return self.get_snapshot()

    def add_alias(self, entity: str, prop: str, alias: str, value_alias: tuple[str, str] | None = None) -> dict[str, Any]:
        with self._lock:
            d = self.domains[self.current_domain]
            onto = d["ontology"]
            onto.add_alias(entity, prop, alias, value_alias=value_alias)
            self.storage.save_ontology(onto)
            d["engine"].update_ontology(onto)
            d["engine"].compile_rules(d["rules"])
            d["bindings"].rebuild(d["rules"])
        return self.get_snapshot()

    def add_property(
        self,
        entity: str,
        prop_name: str,
        prop_type: str = "string",
        aliases: list[str] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            d = self.domains[self.current_domain]
            onto = d["ontology"]
            onto.add_property(
                entity,
                PropertyDef(
                    name=prop_name,
                    type=prop_type,
                    aliases=list(aliases or []),
                    source_keys=[prop_name],
                ),
            )
            self.storage.save_ontology(onto)
            d["engine"].update_ontology(onto)
            d["engine"].compile_rules(d["rules"])
            d["bindings"].rebuild(d["rules"])
        return self.get_snapshot()

    def compile_precondition(self, precondition: str) -> dict[str, Any]:
        with self._lock:
            onto = self.domains[self.current_domain]["ontology"]
            ast = PredicateCompiler(onto).compile(precondition)
            leaves = [l.to_dict() for l in collect_leaves(ast)]
            return {"ast": ast.to_dict() if ast else None, "leaves": leaves}

    def run_audit(self, record: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            d = self.domains[self.current_domain]
            res = d["engine"].audit(record, d["rules"])
            self.runs[self.current_domain].append(res)
            self.storage.save_audit_run(res)
            return res.to_dict()

    def submit_feedback(self, run_id: str, truth_decision: str, reason: str, hint: str = "") -> dict[str, Any]:
        with self._lock:
            d = self.domains[self.current_domain]
            target_run = next((r for r in self.runs[self.current_domain] if r.run_id == run_id), None)
            if target_run is None:
                raise ValueError(f"Audit run not found: {run_id}")
            fb = GroundTruthFeedback(
                run_id=run_id,
                record_id=target_run.record_id,
                truth_decision=truth_decision,
                reason=reason,
                missed_rule_hint=hint,
            )
            prop = d["flywheel"].record_feedback(target_run, fb, d["rules"])
            if prop is None:
                return {"matched": True, "proposal": None}
            self.proposals[self.current_domain].append(prop)
            self.storage.save_proposal(self.current_domain, prop)
            return {"matched": False, "proposal": prop.to_dict()}

    def backtest_proposal(self, proposal_id: str) -> dict[str, Any]:
        with self._lock:
            d = self.domains[self.current_domain]
            prop = next((p for p in self.proposals[self.current_domain] if p.proposal_id == proposal_id), None)
            if prop is None:
                raise ValueError(f"Proposal not found: {proposal_id}")
            report = d["flywheel"].backtest_proposal(
                prop,
                d["records"],
                labeled_truths=d.get("labeled_truths"),
            )
            self.storage.save_proposal(self.current_domain, prop)
            return {"proposal": prop.to_dict(), "report": report}

    def adopt_proposal(self, proposal_id: str) -> dict[str, Any]:
        with self._lock:
            d = self.domains[self.current_domain]
            prop = next((p for p in self.proposals[self.current_domain] if p.proposal_id == proposal_id), None)
            if prop is None:
                raise ValueError(f"Proposal not found: {proposal_id}")
            d["rules"] = d["flywheel"].adopt_proposal(prop, d["rules"])
            d["bindings"].rebuild(d["rules"])
            self.storage.save_rules(self.current_domain, d["rules"])
            self.storage.save_proposal(self.current_domain, prop)
        return self.get_snapshot()


def create_studio_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    initial_domain: str = "expense",
    db_path: str = ":memory:",
    pack_path: str | None = None,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer hosting the OntoFly Studio SPA and APIs."""
    state = StudioState(initial_domain=initial_domain, db_path=db_path, pack_path=pack_path)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/" or self.path == "/index.html":
                html = _HTML_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if self.path == "/favicon.ico":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/svg+xml")
                self.send_header("Content-Length", str(len(_FAVICON_SVG)))
                self.end_headers()
                self.wfile.write(_FAVICON_SVG)
                return
            if self.path == "/api/state":
                self._send_json(state.get_snapshot())
                return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            try:
                body = self._read_json()
                if self.path == "/api/switch-domain":
                    self._send_json(state.switch_domain(body["domain"]))
                elif self.path == "/api/reset":
                    self._send_json(state.reset())
                elif self.path == "/api/ontology/alias":
                    va = tuple(body["value_alias"]) if body.get("value_alias") else None
                    self._send_json(state.add_alias(body["entity"], body["prop"], body["alias"], va))
                elif self.path == "/api/ontology/property":
                    self._send_json(
                        state.add_property(
                            body["entity"],
                            body["prop_name"],
                            body.get("prop_type", "string"),
                            body.get("aliases", []),
                        )
                    )
                elif self.path == "/api/compile":
                    self._send_json(state.compile_precondition(body.get("precondition", "")))
                elif self.path == "/api/audit":
                    self._send_json(state.run_audit(body["record"]))
                elif self.path == "/api/feedback":
                    self._send_json(
                        state.submit_feedback(
                            body["run_id"],
                            body["truth_decision"],
                            body.get("reason", ""),
                            body.get("missed_rule_hint", ""),
                        )
                    )
                elif self.path == "/api/proposals/backtest":
                    self._send_json(state.backtest_proposal(body["proposal_id"]))
                elif self.path == "/api/proposals/adopt":
                    self._send_json(state.adopt_proposal(body["proposal_id"]))
                else:
                    self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return ThreadingHTTPServer((host, port), Handler)


def serve_studio(
    host: str = "127.0.0.1",
    port: int = 8765,
    domain: str = "expense",
    db_path: str = ":memory:",
    pack_path: str | None = None,
) -> None:
    server = create_studio_server(
        host=host,
        port=port,
        initial_domain=domain,
        db_path=db_path,
        pack_path=pack_path,
    )
    print(f"OntoFly Studio running at http://{host}:{port} (domain={domain})")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
