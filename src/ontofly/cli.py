"""Command-line interface for OntoFly (`ontofly demo` / `ontofly serve` / `ontofly benchmark`)."""

from __future__ import annotations

import argparse
import sys

from .adapters.standalone import DemoMockLLMAdapter, OpenAICompatLLMAdapter, PlainTextParserAdapter
from .core.binding import BindingIndex
from .core.dual_brain import DualBrainEngine
from .core.flywheel import FlywheelLoop
from .core.pack import load_domain_pack
from .demos import get_ecommerce_demo, get_expense_demo, get_workorder_demo
from .mcp_server import serve_mcp
from .studio.server import serve_studio


def _load_source(domain: str, pack: str | None = None) -> dict:
    if pack:
        return load_domain_pack(pack)
    if domain == "ecommerce":
        return get_ecommerce_demo()
    return get_expense_demo() if domain == "expense" else get_workorder_demo()


def run_demo(domain: str, pack: str | None = None) -> int:
    demo = _load_source(domain, pack)
    ontology = demo["ontology"]
    rules = demo["rules"]
    records = demo["records"]
    feedback = demo.get("feedback_sample")
    labeled_truths = demo.get("labeled_truths", {})

    openai_adapter = OpenAICompatLLMAdapter()
    llm = openai_adapter if openai_adapter.api_key else DemoMockLLMAdapter()
    engine = DualBrainEngine(ontology=ontology, llm_port=llm, parser_port=PlainTextParserAdapter())
    engine.compile_rules(rules)
    bindings = BindingIndex(rules)
    cov = bindings.coverage_report()

    mode_label = f"openai_compat ({openai_adapter.model})" if openai_adapter.api_key else "demo_stub (set OPENAI_API_KEY for real LLM)"
    print(f"=== OntoFly Demo: domain={ontology.domain} (ontology v{ontology.version}) | llm={mode_label} ===")
    print(f"[1] Compiled {len(rules)} rules | Coverage: {cov['coverage_pct']}% | Unmapped: {cov['unmapped_phrases']}")

    last_run = None
    for rec in records:
        res = engine.audit(rec, rules)
        if feedback and res.record_id == feedback.record_id:
            last_run = res
        elif last_run is None:
            last_run = res
        print(
            f"[2] Record {res.record_id}: decision={res.overall_decision} | "
            f"pruned={res.left_brain_pruned_rules} | l1_resolved={res.left_brain_resolved_rules} | "
            f"unknown(safe)={res.left_brain_unknown_rules} | llm_saved={res.metrics.get('llm_reduction_pct', 0)}% | "
            f"{res.elapsed_ms}ms"
        )

    if last_run is not None and feedback is not None:
        flywheel = FlywheelLoop(ontology=ontology, llm_port=llm)
        feedback.run_id = last_run.run_id
        proposal = flywheel.record_feedback(last_run, feedback, rules)
        if proposal:
            print(f"[3] Flywheel Proposal ({proposal.diff_tag}): {proposal.summary}")
            bt = flywheel.backtest_proposal(proposal, records, labeled_truths=labeled_truths)
            print(
                f"[4] Backtest: matched={bt['matched_count']}/{bt['total_historical']}, "
                f"regressions={bt.get('potential_regressions', 0)}, all_mapped={bt['all_mapped']}"
            )
            updated_rules = flywheel.adopt_proposal(proposal, rules)
            print(f"[5] Adopted! Active rules: {len(rules)} -> {len(updated_rules)}")
    return 0


def run_benchmark(domain: str, pack: str | None = None) -> int:
    demo = _load_source(domain, pack)
    ontology = demo["ontology"]
    rules = demo["rules"]
    records = demo["records"]

    engine = DualBrainEngine(ontology=ontology, llm_port=DemoMockLLMAdapter(), parser_port=PlainTextParserAdapter())
    engine.compile_rules(rules)

    total_rules = sum(1 for r in rules if r.enabled)
    naive_llm_evals = total_rules * len(records)
    ontofly_llm_evals = 0
    l1_resolved = 0
    pruned = 0
    math_caught = 0
    total_ms = 0.0

    for rec in records:
        res = engine.audit(rec, rules)
        ontofly_llm_evals += res.metrics.get("right_brain_count", 0)
        l1_resolved += res.metrics.get("left_resolved_count", 0)
        pruned += res.metrics.get("pruned_count", 0)
        math_caught += sum(1 for f in res.precheck_findings if f.get("status") == "FAILED")
        total_ms += res.elapsed_ms

    reduction = round(((naive_llm_evals - ontofly_llm_evals) / naive_llm_evals) * 100.0, 1) if naive_llm_evals else 0.0

    print(f"=== OntoFly Benchmark: domain={ontology.domain} ({len(records)} records x {total_rules} rules) ===")
    print(f"{'Metric':<34} | {'Naive All-LLM':<16} | {'OntoFly Dual-Brain':<20}")
    print("-" * 76)
    print(f"{'Rule Evaluations Sent to LLM':<34} | {naive_llm_evals:<16} | {ontofly_llm_evals:<20}")
    print(f"{'LLM Workload Reduction':<34} | {'0.0%':<16} | {str(reduction) + '%':<20}")
    print(f"{'0ms Left-Brain Pruned (FALSE)':<34} | {'0':<16} | {pruned:<20}")
    print(f"{'0ms Left-Brain L1 Symbolic':<34} | {'0':<16} | {l1_resolved:<20}")
    print(f"{'Deterministic Constraint Traps':<34} | {'Unreliable':<16} | {math_caught:<20}")
    print(f"{'Total Local Execution Time':<34} | {'N/A':<16} | {f'{total_ms:.2f} ms':<20}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ontofly", description="OntoFly Knowledge Flywheel CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run a built-in end-to-end demo walkthrough")
    p_demo.add_argument("--domain", choices=["expense", "workorder", "ecommerce"], default="expense")
    p_demo.add_argument("--pack", default=None, help="Path to a JSON/YAML domain pack")

    p_serve = sub.add_parser("serve", help="Launch the built-in OntoFly Studio Web UI")
    p_serve.add_argument("--domain", default="ecommerce")
    p_serve.add_argument("--pack", default=None, help="Optional JSON/YAML domain pack to load")
    p_serve.add_argument("--db", default=":memory:", help="SQLite DB path (default :memory:)")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--public-demo", action="store_true", help="Enable shared public-demo SSRF protections")

    p_bench = sub.add_parser("benchmark", help="Compare Naive All-LLM vs OntoFly Dual-Brain")
    p_bench.add_argument("--domain", choices=["expense", "workorder", "ecommerce"], default="expense")
    p_bench.add_argument("--pack", default=None, help="Path to a JSON/YAML domain pack")

    p_mcp = sub.add_parser("mcp", help="Run the built-in zero-dependency MCP stdio server")
    p_mcp.add_argument("--domain", default="expense")
    p_mcp.add_argument("--pack", default=None, help="Optional JSON/YAML domain pack to load")
    p_mcp.add_argument("--db", default=":memory:", help="SQLite DB path (default :memory:)")

    args = parser.parse_args(argv)
    if args.command == "demo":
        return run_demo(args.domain, pack=args.pack)
    if args.command == "serve":
        serve_studio(
            host=args.host,
            port=args.port,
            domain=args.domain,
            db_path=args.db,
            pack_path=args.pack,
            public_demo=True if args.public_demo else None,
        )
        return 0
    if args.command == "benchmark":
        return run_benchmark(args.domain, pack=args.pack)
    if args.command == "mcp":
        serve_mcp(domain=args.domain, pack_path=args.pack, db_path=args.db)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
