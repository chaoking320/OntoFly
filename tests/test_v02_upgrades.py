"""Tests for OntoFly v0.2.0 upgrades: parentheses AST, L1 symbolic, flywheel regression, domain packs, and benchmark."""

from pathlib import Path

from ontofly.adapters.standalone import HeuristicLLMAdapter, PlainTextParserAdapter
from ontofly.cli import main as cli_main
from ontofly.core.ast_engine import PredicateCompiler, TriState, evaluate_ast
from ontofly.core.dual_brain import DualBrainEngine
from ontofly.core.fact_graph import FactExtractor
from ontofly.core.flywheel import FlywheelLoop, GroundTruthFeedback
from ontofly.core.pack import load_domain_pack
from ontofly.demos import get_expense_demo


def test_parentheses_and_not_grouping_in_ast():
    demo = get_expense_demo()
    onto = demo["ontology"]
    compiler = PredicateCompiler(onto)
    extractor = FactExtractor(onto)

    fg_vn = extractor.extract(demo["records"][0])
    ast = compiler.compile("出差国家 = 越南 AND (费用类别 = Meal OR 报销总金额 > 1000)")
    assert evaluate_ast(ast, fg_vn) is TriState.TRUE

    ast_not = compiler.compile("NOT (出差国家 = China OR 费用类别 = Meal)")
    assert evaluate_ast(ast_not, fg_vn) is TriState.TRUE


def test_l1_symbolic_left_brain_resolution_and_metrics():
    demo = get_expense_demo()
    onto = demo["ontology"]
    rules = demo["rules"]
    engine = DualBrainEngine(onto, HeuristicLLMAdapter(), PlainTextParserAdapter())
    engine.compile_rules(rules)

    # EXP-2026-003 has Hotel=1600 (> 1500), duplicate invoice, and sum mismatch
    res = engine.audit(demo["records"][2], rules)
    assert res.overall_decision == "FAIL"
    assert "R_EXP_05" in res.left_brain_resolved_rules
    r5_item = next(it for it in res.item_results if it.rule_id == "R_EXP_05")
    assert r5_item.resolved_by == "LEFT_BRAIN_SYMBOLIC"
    assert r5_item.decision == "FAILED"
    assert res.metrics["llm_reduction_pct"] > 0


def test_flywheel_grounded_proposal_and_regression_backtest():
    demo = get_expense_demo()
    onto = demo["ontology"]
    rules = demo["rules"]
    llm = HeuristicLLMAdapter()
    engine = DualBrainEngine(onto, llm, PlainTextParserAdapter())
    engine.compile_rules(rules)

    # Audit EXP-2026-002 (Domestic Meal) and submit FAIL feedback
    run2 = engine.audit(demo["records"][1], rules)
    fw = FlywheelLoop(onto, llm)
    fb = GroundTruthFeedback(
        run_id=run2.run_id,
        record_id="EXP-2026-002",
        truth_decision="FAIL",
        reason="Domestic meal exceeded 200/day without itemized breakdown.",
        missed_rule_hint="Domestic meal > 200 requires itemized receipt",
    )
    prop = fw.record_feedback(run2, fb, rules)
    assert prop is not None
    # Grounded in EXP-2026-002's China/Meal facts, NOT Vietnam!
    assert "China" in prop.suggested_rule["precondition"]

    bt = fw.backtest_proposal(prop, demo["records"], labeled_truths=demo["labeled_truths"])
    assert "potential_regressions" in bt
    assert bt["total_historical"] == len(demo["records"])

    alias_patches = fw.suggest_alias_patches(rules)
    assert len(alias_patches) == 1
    assert alias_patches[0].kind == "ALIAS_SUGGESTION"


def test_declarative_agent_guardrail_pack_and_cli_benchmark(capsys):
    pack_path = Path(__file__).resolve().parents[1] / "examples" / "agent_guardrail_pack.json"
    pack = load_domain_pack(pack_path)
    assert pack["domain"] == "agent_guardrail"
    assert len(pack["rules"]) == 3

    engine = DualBrainEngine(pack["ontology"], HeuristicLLMAdapter(), PlainTextParserAdapter())
    engine.compile_rules(pack["rules"])

    res_block = engine.audit(pack["records"][0], pack["rules"])
    assert res_block.overall_decision == "FAIL"
    assert "R_AG_01" in res_block.left_brain_resolved_rules

    rc = cli_main(["benchmark", "--domain", "expense"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "OntoFly Benchmark" in out
    assert "LLM Workload Reduction" in out
