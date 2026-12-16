"""Tests for lightweight ontology, 3-valued AST, constraints, bindings, and SQLite versioning."""

from ontofly.adapters.standalone import SQLiteStorageAdapter
from ontofly.core.ast_engine import PredicateCompiler, TriState, evaluate_ast
from ontofly.core.binding import BindingIndex
from ontofly.core.dual_brain import Rule
from ontofly.core.fact_graph import ConstraintEngine, FactExtractor
from ontofly.demos import get_expense_demo


def test_alias_resolution_and_value_normalization():
    demo = get_expense_demo()
    onto = demo["ontology"]

    assert onto.resolve_phrase("出差国家") == ("ExpenseReport", "country")
    assert onto.normalize_value("ExpenseReport", "country", "VN") == "Vietnam"
    assert onto.normalize_value("ExpenseReport", "country", "越南") == "Vietnam"


def test_three_valued_ast_conservative_passthrough():
    demo = get_expense_demo()
    onto = demo["ontology"]
    compiler = PredicateCompiler(onto)
    extractor = FactExtractor(onto)

    # Record 1 is Vietnam + Hotel
    fg_vn = extractor.extract(demo["records"][0])

    ast_vn = compiler.compile("出差国家 = 越南 AND 费用类别 = Hotel")
    assert evaluate_ast(ast_vn, fg_vn) is TriState.TRUE

    ast_cn = compiler.compile("出差国家 = China AND 费用类别 = Meal")
    assert evaluate_ast(ast_cn, fg_vn) is TriState.FALSE

    # Unmapped phrase must degrade to UNKNOWN (never FALSE)
    ast_unmapped = compiler.compile("打车时段 = 周末")
    assert evaluate_ast(ast_unmapped, fg_vn) is TriState.UNKNOWN

    # Missing field in FactGraph must also degrade to UNKNOWN
    ast_missing = compiler.compile("职级 = VP")
    assert evaluate_ast(ast_missing, fg_vn) is TriState.UNKNOWN


def test_deterministic_constraints_sum_and_unique():
    demo = get_expense_demo()
    onto = demo["ontology"]
    extractor = FactExtractor(onto)
    ce = ConstraintEngine(onto)

    bad_record = {
        "record_id": "EXP-BAD",
        "header": {"dest_country": "CN", "total_amount": 500},
        "lines": [{"category": "meal", "amount": 500}],
        "invoices": [
            {"invoice_no": "INV-DUP", "amount": 200},
            {"invoice_no": "INV-DUP", "amount": 200},
        ],
    }
    fg = extractor.extract(bad_record)
    findings = {f["id"]: f for f in ce.run(fg)}
    assert findings["C_INV_SUM"]["status"] == "FAILED"
    assert findings["C_INV_DUP"]["status"] == "FAILED"


def test_binding_coverage_impact_and_sqlite_rollback():
    demo = get_expense_demo()
    onto = demo["ontology"]
    rules: list[Rule] = demo["rules"]
    compiler = PredicateCompiler(onto)
    for r in rules:
        r.compile(compiler)

    idx = BindingIndex(rules)
    cov = idx.coverage_report()
    assert cov["unmapped_count"] == 1
    assert "打车时段" in cov["unmapped_phrases"]
    assert "R_EXP_01" in idx.impact_analysis("ExpenseReport", "country")

    # SQLite storage versioning & rollback
    store = SQLiteStorageAdapter(":memory:")
    v1 = store.save_ontology(onto)
    assert v1 == 1
    v2 = onto.add_alias("ExpenseReport", "country", "出差目的地")
    store.save_ontology(onto)
    assert store.list_ontology_versions("expense") == [1, 2]

    rolled = store.rollback_ontology("expense", 1)
    assert rolled is not None
    assert rolled.version == 3
    assert "出差目的地" not in rolled.entities["ExpenseReport"].properties["country"].aliases
