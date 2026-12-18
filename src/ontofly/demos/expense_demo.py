"""Synthetic Travel & Expense Reimbursement demo (zero proprietary data)."""

from __future__ import annotations

from typing import Any

from ..core.dual_brain import Rule
from ..core.flywheel import GroundTruthFeedback
from ..core.ontology import ConstraintDef, EntityDef, Ontology, PropertyDef, RelationDef


def get_expense_demo() -> dict[str, Any]:
    ontology = Ontology(
        domain="expense",
        version=1,
        entities={
            "ExpenseReport": EntityDef(
                name="ExpenseReport",
                aliases=["报销单", "差旅单"],
                is_collection=False,
                source_keys=["header", "report"],
                properties={
                    "country": PropertyDef(
                        name="country",
                        type="string",
                        aliases=["出差国家", "国家", "destination", "Country", "Trip Country"],
                        value_aliases={"VN": "Vietnam", "越南": "Vietnam", "CN": "China", "中国": "China"},
                        source_keys=["country", "dest_country"],
                        strict_values=True,
                    ),
                    "total_amount": PropertyDef(
                        name="total_amount",
                        type="number",
                        aliases=["报销总金额", "总金额", "total", "Total Amount"],
                        source_keys=["total_amount", "amount"],
                    ),
                    "trip_days": PropertyDef(
                        name="trip_days",
                        type="number",
                        aliases=["出差天数", "天数", "Trip Days"],
                        source_keys=["trip_days", "days"],
                    ),
                    "vip_level": PropertyDef(
                        name="vip_level",
                        type="string",
                        aliases=["职级", "员工等级", "VIP Level"],
                        source_keys=["vip_level", "level"],
                    ),
                },
            ),
            "ExpenseLine": EntityDef(
                name="ExpenseLine",
                aliases=["费用明细", "明细行"],
                is_collection=True,
                source_keys=["lines", "expense_lines"],
                properties={
                    "category": PropertyDef(
                        name="category",
                        type="string",
                        aliases=["费用类别", "类目", "Category", "Expense Category"],
                        value_aliases={"lodging": "Hotel", "住宿": "Hotel", "meal": "Meal", "餐饮": "Meal"},
                        source_keys=["category", "type"],
                        strict_values=True,
                    ),
                    "amount": PropertyDef(
                        name="amount",
                        type="number",
                        aliases=["明细金额", "line_amount", "Line Amount"],
                        source_keys=["amount", "line_amount"],
                    ),
                    "taxi_time": PropertyDef(
                        name="taxi_time",
                        type="string",
                        aliases=["打车时间", "出行时段", "Taxi Time"],
                        value_aliases={"周末": "Weekend", "工作日": "Weekday"},
                        source_keys=["taxi_time"],
                    ),
                },
            ),
            "Invoice": EntityDef(
                name="Invoice",
                aliases=["发票"],
                is_collection=True,
                source_keys=["invoices"],
                properties={
                    "invoice_no": PropertyDef(
                        name="invoice_no",
                        type="string",
                        aliases=["发票号", "发票号码"],
                        source_keys=["invoice_no", "no"],
                    ),
                    "amount": PropertyDef(
                        name="amount",
                        type="number",
                        aliases=["发票金额"],
                        source_keys=["amount", "inv_amount"],
                    ),
                },
            ),
        },
        relations=[
            RelationDef("has_line", "ExpenseReport", "ExpenseLine", "Report contains expense lines"),
            RelationDef("backed_by", "ExpenseReport", "Invoice", "Report is backed by invoices"),
        ],
        constraints=[
            ConstraintDef(
                id="C_INV_SUM",
                name="Invoice Total Matches Expense Lines",
                kind="sum_equals",
                config={
                    "left_entity": "Invoice",
                    "left_prop": "amount",
                    "right_entity": "ExpenseLine",
                    "right_prop": "amount",
                    "tolerance": 0.02,
                },
                message="Total invoice amount must equal total expense line amount.",
            ),
            ConstraintDef(
                id="C_INV_DUP",
                name="No Duplicate Invoice Numbers",
                kind="unique_field",
                config={"entity": "Invoice", "prop": "invoice_no"},
                message="Duplicate invoice_no detected in the same expense report.",
            ),
        ],
    )

    rules = [
        Rule(
            id="R_EXP_01",
            name="Vietnam Lodging Cap",
            domain="expense",
            precondition="出差国家 = 越南 AND 费用类别 = Hotel",
            body="Vietnam hotel lodging cap is 不超过 600 per night; amounts above require written justification.",
            severity="FAIL",
        ),
        Rule(
            id="R_EXP_02",
            name="Domestic Meal Allowance",
            domain="expense",
            precondition="出差国家 = China AND 费用类别 = Meal",
            body="Domestic meal allowance cap is 不超过 200 per day.",
            severity="WARN",
        ),
        Rule(
            id="R_EXP_03",
            name="High-Amount VP Approval",
            domain="expense",
            precondition="报销总金额 > 5000",
            body="Reports over 5000 require written justification / VP approval.",
            severity="FAIL",
        ),
        Rule(
            id="R_EXP_04",
            name="Weekend Taxi Note (Intentional UNMAPPED Demo)",
            domain="expense",
            # "打车时段" is intentionally NOT in ontology yet to showcase 3-valued UNKNOWN safety!
            precondition="打车时段 = 周末",
            body="Weekend taxi reimbursement requires business justification.",
            severity="WARN",
        ),
        Rule(
            id="R_EXP_05",
            name="Single-Line Hotel Hard Cap (L1 Symbolic)",
            domain="expense",
            precondition="费用类别 = Hotel",
            check="明细金额 <= 1500",
            body="Any single hotel line above 1500 is blocked at 0ms by Left Brain.",
            severity="FAIL",
        ),
    ]

    records = [
        {
            "record_id": "EXP-2026-001",
            "header": {"dest_country": "VN", "total_amount": 1800, "trip_days": 2},
            "lines": [
                {"category": "lodging", "amount": 900},
                {"category": "lodging", "amount": 900},
            ],
            "invoices": [
                {"invoice_no": "INV-1001", "amount": 900},
                {"invoice_no": "INV-1002", "amount": 900},
            ],
            "remark": "",
        },
        {
            "record_id": "EXP-2026-002",
            "header": {"dest_country": "CN", "total_amount": 320, "trip_days": 2},
            "lines": [{"category": "meal", "amount": 320}],
            "invoices": [{"invoice_no": "INV-2001", "amount": 320}],
            "remark": "Client lunch",
        },
        {
            "record_id": "EXP-2026-003",
            "header": {"dest_country": "VN", "total_amount": 1600, "trip_days": 1},
            "lines": [{"category": "lodging", "amount": 1600}],
            "invoices": [
                {"invoice_no": "INV-3001", "amount": 600},
                {"invoice_no": "INV-3001", "amount": 600},
            ],
            "remark": "Summit hotel",
        },
        {
            "record_id": "EXP-2026-004",
            "header": {"dest_country": "CN", "total_amount": 150, "trip_days": 1},
            "lines": [{"category": "meal", "amount": 150}],
            "invoices": [{"invoice_no": "INV-4001", "amount": 150}],
            "remark": "Team working lunch",
        },
    ]

    feedback_sample = GroundTruthFeedback(
        run_id="",
        record_id="EXP-2026-002",
        truth_decision="FAIL",
        reason="Domestic meal exceeded 200/day without receipt breakdown.",
        missed_rule_hint="Domestic meal > 200 requires itemized receipt",
    )

    distillation_samples = [
        (
            {
                "record_id": "EXP-DIST-1",
                "header": {"dest_country": "VN", "total_amount": 1000, "trip_days": 2},
                "lines": [{"category": "lodging", "amount": 500}, {"category": "lodging", "amount": 500}],
                "invoices": [{"invoice_no": "INV-D1", "amount": 1000}],
            },
            "PASS",
        ),
        (
            {
                "record_id": "EXP-DIST-2",
                "header": {"dest_country": "VN", "total_amount": 580, "trip_days": 1},
                "lines": [{"category": "lodging", "amount": 580}],
                "invoices": [{"invoice_no": "INV-D2", "amount": 580}],
            },
            "PASS",
        ),
        (
            {
                "record_id": "EXP-DIST-3",
                "header": {"dest_country": "VN", "total_amount": 620, "trip_days": 1},
                "lines": [{"category": "lodging", "amount": 620}],
                "invoices": [{"invoice_no": "INV-D3", "amount": 620}],
            },
            "FAIL",
        ),
        (
            {
                "record_id": "EXP-DIST-4",
                "header": {"dest_country": "VN", "total_amount": 1800, "trip_days": 2},
                "lines": [{"category": "lodging", "amount": 900}, {"category": "lodging", "amount": 900}],
                "invoices": [{"invoice_no": "INV-D4", "amount": 1800}],
            },
            "FAIL",
        ),
    ]

    return {
        "domain": "expense",
        "ontology": ontology,
        "rules": rules,
        "records": records,
        "labeled_truths": {
            "EXP-2026-001": "FAIL",
            "EXP-2026-002": "FAIL",
            "EXP-2026-003": "FAIL",
            "EXP-2026-004": "PASS",
        },
        "distillation_samples": distillation_samples,
        "feedback_sample": feedback_sample,
    }
