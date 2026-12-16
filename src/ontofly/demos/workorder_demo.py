"""Synthetic Equipment Maintenance Work-Order demo (zero proprietary data)."""

from __future__ import annotations

from typing import Any

from ..core.dual_brain import Rule
from ..core.flywheel import GroundTruthFeedback
from ..core.ontology import ConstraintDef, EntityDef, Ontology, PropertyDef, RelationDef


def get_workorder_demo() -> dict[str, Any]:
    ontology = Ontology(
        domain="workorder",
        version=1,
        entities={
            "WorkOrder": EntityDef(
                name="WorkOrder",
                aliases=["工单", "维修单"],
                is_collection=False,
                source_keys=["order", "work_order"],
                properties={
                    "equipment_type": PropertyDef(
                        name="equipment_type",
                        type="string",
                        aliases=["设备类型", "机台类型", "Equipment Type"],
                        value_aliases={"furnace": "单晶炉", "dry_pump": "干泵"},
                        source_keys=["equipment_type", "eqp_type"],
                    ),
                    "fault_desc": PropertyDef(
                        name="fault_desc",
                        type="string",
                        aliases=["故障现象", "异常描述", "Fault Symptom"],
                        value_aliases={"大罐挂灰": "过滤罐挂灰", "pump_overheat": "干泵超温"},
                        source_keys=["fault_desc", "symptom"],
                    ),
                    "recurred_7d": PropertyDef(
                        name="recurred_7d",
                        type="boolean",
                        aliases=["7天复发", "短期复发", "Recurred 7D"],
                        source_keys=["recurred_7d"],
                    ),
                    "downtime_min": PropertyDef(
                        name="downtime_min",
                        type="number",
                        aliases=["停机时长", "停机分钟", "Downtime Min"],
                        source_keys=["downtime_min"],
                    ),
                },
            ),
            "Resolution": EntityDef(
                name="Resolution",
                aliases=["处理措施", "维修记录"],
                is_collection=False,
                source_keys=["resolution"],
                properties={
                    "action": PropertyDef(
                        name="action",
                        type="string",
                        aliases=["处置动作", "维修动作", "Resolution Action"],
                        source_keys=["action", "fix"],
                    ),
                },
            ),
        },
        relations=[
            RelationDef("resolved_by", "WorkOrder", "Resolution", "Work order resolved by action"),
        ],
        constraints=[
            ConstraintDef(
                id="C_WO_DOWNTIME",
                name="Long Downtime Requires Root Cause",
                kind="max_value",
                config={"entity": "WorkOrder", "prop": "downtime_min", "limit": 240},
                message="Downtime exceeded 240 minutes; escalate to senior engineer.",
            ),
        ],
    )

    rules = [
        Rule(
            id="R_WO_01",
            name="Filter Tank Ash Cleaning SOP",
            domain="workorder",
            precondition="设备类型 = 单晶炉 AND 故障现象 = 过滤罐挂灰",
            body="Must inspect filter tank seal and replace clogged mesh; reset-only is insufficient.",
            severity="WARN",
        ),
        Rule(
            id="R_WO_02",
            name="Dry Pump Overheat Inspection",
            domain="workorder",
            precondition="故障现象 = 干泵超温",
            body="Check cooling water flow and exhaust pressure; replace worn seal if recurred.",
            severity="FAIL",
        ),
        Rule(
            id="R_WO_03",
            name="7-Day Recurrence Escalation",
            domain="workorder",
            precondition="7天复发 = true",
            body="7-day recurring fault requires root-cause justification and component replacement.",
            severity="FAIL",
        ),
    ]

    records = [
        {
            "order_id": "WO-2026-881",
            "order": {
                "eqp_type": "furnace",
                "symptom": "大罐挂灰",
                "recurred_7d": False,
                "downtime_min": 45,
            },
            "resolution": {"action": "仅复位重启，未更换滤网"},
        },
        {
            "order_id": "WO-2026-882",
            "order": {
                "eqp_type": "dry_pump",
                "symptom": "pump_overheat",
                "recurred_7d": True,
                "downtime_min": 120,
            },
            "resolution": {"action": "仅复位"},
            "justification": "",
        },
    ]

    feedback_sample = GroundTruthFeedback(
        run_id="",
        record_id="WO-2026-881",
        truth_decision="FAIL",
        reason="Same furnace recurred within 7 days because filter mesh was not replaced.",
        missed_rule_hint="Reset-only on 过滤罐挂灰 must be blocked",
    )

    return {
        "domain": "workorder",
        "ontology": ontology,
        "rules": rules,
        "records": records,
        "labeled_truths": {
            "WO-2026-881": "FAIL",
            "WO-2026-882": "FAIL",
        },
        "feedback_sample": feedback_sample,
    }
