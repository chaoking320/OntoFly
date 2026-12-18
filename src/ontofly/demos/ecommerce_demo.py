"""Built-in E-Commerce Order Risk-Control demo (100% synthetic)."""

from __future__ import annotations

from typing import Any

from ..core.dual_brain import Rule
from ..core.flywheel import GroundTruthFeedback
from ..core.ontology import ConstraintDef, EntityDef, Ontology, PropertyDef, RelationDef


def get_ecommerce_demo() -> dict[str, Any]:
    ontology = Ontology(
        domain="ecommerce",
        version=1,
        entities={
            "Order": EntityDef(
                name="Order",
                aliases=["订单", "Order"],
                is_collection=False,
                source_keys=["order"],
                properties={
                    "order_id": PropertyDef(
                        name="order_id",
                        type="string",
                        aliases=["订单号", "Order ID"],
                        source_keys=["order_id"],
                        required=True,
                        role="identifier",
                    ),
                    "total_amount": PropertyDef(
                        name="total_amount",
                        type="number",
                        aliases=["订单总额", "订单金额", "Total Amount"],
                        source_keys=["total_amount", "amount"],
                        required=True,
                        role="metric",
                    ),
                    "user_type": PropertyDef(
                        name="user_type",
                        type="string",
                        aliases=["用户类型", "User Type"],
                        value_aliases={"新用户": "new", "老用户": "returning"},
                        source_keys=["user_type"],
                        required=True,
                        role="dimension",
                        strict_values=True,
                    ),
                    "orders_24h": PropertyDef(
                        name="orders_24h",
                        type="number",
                        aliases=["24h下单次数", "24小时下单数", "Orders 24h"],
                        source_keys=["orders_24h"],
                        required=False,
                        role="metric",
                    ),
                    "shipping_city": PropertyDef(
                        name="shipping_city",
                        type="string",
                        aliases=["收货城市", "Shipping City"],
                        source_keys=["shipping_city"],
                        required=True,
                        role="dimension",
                    ),
                    "reg_city": PropertyDef(
                        name="reg_city",
                        type="string",
                        aliases=["注册城市", "Reg City"],
                        source_keys=["reg_city"],
                        required=True,
                        role="dimension",
                    ),
                    "has_manual_approval": PropertyDef(
                        name="has_manual_approval",
                        type="boolean",
                        aliases=["人工审批", "Manual Approval"],
                        source_keys=["has_manual_approval"],
                        required=False,
                        role="dimension",
                    ),
                    "id_verified": PropertyDef(
                        name="id_verified",
                        type="boolean",
                        aliases=["身份验证", "ID Verified"],
                        source_keys=["id_verified"],
                        required=False,
                        role="dimension",
                    ),
                },
            ),
            "OrderItem": EntityDef(
                name="OrderItem",
                aliases=["订单商品", "商品明细"],
                is_collection=True,
                source_keys=["items"],
                properties={
                    "sku_id": PropertyDef(
                        name="sku_id",
                        type="string",
                        aliases=["商品ID", "SKU"],
                        source_keys=["sku_id", "product_id"],
                        required=True,
                        role="identifier",
                    ),
                    "subtotal": PropertyDef(
                        name="subtotal",
                        type="number",
                        aliases=["小计", "Subtotal"],
                        source_keys=["subtotal", "amount"],
                        required=True,
                        role="metric",
                    ),
                },
            ),
        },
        relations=[
            RelationDef(
                name="contains_items",
                source_entity="Order",
                target_entity="OrderItem",
                description="Order contains SKU line items",
            )
        ],
        constraints=[
            ConstraintDef(
                id="C_ORD_SUM",
                name="Order total equals item subtotals",
                kind="sum_equals",
                config={
                    "left_entity": "Order",
                    "left_prop": "total_amount",
                    "right_entity": "OrderItem",
                    "right_prop": "subtotal",
                    "tolerance": 0.02,
                },
                message="Order total_amount must equal sum of OrderItem.subtotal.",
            ),
            ConstraintDef(
                id="C_SKU_DUP",
                name="Unique SKU ID per order",
                kind="unique_field",
                config={"entity": "OrderItem", "prop": "sku_id"},
                message="Duplicate SKU IDs detected in the same order.",
            ),
        ],
    )

    rules = [
        Rule(
            id="R_EC_01",
            name="High-value order requires manual approval",
            domain="ecommerce",
            precondition="订单总额 > 5000",
            check="人工审批 = true",
            body="Orders above 5000 must have manual approval.",
            severity="FAIL",
        ),
        Rule(
            id="R_EC_02",
            name="High-frequency 24h ordering risk review",
            domain="ecommerce",
            precondition="24h下单次数 > 10",
            check="人工审批 = true",
            body="More than 10 orders in 24 hours triggers risk review.",
            severity="WARN",
        ),
        Rule(
            id="R_EC_03",
            name="Cross-city shipping requires identity verification",
            domain="ecommerce",
            precondition="收货城市 != 注册城市",
            check="身份验证 = true",
            body="Shipping city differing from registration city requires ID verification.",
            severity="WARN",
        ),
        Rule(
            id="R_EC_04",
            name="New user high first-order requires identity verification",
            domain="ecommerce",
            precondition="用户类型 = new AND 订单总额 > 1000",
            check="身份验证 = true",
            body="New user order over 1000 requires identity verification.",
            severity="FAIL",
        ),
        Rule(
            id="R_EC_05",
            name="Ultra-high-value order risk review (L2 Semantic)",
            domain="ecommerce",
            precondition="订单总额 > 10000",
            check="",
            body="Orders above 10000 require manual approval or written risk justification.",
            severity="WARN",
        ),
    ]

    records = [
        {
            "record_id": "ORD-001",
            "order": {
                "order_id": "ORD-001",
                "total_amount": 600,
                "user_type": "returning",
                "orders_24h": 1,
                "shipping_city": "Shanghai",
                "reg_city": "Shanghai",
                "has_manual_approval": False,
                "id_verified": True,
            },
            "items": [{"sku_id": "SKU-A", "subtotal": 600}],
        },
        {
            "record_id": "ORD-002",
            "order": {
                "order_id": "ORD-002",
                "total_amount": 6200,
                "user_type": "returning",
                "orders_24h": 2,
                "shipping_city": "Beijing",
                "reg_city": "Beijing",
                "has_manual_approval": False,
                "id_verified": True,
            },
            "items": [{"sku_id": "SKU-B", "subtotal": 6200}],
        },
        {
            "record_id": "ORD-003",
            "order": {
                "order_id": "ORD-003",
                "total_amount": 400,
                "user_type": "returning",
                "orders_24h": 1,
                "shipping_city": "Shenzhen",
                "reg_city": "Hangzhou",
                "has_manual_approval": False,
                "id_verified": False,
            },
            "items": [{"sku_id": "SKU-C", "subtotal": 400}],
        },
        {
            "record_id": "ORD-004",
            "order": {
                "order_id": "ORD-004",
                "total_amount": 1500,
                "orders_24h": 1,
                "shipping_city": "Shanghai",
                "reg_city": "Shanghai",
            },
            "items": [{"sku_id": "SKU-D", "subtotal": 1500}],
        },
        {
            "record_id": "ORD-005",
            "order": {
                "order_id": "ORD-005",
                "total_amount": 500,
                "user_type": "returning",
                "orders_24h": 1,
                "shipping_city": "Shanghai",
                "reg_city": "Shanghai",
                "has_manual_approval": False,
                "id_verified": True,
            },
            "items": [
                {"sku_id": "SKU-DUP", "subtotal": 200},
                {"sku_id": "SKU-DUP", "subtotal": 200},
            ],
        },
        {
            "record_id": "ORD-006",
            "order": {
                "order_id": "ORD-006",
                "total_amount": 1800,
                "user_type": "new",
                "orders_24h": 12,
                "shipping_city": "Shanghai",
                "reg_city": "Shanghai",
                "has_manual_approval": False,
                "id_verified": False,
            },
            "items": [{"sku_id": "SKU-F", "subtotal": 1800}],
        },
    ]

    labeled_truths = {
        "ORD-001": "PASS",
        "ORD-002": "FAIL",
        "ORD-003": "WARN",
        "ORD-004": "FAIL",
        "ORD-005": "FAIL",
        "ORD-006": "FAIL",
    }

    feedback_sample = GroundTruthFeedback(
        run_id="",
        record_id="ORD-001",
        truth_decision="PASS",
        reason="Returning user normal order in same city.",
        missed_rule_hint="",
    )

    distillation_samples = [
        (
            {
                "record_id": "ORD-D1",
                "order": {
                    "order_id": "ORD-D1",
                    "total_amount": 12000,
                    "user_type": "returning",
                    "shipping_city": "Shanghai",
                    "reg_city": "Shanghai",
                    "has_manual_approval": True,
                    "id_verified": True,
                },
                "items": [{"sku_id": "SKU-D1", "subtotal": 12000}],
            },
            "PASS",
        ),
        (
            {
                "record_id": "ORD-D2",
                "order": {
                    "order_id": "ORD-D2",
                    "total_amount": 15000,
                    "user_type": "returning",
                    "shipping_city": "Beijing",
                    "reg_city": "Beijing",
                    "has_manual_approval": True,
                    "id_verified": True,
                },
                "items": [{"sku_id": "SKU-D2", "subtotal": 15000}],
            },
            "PASS",
        ),
        (
            {
                "record_id": "ORD-D3",
                "order": {
                    "order_id": "ORD-D3",
                    "total_amount": 13500,
                    "user_type": "returning",
                    "shipping_city": "Shanghai",
                    "reg_city": "Shanghai",
                    "has_manual_approval": False,
                    "id_verified": True,
                },
                "items": [{"sku_id": "SKU-D3", "subtotal": 13500}],
            },
            "FAIL",
        ),
        (
            {
                "record_id": "ORD-D4",
                "order": {
                    "order_id": "ORD-D4",
                    "total_amount": 18000,
                    "user_type": "returning",
                    "shipping_city": "Shenzhen",
                    "reg_city": "Shenzhen",
                    "has_manual_approval": False,
                    "id_verified": True,
                },
                "items": [{"sku_id": "SKU-D4", "subtotal": 18000}],
            },
            "FAIL",
        ),
    ]

    return {
        "domain": "ecommerce",
        "ontology": ontology,
        "rules": rules,
        "records": records,
        "labeled_truths": labeled_truths,
        "distillation_samples": distillation_samples,
        "feedback_sample": feedback_sample,
    }
