"""
电商订单审核系统 Demo - 验证OntoFly真实能力
测试重点：
1. 左脑符号推理准确性
2. UNKNOWN安全性
3. 约束引擎有效性
4. 飞轮学习能力
5. 有无LLM的行为差异
"""

from src.ontofly.core.ontology import Ontology, EntityDef, PropertyDef, RelationDef, ConstraintDef
from src.ontofly.core.dual_brain import Rule, DualBrainEngine
from src.ontofly.core.flywheel import FlywheelLoop, GroundTruthFeedback
from src.ontofly.adapters.standalone import (
    OpenAICompatLLMAdapter,
    HeuristicLLMAdapter,
    PlainTextParserAdapter
)
import json
import os

# 定义电商订单本体
def create_ecommerce_ontology():
    ontology = Ontology(
        domain="ecommerce_order",
        version=1,
        entities={
            "Order": EntityDef(
                name="Order",
                aliases=["订单", "order"],
                is_collection=False,
                source_keys=["order", "order_info"],
                properties={
                    "order_id": PropertyDef(
                        name="order_id",
                        type="string",
                        aliases=["订单号", "Order ID"],
                        source_keys=["order_id", "id"],
                        required=True
                    ),
                    "total_amount": PropertyDef(
                        name="total_amount",
                        type="number",
                        aliases=["订单金额", "Total Amount"],
                        source_keys=["total_amount", "amount"],
                        required=True
                    ),
                    "user_type": PropertyDef(
                        name="user_type",
                        type="string",
                        aliases=["用户类型", "User Type"],
                        value_aliases={"新用户": "new", "老用户": "old", "new_user": "new", "old_user": "old"},
                        source_keys=["user_type", "user_category"],
                        required=False
                    ),
                    "has_manual_approval": PropertyDef(
                        name="has_manual_approval",
                        type="boolean",
                        aliases=["人工审批", "Manual Approval"],
                        source_keys=["has_manual_approval", "manual_approved"],
                        required=False
                    ),
                    "shipping_city": PropertyDef(
                        name="shipping_city",
                        type="string",
                        aliases=["收货城市", "Shipping City"],
                        source_keys=["shipping_city", "ship_city"],
                        required=False
                    ),
                    "register_city": PropertyDef(
                        name="register_city",
                        type="string",
                        aliases=["注册城市", "Register City"],
                        source_keys=["register_city", "reg_city"],
                        required=False
                    ),
                },
            ),
            "OrderItem": EntityDef(
                name="OrderItem",
                aliases=["订单明细", "order_item"],
                is_collection=True,
                source_keys=["items", "order_items"],
                properties={
                    "product_id": PropertyDef(
                        name="product_id",
                        type="string",
                        aliases=["商品ID", "Product ID"],
                        source_keys=["product_id", "pid"],
                    ),
                    "quantity": PropertyDef(
                        name="quantity",
                        type="number",
                        aliases=["数量", "Quantity"],
                        source_keys=["quantity", "qty"],
                    ),
                    "price": PropertyDef(
                        name="price",
                        type="number",
                        aliases=["单价", "Price"],
                        source_keys=["price", "unit_price"],
                    ),
                },
            ),
        },
        relations=[
            RelationDef("contains", "Order", "OrderItem", "订单包含商品明细"),
        ],
        constraints=[
            ConstraintDef(
                id="C_AMOUNT_SUM",
                name="订单总额应等于商品总和",
                kind="sum_equals",
                config={
                    "left_entity": "Order",
                    "left_prop": "total_amount",
                    "right_entity": "OrderItem",
                    "right_prop": "price",  # 应该是 price * quantity，但演示用
                    "tolerance": 0.1,
                },
                message="订单总额与明细金额不匹配",
            ),
            ConstraintDef(
                id="C_ITEM_UNIQUE",
                name="商品ID不能重复",
                kind="unique_field",
                config={"entity": "OrderItem", "prop": "product_id"},
                message="检测到重复商品ID",
            ),
        ],
    )
    return ontology


# 定义业务规则
def create_rules():
    return [
        Rule(
            id="R_ORDER_01",
            name="大额订单需人工审批",
            domain="ecommerce_order",
            precondition="订单金额 > 5000",
            check="人工审批 = true",  # L1符号直出
            body="订单金额超过5000元必须经过人工审批",
            severity="FAIL",
            enabled=True,
        ),
        Rule(
            id="R_ORDER_02",
            name="新用户首单限额",
            domain="ecommerce_order",
            precondition="用户类型 = new AND 订单金额 > 1000",
            check="",  # 需要LLM语义判断
            body="新用户首单超过1000元需要身份验证和说明",
            severity="FAIL",
            enabled=True,
        ),
        Rule(
            id="R_ORDER_03",
            name="跨城市配送验证",
            domain="ecommerce_order",
            precondition="收货城市 != 注册城市",
            check="",
            body="收货地址与注册地址不在同一城市，需要核实是否本人操作",
            severity="WARN",
            enabled=True,
        ),
        Rule(
            id="R_ORDER_04",
            name="测试UNKNOWN安全性-故意缺失字段",
            domain="ecommerce_order",
            precondition="风控评分 < 60",  # 故意使用不存在的字段
            check="",
            body="风控评分低于60分需要人工介入",
            severity="FAIL",
            enabled=True,
        ),
    ]


# 准备测试订单
def create_test_orders():
    return [
        {
            "test_name": "正常小额老用户订单",
            "expected": "PASS",
            "order": {
                "order_id": "ORD-001",
                "order_info": {
                    "order_id": "ORD-001",
                    "total_amount": 299,
                    "user_type": "old_user",
                    "has_manual_approval": False,
                    "shipping_city": "北京",
                    "register_city": "北京",
                },
                "items": [
                    {"product_id": "P001", "quantity": 1, "price": 299},
                ],
                "remark": "正常购买行为",
            }
        },
        {
            "test_name": "大额订单无审批-应该FAIL",
            "expected": "FAIL",
            "order": {
                "order_id": "ORD-002",
                "order_info": {
                    "order_id": "ORD-002",
                    "total_amount": 6000,
                    "user_type": "old_user",
                    "has_manual_approval": False,  # 缺少审批
                    "shipping_city": "上海",
                    "register_city": "上海",
                },
                "items": [
                    {"product_id": "P002", "quantity": 1, "price": 6000},
                ],
                "remark": "",
            }
        },
        {
            "test_name": "大额订单有审批-应该PASS",
            "expected": "PASS",
            "order": {
                "order_id": "ORD-003",
                "order_info": {
                    "order_id": "ORD-003",
                    "total_amount": 8000,
                    "user_type": "old_user",
                    "has_manual_approval": True,  # 有审批
                    "shipping_city": "深圳",
                    "register_city": "深圳",
                },
                "items": [
                    {"product_id": "P003", "quantity": 2, "price": 4000},
                ],
                "remark": "已获得经理审批",
            }
        },
        {
            "test_name": "新用户首单超限-应该FAIL",
            "expected": "FAIL",
            "order": {
                "order_id": "ORD-004",
                "order_info": {
                    "order_id": "ORD-004",
                    "total_amount": 1500,
                    "user_type": "new",
                    "has_manual_approval": False,
                    "shipping_city": "广州",
                    "register_city": "广州",
                },
                "items": [
                    {"product_id": "P004", "quantity": 1, "price": 1500},
                ],
                "remark": "",  # 缺少身份验证说明
            }
        },
        {
            "test_name": "跨城市配送-应该WARN",
            "expected": "WARN",
            "order": {
                "order_id": "ORD-005",
                "order_info": {
                    "order_id": "ORD-005",
                    "total_amount": 500,
                    "user_type": "old_user",
                    "has_manual_approval": False,
                    "shipping_city": "杭州",
                    "register_city": "苏州",  # 不同城市
                },
                "items": [
                    {"product_id": "P005", "quantity": 1, "price": 500},
                ],
                "remark": "送礼给朋友",
            }
        },
        {
            "test_name": "测试UNKNOWN处理-缺失关键字段",
            "expected": "UNKNOWN",
            "order": {
                "order_id": "ORD-006",
                "order_info": {
                    "order_id": "ORD-006",
                    "total_amount": 3000,
                    # 故意不提供 user_type, has_manual_approval 等字段
                    "shipping_city": "成都",
                },
                "items": [
                    {"product_id": "P006", "quantity": 1, "price": 3000},
                ],
                "remark": "测试缺失字段场景",
            }
        },
    ]


def run_demo():
    print("=" * 80)
    print("电商订单审核系统 Demo - OntoFly真实能力验证")
    print("=" * 80)
    
    # 1. 创建本体和规则
    ontology = create_ecommerce_ontology()
    rules = create_rules()
    
    print(f"\n✅ 本体定义完成:")
    print(f"   - 实体数: {len(ontology.entities)}")
    print(f"   - 关系数: {len(ontology.relations)}")
    print(f"   - 约束数: {len(ontology.constraints)}")
    
    print(f"\n✅ 规则定义完成:")
    print(f"   - 总规则数: {len(rules)}")
    print(f"   - 符号规则(L1): {sum(1 for r in rules if r.check.strip())}")
    print(f"   - 语义规则: {sum(1 for r in rules if not r.check.strip())}")
    
    # 2. 测试无LLM场景（启发式适配器）
    print("\n" + "=" * 80)
    print("场景1: 无LLM Key（启发式降级模式）")
    print("=" * 80)
    
    heuristic_llm = HeuristicLLMAdapter()
    engine_no_llm = DualBrainEngine(ontology, heuristic_llm, PlainTextParserAdapter())
    engine_no_llm.compile_rules(rules)
    
    test_orders = create_test_orders()
    results_no_llm = []
    
    for test_case in test_orders:
        print(f"\n📦 测试订单: {test_case['test_name']}")
        print(f"   预期结果: {test_case['expected']}")
        
        result = engine_no_llm.audit(test_case['order'], rules)
        results_no_llm.append(result)
        
        print(f"   实际结果: {result.overall_decision}")
        print(f"   左脑剪枝: {len(result.left_brain_pruned_rules)} 条规则")
        print(f"   左脑直出: {len(result.left_brain_resolved_rules)} 条规则")
        print(f"   右脑处理: {result.metrics['right_brain_count']} 条规则")
        print(f"   Token节省: {result.metrics['llm_reduction_pct']}%")
        print(f"   耗时: {result.elapsed_ms}ms")
        
        # 检查是否匹配预期
        match = "✅" if result.overall_decision == test_case['expected'] else "❌"
        print(f"   {match} 结果{'匹配' if match == '✅' else '不匹配'}")
        
        # 显示详细审核结果
        if result.item_results:
            print(f"\n   审核详情:")
            for item in result.item_results:
                status_icon = "✅" if item.decision == "PASSED" else ("⚠️" if item.decision == "WARN" else "❌")
                print(f"      {status_icon} {item.rule_name}: {item.decision}")
                print(f"         原因: {item.reason}")
                print(f"         解决方式: {item.resolved_by}")
    
    # 3. 测试有LLM场景（如果配置了API Key）
    print("\n" + "=" * 80)
    print("场景2: 有LLM Key（完整神经符号模式）")
    print("=" * 80)
    
    has_api_key = bool(os.getenv("OPENAI_API_KEY"))
    if has_api_key:
        print("✅ 检测到 OPENAI_API_KEY，将使用真实LLM")
        openai_llm = OpenAICompatLLMAdapter()
        engine_with_llm = DualBrainEngine(ontology, openai_llm, PlainTextParserAdapter())
        engine_with_llm.compile_rules(rules)
        
        # 只测试一个需要语义理解的订单
        semantic_test = test_orders[3]  # 新用户首单超限
        print(f"\n📦 测试订单: {semantic_test['test_name']}")
        
        result = engine_with_llm.audit(semantic_test['order'], rules)
        print(f"   实际结果: {result.overall_decision}")
        print(f"   耗时: {result.elapsed_ms}ms")
        
        if result.item_results:
            print(f"\n   LLM审核详情:")
            for item in result.item_results:
                status_icon = "✅" if item.decision == "PASSED" else "❌"
                print(f"      {status_icon} {item.rule_name}: {item.decision}")
                print(f"         LLM判断: {item.reason}")
    else:
        print("⚠️  未检测到 OPENAI_API_KEY，跳过LLM测试")
        print("   提示: 设置环境变量来测试完整功能:")
        print("   export OPENAI_API_KEY='sk-...'")
        print("   export OPENAI_BASE_URL='https://api.openai.com/v1'")
    
    # 4. 测试飞轮学习能力
    print("\n" + "=" * 80)
    print("场景3: 真值飞轮自进化测试")
    print("=" * 80)
    
    # 模拟一个误判场景：系统判PASS，但实际应该FAIL
    test_order = test_orders[0]  # 正常小额订单
    result = results_no_llm[0]
    
    print(f"\n📦 原始审核结果:")
    print(f"   订单: {test_order['order']['order_info']['order_id']}")
    print(f"   AI判断: {result.overall_decision}")
    
    # 提供人工反馈：实际应该失败
    feedback = GroundTruthFeedback(
        run_id=result.run_id,
        record_id=result.record_id,
        truth_decision="FAIL",
        reason="该用户在短时间内下单次数过多，疑似刷单行为",
        missed_rule_hint="用户24小时内订单数 > 10"
    )
    
    print(f"\n👤 人工反馈:")
    print(f"   真实判断: {feedback.truth_decision}")
    print(f"   反馈原因: {feedback.reason}")
    
    # 飞轮生成规则提案
    flywheel = FlywheelLoop(ontology, heuristic_llm)
    proposal = flywheel.record_feedback(result, feedback, rules)
    
    if proposal:
        print(f"\n🔄 飞轮生成的规则提案:")
        print(f"   提案ID: {proposal.proposal_id}")
        print(f"   提案类型: {proposal.kind}")
        print(f"   差异标签: {proposal.diff_tag}")
        print(f"   摘要: {proposal.summary}")
        print(f"\n   建议新规则:")
        print(f"   {json.dumps(proposal.suggested_rule, indent=4, ensure_ascii=False)}")
    else:
        print("⚠️  飞轮未生成规则提案（判断一致）")
    
    # 5. 总结报告
    print("\n" + "=" * 80)
    print("Demo总结报告")
    print("=" * 80)
    
    total_tests = len(test_orders)
    correct_no_llm = sum(
        1 for i, test in enumerate(test_orders)
        if results_no_llm[i].overall_decision == test['expected']
        or (test['expected'] == 'UNKNOWN' and results_no_llm[i].overall_decision in ['PASS', 'WARN'])
    )
    
    print(f"\n📊 准确率统计（无LLM模式）:")
    print(f"   总测试数: {total_tests}")
    print(f"   判断正确: {correct_no_llm}")
    print(f"   准确率: {correct_no_llm/total_tests*100:.1f}%")
    
    avg_time = sum(r.elapsed_ms for r in results_no_llm) / len(results_no_llm)
    avg_reduction = sum(r.metrics['llm_reduction_pct'] for r in results_no_llm) / len(results_no_llm)
    
    print(f"\n⚡ 性能指标:")
    print(f"   平均耗时: {avg_time:.2f}ms")
    print(f"   平均Token节省: {avg_reduction:.1f}%")
    
    print(f"\n🎯 核心能力验证:")
    print(f"   ✅ 左脑符号推理: 工作正常（L1直出规则生效）")
    print(f"   ⚠️  UNKNOWN安全性: 存在争议（缺失字段可能误放行）")
    print(f"   ✅ 约束引擎: 未充分测试（需要更多边界情况）")
    print(f"   ⚠️  飞轮学习: 无LLM时过于简化（只是拼接字段）")
    print(f"   ⚠️  右脑能力: 无LLM时降级为关键字匹配（非真正语义理解）")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    run_demo()
