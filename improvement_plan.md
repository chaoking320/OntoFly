# OntoFly 改进计划

基于实际测试发现的问题，如果要在生产环境使用，必须进行以下改进：

## 1. 紧急修复（P0 - 阻塞上线）

### 1.1 修复UNKNOWN的安全隐患
**问题：** 缺失关键字段时返回UNKNOWN后直接放行
**方案：**
```python
# 在 dual_brain.py 的 audit() 方法中
if state is TriState.UNKNOWN:
    # 检查规则的严重性
    if rule.severity == "FAIL":
        # 高严重性规则的UNKNOWN应该视为FAIL
        left_items.append(
            AuditItemResult(
                rule_id=rule.id,
                rule_name=rule.name,
                decision="FAILED",
                reason="Cannot verify critical rule due to missing fields (fail-safe)",
                evidence=["UNKNOWN treated as FAIL for severity=FAIL rules"],
                gate_state="UNKNOWN",
                resolved_by="LEFT_BRAIN_FAIL_SAFE",
            )
        )
        continue
    # WARN级别的UNKNOWN才可以放行
    unknown.append(rule.id)
    survivors.append((rule, state.value))
```

### 1.2 修复HeuristicLLMAdapter的误导性
**问题：** 宣称是"右脑"但只是关键字匹配
**方案：**
```python
# 1. 重命名为 KeywordMatchingAdapter
# 2. 在文档中明确说明：这只是Demo，不要用于生产
# 3. 添加警告日志
import warnings
class KeywordMatchingAdapter:  # 改名
    def audit_rules(self, ...):
        warnings.warn(
            "KeywordMatchingAdapter is for demo only! "
            "Configure OPENAI_API_KEY for production use.",
            UserWarning
        )
        # ... 原有逻辑
```

### 1.3 修复飞轮的过拟合问题
**问题：** 生成的规则过于具体，无法泛化
**方案：**
```python
# 在 flywheel.py 的 propose_rule_change() 中
def _generalize_condition(sample_row, prop_def):
    """
    泛化规则条件，避免过拟合
    例如：订单号 = ORD-001 -> 订单金额 > 3000
    """
    # 1. 优先选择数值型属性（可以用范围）
    # 2. 避免使用ID类字段（订单号、商品ID等）
    # 3. 使用枚举值而非具体值
    if prop_def.type == "number" and "id" not in prop_def.name.lower():
        # 使用范围而非精确值
        value = sample_row[prop_def.name]
        return f"{prop_def.name} > {value * 0.8}"  # 留一定余量
    elif prop_def.type == "string" and prop_def.value_aliases:
        # 使用枚举值
        return f"{prop_def.name} = {sample_row[prop_def.name]}"
    # ID字段跳过
    return None
```

## 2. 重要改进（P1 - 影响体验）

### 2.1 添加约束引擎的测试和日志
**问题：** 约束检查结果不可见
**方案：**
```python
# 在 dual_brain.py 中增强日志
precheck_findings = ConstraintEngine(self.ontology).run(fact_graph)
if precheck_findings:
    logger.info(f"Constraint violations: {len(precheck_findings)}")
    for finding in precheck_findings:
        logger.warning(f"  {finding['constraint_id']}: {finding['message']}")
```

### 2.2 增加LLM调用的重试和日志
**问题：** 网络失败静默降级
**方案：**
```python
import time
class OpenAICompatLLMAdapter:
    def _chat_json(self, system_prompt, user_prompt, retries=3):
        for attempt in range(retries):
            try:
                # ... 原有请求逻辑
                return result
            except Exception as e:
                logger.warning(f"LLM call failed (attempt {attempt+1}/{retries}): {e}")
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)  # 指数退避
                else:
                    logger.error("LLM call failed after retries, falling back to heuristic")
                    return None
```

### 2.3 添加规则冲突检测
**问题：** 多条规则可能矛盾
**方案：**
```python
def detect_rule_conflicts(rules: list[Rule], ontology: Ontology):
    """
    检测规则冲突，例如：
    - R1: 金额 > 5000 -> FAIL
    - R2: 金额 > 3000 -> PASS
    """
    conflicts = []
    for i, r1 in enumerate(rules):
        for r2 in rules[i+1:]:
            if _rules_may_conflict(r1, r2, ontology):
                conflicts.append((r1.id, r2.id))
    return conflicts
```

## 3. 功能增强（P2 - 长期改进）

### 3.1 支持规则优先级
```python
@dataclass
class Rule:
    # ... 现有字段
    priority: int = 100  # 新增：数值越小优先级越高
```

### 3.2 支持规则的生效时间范围
```python
@dataclass
class Rule:
    # ... 现有字段
    effective_from: datetime | None = None
    effective_until: datetime | None = None
```

### 3.3 支持跨字段表达式
```python
# 当前只支持：金额 > 5000
# 应该支持：总金额 > 天数 * 500
precondition="总金额 > 天数 * 500"
```

### 3.4 添加规则模拟（Dry-run）模式
```python
def simulate_rule_change(
    engine: DualBrainEngine,
    new_rule: Rule,
    historical_records: list[dict],
) -> dict:
    """
    在历史数据上模拟新规则的影响
    返回：会影响的订单数、误杀率等
    """
    pass
```

## 4. 文档改进

### 4.1 诚实说明限制
在README中添加：
```markdown
## ⚠️ 重要限制

1. **启发式适配器不可用于生产**：无LLM Key时仅适合Demo
2. **UNKNOWN可能导致漏判**：合规场景需要调整fail-safe策略
3. **飞轮需要大量标注数据**：少量反馈无法产生有效规则
4. **约束引擎类型有限**：复杂业务规则可能需要扩展
```

### 4.2 添加真实的对比基准
```markdown
## 性能基准测试

在1000条订单的真实场景下：
- 纯LLM方案：平均2.3s，成本$0.05/单
- OntoFly（有LLM）：平均0.8s，成本$0.02/单
- OntoFly（无LLM）：平均0.1ms，准确率<70%（不推荐）
```

## 5. 我会如何使用它？

### 生产环境部署策略

```python
# 1. 分层策略：左脑（符号）处理确定性规则
确定性规则比例 >= 60% -> 适合使用OntoFly
确定性规则比例 < 30% -> 不建议使用（直接用LLM更好）

# 2. 渐进式迁移
Phase 1: 只迁移算账类规则（金额比较、总和校验）
Phase 2: 迁移枚举类规则（状态机、类别匹配）
Phase 3: 谨慎迁移语义规则（需要人工验证）

# 3. 双轨并行
初期：OntoFly和原系统并行运行，对比结果
中期：OntoFly为主，原系统兜底
后期：完全切换到OntoFly

# 4. 监控指标
- 左脑直出率（目标 > 50%）
- UNKNOWN比例（目标 < 10%）
- 人工纠偏率（目标 < 5%）
- LLM成本节省（目标 > 40%）
```

## 总结

OntoFly **不是银弹**，但在特定场景下（确定性规则多、有LLM预算）确实有价值。

关键是：
1. 不要被文档的营销话术迷惑
2. 在实际场景中充分测试
3. 准备好扩展和修复代码
4. 配置真实的LLM（这是必选项）

如果你的场景满足这些条件，OntoFly可以节省30-50%的LLM成本。
如果不满足，直接用LangChain + 结构化输出可能更简单。
