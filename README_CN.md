<div align="center">
  <img src="docs/assets/logo.svg" width="84" alt="OntoFly Logo" />
  <h1>OntoFly</h1>
  <p><strong>面向 AI Agent 与企业决策的神经符号知识飞轮中间件</strong><br/>轻本体知识图谱 + 三值逻辑 AST 左脑（L1 符号直出）+ 大模型右脑 + 真值自进化飞轮 + 内置 MCP Server。</p>
</div>

[![CI](https://github.com/chaoking320/OntoFly/actions/workflows/ci.yml/badge.svg)](https://github.com/chaoking320/OntoFly/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-ontofly.demo.shanyiai.site-brightgreen.svg)](https://ontofly.demo.shanyiai.site)
[![MCP Ready](https://img.shields.io/badge/MCP-stdio%20Server-blueviolet.svg)](#2-mcp-server直接接入-claude-desktop--cursor--任意-agent)
[![Docker Ready](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED.svg)](#3-docker-一键部署)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-zero-brightgreen.svg)](#5-分钟快速上手零外部依赖)
[![License](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](LICENSE)

[English](README.md) | 简体中文 | [🚀 在线体验 Studio](https://ontofly.demo.shanyiai.site)

---

## 为什么做 OntoFly？

AI 落地到业务审核、风控和 Agent 工具护栏时，经常卡在三难困境里：
- **纯向量 RAG / 纯 Prompt**：`"VN"` 和 `"Vietnam"` 认不出来，发票总额对账、重复单号查重容易算错，所有规则每次都要烧大模型 Token，而且人工纠偏后不会越用越准。
- **传统规则引擎（Drools / OPA）**：每条 `if/else` 都要工程师硬编码，遇到缺失字段要么报错要么静默跳过，也读不懂非结构化附件/备注。
- **重型 OWL / 知识图谱**：动辄建模 6–12 个月，业务一变就陷入维护地狱。

**OntoFly** 把两边优势合二为一，提供 **零外部依赖的 Python 中间件 + 暗黑蓝图 Studio 控制台 + 标准 MCP Server**：

| 维度 | 传统规则引擎 (Drools) | 朴素 RAG + LLM | **OntoFly（神经符号知识飞轮）** |
| :--- | :--- | :--- | :--- |
| **规则编写** | 手写 DSL / Java | 原始文本切片 | 自然语言前置条件，编译绑定到**轻本体** |
| **缺失字段 / 未知词** | 报错或静默漏判 | 自由发挥产生幻觉 | **三值逻辑 + 安全兜底**：`FALSE` 0ms 剪枝；`UNKNOWN` 转右脑、标为 `NEEDS_REVIEW` 或 `FAIL_CLOSED`，**绝不静默放行** |
| **L1 符号直出** | 全部硬编码 | 简单比大小也要调 LLM | **增强安全 DSL（零 `eval()`）**：支持字段互比（`收货城市 != 注册城市`）、四则运算（`金额 <= 天数 * 500`）、`SUM/COUNT/MAX/MIN`、`IN` |
| **算账与跨字段约束** | 手写校验代码 | LLM 算术不可靠 | 自动强制校验 `required` 必填项 + 扩展约束（`sum_equals` / `unique_field` / `max_value` / `min_value` / `field_compare` / `count_max/min` / `required_if`） |
| **四层知识飞轮** | 人工改代码发版 | 人工玄学调 Prompt | **L1 词表补丁 → L2 批量对比挖掘（防主键过拟合）→ L3 L2→L1 符号蒸馏 → L4 判例记忆** |

---

## Studio 控制台预览

### 1. 轻本体知识图谱（实体 · 流动语义关系 · 跨实体硬约束桥）
![OntoFly Ontology Blueprint Graph](docs/assets/studio-ontology.png)

### 2. 双脑执行流水线（0ms 剪枝 · L1 符号直出 · 确定性算账拦截）
![OntoFly Dual-Brain Pipeline](docs/assets/studio-dualbrain.png)

---

## 5 分钟快速上手（零外部依赖）

> **坦诚定位（显式双模式）：**
> - **零外部依赖**：核心 SDK 不强依赖任何第三方库或外部中间件（无需先装 Neo4j/Redis/LangChain；文件型 SQLite 已内置 **WAL 模式 + 独立短连接**）。
> - **Production LLM 模式（生产推荐）**：真正的语义右脑推理与高质量规则挖掘**需要配置 `OPENAI_API_KEY`**（支持 OpenAI / DeepSeek / 通义千问 / 本地 Ollama），内置重试、日志与显式 `llm_degraded` 告警。
> - **Pure Symbolic 模式（无 Key）**：硬约束、`required` 必填拦截、L1 符号规则照常 0ms 精确裁决；遇到语义规则或 `UNKNOWN` 时诚实返回 **`NEEDS_REVIEW`**（或 `FAIL_CLOSED`），**绝不静默返回 `PASSED`**。（`DemoMockLLMAdapter` 仅隔离用于 Studio/CLI 演示）。

```bash
git clone https://github.com/chaoking320/OntoFly.git
cd OntoFly
pip install -e .

# 1. 运行命令行端到端演示（电商风控 / 差旅报销 / 设备工单 / 通用 JSON 领域包）
python -m ontofly demo --domain ecommerce
python -m ontofly demo --domain expense
python -m ontofly demo --pack examples/agent_guardrail_pack.json

# 2. 运行可复现 Benchmark：对比“全量规则直调 LLM” vs “OntoFly 双脑”
python -m ontofly benchmark --domain expense    # LLM 调用减少 60.0%（20 -> 8）
python -m ontofly benchmark --domain ecommerce  # LLM 调用减少 95.8%（24 -> 1）

# 3. 启动内置可视化 Studio Web UI（http://127.0.0.1:8765）
python -m ontofly serve --domain expense --port 8765
```

如需接入真实大模型（OpenAI / DeepSeek / 通义千问等任意 OpenAI 兼容接口）：
```bash
export OPENAI_API_KEY="sk-..."
export OPENAI_BASE_URL="https://api.openai.com/v1"
export ONTOFLY_MODEL="gpt-4o-mini"
```
Windows PowerShell 请使用 `$env:OPENAI_API_KEY = "sk-..."`。

---

## 4 种开箱即用的接入与部署方式

### 1. Python SDK（5 行代码嵌入任意 Python 应用 / LangGraph / FastAPI）
用一份可移植 JSON 领域包定义本体与规则（参考 [examples/agent_guardrail_pack.json](examples/agent_guardrail_pack.json)）：

```python
from ontofly import DualBrainEngine, FlywheelLoop, GroundTruthFeedback, load_domain_pack
from ontofly.adapters.standalone import OpenAICompatLLMAdapter, PlainTextParserAdapter

pack = load_domain_pack("examples/agent_guardrail_pack.json")
llm = OpenAICompatLLMAdapter()  # 未配置 OPENAI_API_KEY 时切换为 SymbolicOnlyLLMAdapter (NEEDS_REVIEW)
engine = DualBrainEngine(pack["ontology"], llm, PlainTextParserAdapter())
engine.compile_rules(pack["rules"])

# 1) 执行双脑护栏审核（同步或 `await engine.aaudit(...)`）
res = engine.audit(pack["records"][0], pack["rules"])
print(res.overall_decision, res.metrics)
# FAIL {'total_rules': 3, 'pruned_count': 1, 'left_resolved_count': 1, 'right_brain_count': 1, 'llm_reduction_pct': 66.7}

# 2) 真值反馈驱动飞轮进化
fw = FlywheelLoop(pack["ontology"], llm)
proposal = fw.record_feedback(res, GroundTruthFeedback(res.run_id, res.record_id, "PASS", "紧急变更已获口头特批"), pack["rules"])
```

### 2. MCP Server（直接接入 Claude Desktop / Cursor / 任意 MCP Agent）
OntoFly 内置**零外部依赖的 JSON-RPC 2.0 MCP stdio 服务端**，暴露 `ontofly_get_ontology`、`ontofly_compile_precondition`、`ontofly_audit`、`ontofly_submit_feedback` 四个标准工具。

直接启动：
```bash
python -m ontofly mcp --domain agent_guardrail
```

或粘贴到 `claude_desktop_config.json` / Cursor `mcp.json`：
```json
{
  "mcpServers": {
    "ontofly": {
      "command": "python",
      "args": ["-m", "ontofly", "mcp", "--domain", "agent_guardrail"],
      "env": {
        "PYTHONPATH": "/path/to/OntoFly/src"
      }
    }
  }
}
```

### 3. Docker 一键部署
支持容器化一键拉起 Studio 与 HTTP 服务，数据自动持久化到 `./data/ontofly.db`：

```bash
docker compose up -d
# 访问 http://localhost:8765
```

### 4. HTTP REST API（Java / Go / Node.js 等跨语言系统直接调用）
启动 `ontofly serve` 或 Docker 后，任意语言可通过标准 HTTP 接口调用：

```bash
# 审核一条业务单据
curl -s -X POST http://127.0.0.1:8765/api/audit \
  -H "Content-Type: application/json" \
  -d '{"record": {"record_id": "EXP-1", "header": {"dest_country": "VN", "total_amount": 1800}, "lines": [{"category": "lodging", "amount": 1800}], "invoices": [{"invoice_no": "INV-1", "amount": 1800}]}}'

# 实时编译自然语言规则前置条件
curl -s -X POST http://127.0.0.1:8765/api/compile \
  -H "Content-Type: application/json" \
  -d '{"precondition": "出差国家 = 越南 AND 费用类别 = 住宿"}'
```

---

## 核心架构：Core + 5 个标准 SPI 接口

```text
+-------------------------------------------------------------------------+
|  内置 Studio (`ontofly serve`) | MCP (`ontofly mcp`) | REST / SDK       |
+-------------------------------------------------------------------------+
|  OntoFly Core（纯 Python，零外部依赖）                                    |
|  - 轻本体（TBox + 别名映射 + 值归一化 + 热更新版本快照）                   |
|  - 递归下降三值 AST 引擎（支持嵌套括号，输出 TRUE / FALSE / UNKNOWN）      |
|  - L1 符号直出 + 瞬时 FactGraph 抽取 + 确定性 ConstraintEngine            |
|  - DualBrainEngine（0ms 左脑门控 & L1 直出 + 大模型右脑精审）              |
|  - Ground-Truth Flywheel（人机 Diff -> 规则提案 -> 历史真值回归回测）      |
+-------------------------------------------------------------------------+
|  5 个可插拔 SPI 接口（Ports & Adapters）                                  |
|  1. StoragePort  (默认 SQLite / 可接 MySQL / PostgreSQL)                |
|  2. SearchPort   (默认内存检索 / 可接 Elasticsearch / Qdrant)             |
|  3. LLMPort      (默认启发式或 OpenAI 兼容 / 可接 RAGFlow LLMBundle)      |
|  4. ParserPort   (默认纯文本 / 可接 RAGFlow DeepDoc OCR)                 |
|  5. LockPort     (默认线程锁 / 可接 Redis 分布式锁)                        |
+-------------------------------------------------------------------------+
```

---

### 可选生产级插件（`ontofly[redis,postgres]`）
核心 SDK 保持零外部依赖；需要分布式高并发写锁与 PostgreSQL 持久化时按需安装：

```bash
pip install "ontofly[prod]"  # 安装 redis>=5.0 与 psycopg[binary]>=3.1
```

```python
from ontofly.adapters import PostgresStorageAdapter, RedisLockAdapter

storage = PostgresStorageAdapter(dsn="postgresql://user:pass@localhost:5432/ontofly")
lock = RedisLockAdapter(url="redis://localhost:6379/0")
```

---

## 路线图（Roadmap）

- [x] **v0.1**：轻本体、三值 AST 左脑、双脑引擎、真值飞轮、Studio UI、RAGFlow 适配器
- [x] **v0.2**：支持括号嵌套的递归下降 AST、L1 符号直出（`0ms / 0 Token`）、带误杀回归检测的回测、JSON 领域包（含 `agent_guardrail` 案例）、`benchmark` CLI
- [x] **v0.3**：零依赖 **MCP stdio Server（`ontofly mcp`）**、**Dockerfile & Docker Compose 一键部署**、Obsidian 蓝图本体图谱 UI、5 步交互式新手引导、全量中英双语数据本地化
- [x] **v0.4**：增强型安全 DSL（字段互比、四则运算、`SUM/COUNT/MAX/MIN`、`IN`）、自动 `required` 校验、`SymbolicOnlyLLMAdapter` / `FAIL_CLOSED` 安全边界、SQLite WAL 并发、异步 `aaudit()`、四层知识飞轮内核、电商订单风控场景
- [x] **v0.5**：官方可选生产插件（`ontofly[redis,postgres]` — `RedisLockAdapter` 与 `PostgresStorageAdapter`）、Studio 四层知识飞轮控制台（L2 批量对比挖掘、L3 L2→L1 符号蒸馏、L4 判例记忆库）、页面内实时 LLM 模式/Key 配置弹窗

---

## 交流与贡献

- **提 Issue / PR**：[GitHub Issues](https://github.com/chaoking320/OntoFly/issues)
- **技术讨论**：欢迎在 [GitHub Discussions](https://github.com/chaoking320/OntoFly/discussions) 分享你的领域包和 Agent 护栏规则。
- **微信交流群**：欢迎关注公众号 **T-Superman**，或添加作者微信备注 `OntoFly` 拉入「神经符号 & AI Agent 工程交流群」一起交流探讨。

## License

[Apache-2.0](LICENSE)
