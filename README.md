<div align="center">
  <img src="docs/assets/logo.svg" width="84" alt="OntoFly Logo" />
  <h1>OntoFly</h1>
  <p><strong>Neuro-Symbolic Rule &amp; Guardrail Middleware for AI Agents</strong><br/>Lightweight Ontology Graph + 3-Valued AST Left Brain (L1 Symbolic) + LLM Right Brain + Ground-Truth Self-Evolution + Built-in MCP Server.</p>
</div>

[![CI](https://github.com/chaoking320/OntoFly/actions/workflows/ci.yml/badge.svg)](https://github.com/chaoking320/OntoFly/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-ontofly.demo.shanyiai.site-brightgreen.svg)](https://ontofly.demo.shanyiai.site)
[![MCP Ready](https://img.shields.io/badge/MCP-stdio%20Server-blueviolet.svg)](#2-mcp-server-claude-desktop--cursor--any-mcp-agent)
[![Docker Ready](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED.svg)](#3-docker-one-click-deployment)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-zero-brightgreen.svg)](#5-minute-quickstart-zero-external-dependencies)
[![License](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](LICENSE)

English | [简体中文](README_CN.md) | [🚀 Live Studio Demo](https://ontofly.demo.shanyiai.site)

---

## Why OntoFly?

Enterprise AI and Agent teams keep hitting the same wall:
- **Naive Vector RAG / Pure Prompts** fail on synonyms (`"VN"` vs `"Vietnam"`), hallucinate on deterministic math (invoice totals, duplicate IDs), burn tokens on irrelevant rules, and never learn from mistakes.
- **Traditional Rule Engines (Drools / OPA)** require engineers to hand-code every `if/else`, crash or silently skip when fields are missing, and cannot read unstructured attachments.
- **Heavyweight OWL / Graph Ontologies** take 6–12 months to build and collapse under maintenance debt.

**OntoFly** bridges both worlds as a **zero-dependency Python middleware + built-in Obsidian Studio UI + MCP Server**:

| Dimension | Traditional Rule Engine (Drools) | Naive RAG + LLM | **OntoFly (Neuro-Symbolic Flywheel)** |
| :--- | :--- | :--- | :--- |
| **Rule Authoring** | Hand-coded DSL / Java | Raw text chunks | Natural-language preconditions compiled against a **Lightweight Ontology** |
| **Missing Fields / Unknown Terms** | Crashes or silently skips | Hallucinates | **3-Valued Logic + Fail-Safe**: `FALSE` prunes at 0ms; `UNKNOWN` routes to LLM, `NEEDS_REVIEW`, or `FAIL_CLOSED` (never silently `PASS`) |
| **Symbolic-First Execution (L1)** | All-or-nothing | Pays LLM tokens for simple math | **Enhanced Safe DSL (no `eval()`)**: field-to-field (`city_a != city_b`), arithmetic (`amount <= days * 500`), `SUM`/`COUNT`/`MAX`/`MIN`, `IN` |
| **Math & Cross-Field Checks** | Hand-coded | Unreliable LLM arithmetic | Auto `required` enforcement + `ConstraintEngine` (`sum_equals`, `unique_field`, `max_value`, `min_value`, `field_compare`, `count_max/min`, `required_if`) |
| **Self-Evolution** | Manual code changes | Manual prompt tweaking | **4-Layer Flywheel**: L1 Alias Patch → L2 Contrastive Mining (anti-overfit) → L3 L2→L1 Distillation → L4 Precedent Memory |

---

## Studio Preview

### 1. Lightweight Ontology Blueprint Graph (Entities · Relations · Hard Constraint Bridges)
![OntoFly Ontology Blueprint Graph](docs/assets/studio-ontology.png)

### 2. Dual-Brain Execution Trace (0ms Pruning · L1 Symbolic · Exact Math Traps)
![OntoFly Dual-Brain Pipeline](docs/assets/studio-dualbrain.png)

---

## 5-Minute Quickstart (Zero External Dependencies)

> **Honest Positioning (Two Explicit Modes):**
> - **Zero External Dependencies** means the core SDK (`ontofly`) requires **0 third-party packages and 0 external infra** (no Neo4j/Redis/LangChain required to start; file SQLite uses **WAL mode + per-op connections**).
> - **Production LLM Mode (Recommended):** Real semantic Right-Brain reasoning & LLM rule mining require configuring `OPENAI_API_KEY` (OpenAI, DeepSeek, Qwen, or local Ollama), with retries, logging, and explicit `llm_degraded` reporting.
> - **Pure Symbolic Mode (No API Key):** Hard constraints, `required` checks, and L1 symbolic rules run at 0ms; semantic/UNKNOWN rules honestly return **`NEEDS_REVIEW`** (or `FAIL_CLOSED`) — **never silently `PASSED`**. (`DemoMockLLMAdapter` is isolated strictly for Studio/CLI demos.)

```bash
git clone https://github.com/chaoking320/OntoFly.git
cd OntoFly
pip install -e .

# 1. Run interactive terminal walkthroughs (Expense / Work-Order / E-Commerce / Custom Pack)
python -m ontofly demo --domain ecommerce
python -m ontofly demo --domain expense
python -m ontofly demo --pack examples/agent_guardrail_pack.json

# 2. Run reproducible benchmarks (Naive All-LLM vs. OntoFly Dual-Brain)
python -m ontofly benchmark --domain expense    # 60.0% LLM reduction (8/20 evals)
python -m ontofly benchmark --domain ecommerce  # 95.8% LLM reduction (1/24 evals)

# 3. Launch the built-in Studio Web UI (http://127.0.0.1:8765)
python -m ontofly serve --domain expense --port 8765
```

To use a real LLM (OpenAI, DeepSeek, Qwen, or any OpenAI-compatible endpoint):
```bash
export OPENAI_API_KEY="sk-..."
export OPENAI_BASE_URL="https://api.openai.com/v1"
export ONTOFLY_MODEL="gpt-4o-mini"
```

---

## How to Use & Deploy (4 Integration Paths)

### 1. Python SDK (Embed into Any Python App / LangGraph / FastAPI)
Define your ontology and rules in a portable JSON pack (see [examples/agent_guardrail_pack.json](examples/agent_guardrail_pack.json)) and audit records in 5 lines:

```python
from ontofly import DualBrainEngine, FlywheelLoop, GroundTruthFeedback, load_domain_pack
from ontofly.adapters.standalone import OpenAICompatLLMAdapter, PlainTextParserAdapter

pack = load_domain_pack("examples/agent_guardrail_pack.json")
llm = OpenAICompatLLMAdapter()  # uses SymbolicOnlyLLMAdapter (NEEDS_REVIEW) if OPENAI_API_KEY is unset
engine = DualBrainEngine(pack["ontology"], llm, PlainTextParserAdapter())
engine.compile_rules(pack["rules"])

# 1) Guardrail audit (sync or `await engine.aaudit(...)`)
res = engine.audit(pack["records"][0], pack["rules"])
print(res.overall_decision, res.metrics)
# FAIL {'total_rules': 3, 'pruned_count': 1, 'left_resolved_count': 1, 'right_brain_count': 1, 'llm_reduction_pct': 66.7}

# 2) Ground-truth flywheel evolution
fw = FlywheelLoop(pack["ontology"], llm)
proposal = fw.record_feedback(res, GroundTruthFeedback(res.run_id, res.record_id, "PASS", "Approved emergency fix"), pack["rules"])
```

### 2. MCP Server (Claude Desktop / Cursor / Any MCP Agent)
OntoFly ships with a **zero-dependency JSON-RPC 2.0 MCP stdio server** exposing `ontofly_get_ontology`, `ontofly_compile_precondition`, `ontofly_audit`, and `ontofly_submit_feedback`.

Run directly:
```bash
python -m ontofly mcp --domain agent_guardrail
```

Or add to `claude_desktop_config.json` / Cursor `mcp.json`:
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

### 3. Docker One-Click Deployment
Run the Studio UI + HTTP API with persistent SQLite storage (`/data/ontofly.db`):

```bash
docker compose up -d
# Studio & HTTP API available at http://localhost:8765
```

### 4. HTTP REST API (For Java / Go / Node.js Teams)
When `ontofly serve` (or Docker) is running on port `8765`, any language can call it over HTTP:

```bash
# Audit a record
curl -s -X POST http://127.0.0.1:8765/api/audit \
  -H "Content-Type: application/json" \
  -d '{"record": {"record_id": "EXP-1", "header": {"dest_country": "VN", "total_amount": 1800}, "lines": [{"category": "lodging", "amount": 1800}], "invoices": [{"invoice_no": "INV-1", "amount": 1800}]}}'

# Compile a natural-language precondition against the ontology
curl -s -X POST http://127.0.0.1:8765/api/compile \
  -H "Content-Type: application/json" \
  -d '{"precondition": "Country = Vietnam AND Category = Hotel"}'
```

---

## Architecture: Core + 5 SPI Ports + Built-in Studio & MCP

```text
+-------------------------------------------------------------------------+
|  Built-in Studio (`ontofly serve`) | MCP (`ontofly mcp`) | REST / SDK   |
+-------------------------------------------------------------------------+
|  OntoFly Core (Pure Python, Zero External Dependencies)                 |
|  - Lightweight Ontology (TBox + Aliases + Hot-Upgrade Versions)         |
|  - Recursive-Descent 3-Valued AST Engine (`TRUE / FALSE / UNKNOWN`)     |
|  - Symbolic-First L1 Gate + Transient FactGraph + ConstraintEngine      |
|  - DualBrainEngine (0ms Left-Brain Gate & L1 + LLM Right Brain)         |
|  - Ground-Truth Flywheel (Diff -> Proposal -> Regression Backtest)      |
+-------------------------------------------------------------------------+
|  5 Pluggable SPI Ports (Ports & Adapters)                               |
|  1. StoragePort  (SQLite default / MySQL / PostgreSQL)                  |
|  2. SearchPort   (InMemory default / Elasticsearch / Qdrant)            |
|  3. LLMPort      (Heuristic or OpenAI-compat / RAGFlow LLMBundle)       |
|  4. ParserPort   (PlainText default / RAGFlow DeepDoc OCR)              |
|  5. LockPort     (ThreadLock default / Redis distributed lock)          |
+-------------------------------------------------------------------------+
```

### Optional Production Plugins (`ontofly[redis,postgres]`)
Keep the core zero-dependency locally, and opt into distributed locks & PostgreSQL persistence in production:

```bash
pip install "ontofly[prod]"  # installs redis>=5.0 and psycopg[binary]>=3.1
```

```python
from ontofly.adapters import PostgresStorageAdapter, RedisLockAdapter

storage = PostgresStorageAdapter(dsn="postgresql://user:pass@localhost:5432/ontofly")
lock = RedisLockAdapter(url="redis://localhost:6379/0")
```

### Plugging into RAGFlow (First-Class Adapter)
```python
from ontofly.adapters.ragflow_adapter import build_ragflow_engine

engine = build_ragflow_engine(
    ontology=my_ontology,
    rules=my_rules,
    llm_bundle=ragflow_llm_bundle,
    ocr_parser=ragflow_ocr,
    es_conn=ragflow_es_conn,
    redis_lock_factory=ragflow_redis_lock_factory,
)
result = engine.audit(record_dict, my_rules)
```

---

## Roadmap

- [x] **v0.1**: Lightweight Ontology, 3-Valued AST Left Brain, Dual-Brain Engine, Ground-Truth Flywheel, Studio UI, RAGFlow Adapter
- [x] **v0.2**: Nested parentheses AST parser, L1 Symbolic-First execution (`0ms / 0 Token`), regression-aware backtest, JSON domain packs (`agent_guardrail`), `benchmark` CLI
- [x] **v0.3**: Zero-dependency **MCP stdio Server (`ontofly mcp`)**, **Dockerfile & Docker Compose**, Obsidian Blueprint Ontology Graph UI, 5-step interactive Guided Tour, full CN/EN data localization
- [x] **v0.4**: Enhanced Safe DSL (field-to-field, arithmetic, `SUM/COUNT/MAX/MIN`, `IN`), auto `required` enforcement, fail-safe `SymbolicOnlyLLMAdapter` & `FAIL_CLOSED`, SQLite WAL concurrency, async `aaudit()`, 4-Layer Flywheel core, E-Commerce risk-control pack
- [x] **v0.5**: Optional production plugins (`ontofly[redis,postgres]` — `RedisLockAdapter` & `PostgresStorageAdapter`), Studio 4-Layer Flywheel Workbench (L2 Batch Mining, L3 L2→L1 Symbolic Distillation, L4 Precedent Memory), live in-memory LLM Config modal

---

## Community & Contributing

- **Issues & PRs**: [GitHub Issues](https://github.com/chaoking320/OntoFly/issues)
- **Discussions**: Share your domain packs and agent guardrail rules in [GitHub Discussions](https://github.com/chaoking320/OntoFly/discussions).
- **WeChat / 微信交流**: Welcome to follow the author's WeChat Official Account **T-Superman** (or add WeChat with note `OntoFly` to join the Neuro-Symbolic & AI Agent Engineering group).

## License

[Apache-2.0](LICENSE)
