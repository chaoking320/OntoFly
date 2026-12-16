# OntoFly

> **Neuro-Symbolic Rule & Guardrail Middleware for AI Agents**  
> Lightweight Ontology + 3-Valued AST Left Brain (L1 Symbolic) + LLM Right Brain + Ground-Truth Self-Evolution.

[![CI](https://github.com/chaoking320/OntoFly/actions/workflows/ci.yml/badge.svg)](https://github.com/chaoking320/OntoFly/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-ontofly.demo.shanyiai.site-brightgreen.svg)](https://ontofly.demo.shanyiai.site)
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

**OntoFly** bridges both worlds as a **zero-dependency Python middleware + built-in bilingual Studio UI**:

| Dimension | Traditional Rule Engine (Drools) | Naive RAG + LLM | **OntoFly (Neuro-Symbolic Flywheel)** |
| :--- | :--- | :--- | :--- |
| **Rule Authoring** | Hand-coded DSL / Java | Raw text chunks | Natural-language preconditions compiled against a **Lightweight Ontology** |
| **Missing Fields / Unknown Terms** | Crashes or silently skips | Hallucinates | **3-Valued Logic (`TRUE / FALSE / UNKNOWN`)**: only `FALSE` prunes at 0ms; `UNKNOWN` safely passes to LLM |
| **Symbolic-First Execution (L1)** | All-or-nothing | Pays LLM tokens for simple math | Optional `check` expression resolves deterministic rules in **0ms / 0 Tokens**; only semantic rules hit the LLM |
| **Math & Cross-Field Checks** | Hand-coded | Unreliable LLM arithmetic | Declarative `ConstraintEngine` (`sum_equals`, `unique_field`, `max_value`, `required_if`) |
| **Self-Evolution** | Manual code changes | Manual prompt tweaking | **Ground-Truth Flywheel**: diffs AI vs. human verdict → proposes grounded rules → regression backtest → adopt |

---

## Built-in Studio Preview

![OntoFly Studio Preview](docs/assets/studio-preview.png)

> Interactive **bilingual (中文 / EN)** Studio UI with a 3-step guided walkthrough, 4-column Left-Brain execution trace, deterministic constraint prechecks, and ground-truth flywheel backtesting.

---

## 5-Minute Quickstart (Zero External Dependencies)

Works out-of-the-box with Python 3.10+ (SQLite + in-memory search + heuristic/OpenAI-compatible LLM):

```bash
git clone https://github.com/chaoking320/OntoFly.git
cd OntoFly
pip install -e .

# 1. Run interactive terminal walkthroughs (Expense Audit / Work-Order Triage / Custom Pack)
python -m ontofly demo --domain expense
python -m ontofly demo --pack examples/agent_guardrail_pack.json

# 2. Run the Naive All-LLM vs. OntoFly Dual-Brain benchmark
python -m ontofly benchmark --domain expense

# 3. Launch the built-in Studio Web UI (http://127.0.0.1:8765)
python -m ontofly serve --domain expense --port 8765
```

To use a real LLM instead of the zero-key heuristic fallback:
```bash
export OPENAI_API_KEY="sk-..."
export OPENAI_BASE_URL="https://api.openai.com/v1"   # optional, any OpenAI-compatible endpoint
export ONTOFLY_MODEL="gpt-4o-mini"                  # optional
```

---

## Declarative Domain Packs (No Python Required)

Define any domain (AI Agent tool-call guardrails, expense audit, contract review, ops triage) in a portable JSON pack — see [examples/agent_guardrail_pack.json](examples/agent_guardrail_pack.json):

```python
from ontofly import DualBrainEngine, load_domain_pack
from ontofly.adapters.standalone import HeuristicLLMAdapter, PlainTextParserAdapter

pack = load_domain_pack("examples/agent_guardrail_pack.json")
engine = DualBrainEngine(pack["ontology"], HeuristicLLMAdapter(), PlainTextParserAdapter())
engine.compile_rules(pack["rules"])

result = engine.audit(pack["records"][0], pack["rules"])
print(result.overall_decision, result.metrics)
# FAIL {'total_rules': 3, 'pruned_count': 1, 'left_resolved_count': 1, 'right_brain_count': 1, 'llm_reduction_pct': 66.7}
```

---

## Architecture: Core + 5 SPI Ports + Built-in Studio

```text
+-----------------------------------------------------------------------+
|  Built-in Studio UI (`ontofly serve`)  |  AI Agents / RAGFlow / Apps  |
+-----------------------------------------------------------------------+
|  OntoFly Core (Pure Python, Zero External Dependencies)               |
|  - Lightweight Ontology (TBox + Aliases + Hot-Upgrade Versions)       |
|  - Recursive-Descent 3-Valued AST Engine (`TRUE / FALSE / UNKNOWN`)   |
|  - Symbolic-First L1 Gate + Transient FactGraph + ConstraintEngine    |
|  - DualBrainEngine (0ms Left-Brain Gate & L1 + LLM Right Brain)       |
|  - Ground-Truth Flywheel (Diff -> Proposal -> Regression Backtest)    |
+-----------------------------------------------------------------------+
|  5 Pluggable SPI Ports (Ports & Adapters)                             |
|  1. StoragePort  (SQLite default / MySQL / PostgreSQL)                |
|  2. SearchPort   (InMemory default / Elasticsearch / Qdrant)          |
|  3. LLMPort      (Heuristic or OpenAI-compat / RAGFlow LLMBundle)     |
|  4. ParserPort   (PlainText default / RAGFlow DeepDoc OCR)            |
|  5. LockPort     (ThreadLock default / Redis distributed lock)        |
+-----------------------------------------------------------------------+
```

### Plugging into RAGFlow (First-Class Adapter)

OntoFly ships with `ontofly.adapters.ragflow_adapter.build_ragflow_engine(...)` so you can drop it into a RAGFlow deployment without modifying RAGFlow's core codebase:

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
- [x] **v0.2**: Nested parentheses AST parser, L1 Symbolic-First execution (`0ms / 0 Token`), regression-aware backtest, JSON domain packs (`agent_guardrail`), bilingual Studio UI (`中文 / EN`), `benchmark` CLI
- [ ] **v0.3**: MCP Server (`ontofly mcp`) for Claude / Cursor / LangGraph / Dify, cross-field arithmetic in AST (`amount > days * 500`), automatic alias proposals in Studio

---

## Community & Contributing

- **Issues & PRs**: [GitHub Issues](https://github.com/chaoking320/OntoFly/issues)
- **Discussions**: Share your domain packs, agent guardrail rules, or neuro-symbolic ideas in [GitHub Discussions](https://github.com/chaoking320/OntoFly/discussions).
- **WeChat / 微信交流**: Welcome to follow the author's WeChat Official Account **T-Superman** (or add WeChat with note `OntoFly` to join the Neuro-Symbolic & AI Agent Engineering group).

## License

[Apache-2.0](LICENSE)
