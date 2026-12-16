"""Tests for RAGFlowAdapter SPI compatibility using duck-typed stubs."""

import json
from contextlib import contextmanager

from ontofly.adapters.ragflow_adapter import build_ragflow_engine
from ontofly.demos import get_expense_demo


class _StubLLMBundle:
    def __init__(self) -> None:
        self.calls = 0

    def chat(self, system, history, gen_conf=None):
        self.calls += 1
        return json.dumps(
            {
                "items": [
                    {
                        "rule_id": "R_EXP_01",
                        "decision": "FAILED",
                        "reason": "Stub LLMBundle caught cap violation",
                        "evidence": ["amount=900"],
                    }
                ]
            }
        )


class _StubOCR:
    def parse(self, attachments):
        return f"OCR_EXTRACTED: {attachments}"


class _StubES:
    def __init__(self) -> None:
        self.indexed = []

    def bulk_index(self, index_name, docs):
        self.indexed.append((index_name, len(docs)))


@contextmanager
def _stub_redis_lock(key, timeout=10.0):
    yield


def test_ragflow_adapter_drop_in():
    demo = get_expense_demo()
    llm = _StubLLMBundle()
    es = _StubES()

    engine = build_ragflow_engine(
        ontology=demo["ontology"],
        rules=demo["rules"],
        llm_bundle=llm,
        ocr_parser=_StubOCR(),
        es_conn=es,
        redis_lock_factory=_stub_redis_lock,
    )
    assert es.indexed == [("ontofly_rules", len(demo["rules"]))]

    rec = dict(demo["records"][0])
    rec["attachments"] = ["hotel_receipt.pdf"]
    res = engine.audit(rec, demo["rules"])
    assert llm.calls == 1
    assert res.overall_decision == "FAIL"
    assert res.item_results[0].reason == "Stub LLMBundle caught cap violation"
