"""Tests for OntoFly v0.7.0: full Ontology CRUD, Studio visual endpoints, and Static I18N Integrity."""

from __future__ import annotations

import json
import re
import threading
import urllib.request
from pathlib import Path
from typing import Any

from ontofly.core.ontology import ConstraintDef, EntityDef, PropertyDef, RelationDef
from ontofly.demos import get_ecommerce_demo
from ontofly.studio.server import create_studio_server


def test_core_ontology_full_crud_and_cascade_delete():
    onto = get_ecommerce_demo()["ontology"]
    v0 = onto.version

    # Create VIP entity & property
    v1 = onto.upsert_entity(EntityDef(name="VIP", aliases=["会员等级"], is_collection=False, source_keys=["vip"]))
    assert v1 == v0 + 1
    onto.add_property("VIP", PropertyDef(name="tier", type="string", aliases=["等级", "会员档位"]))
    assert "tier" in onto.entities["VIP"].properties

    # Add relation Order -> VIP
    onto.add_relation(RelationDef(name="has_vip", source_entity="Order", target_entity="VIP"))
    assert any(r.name == "has_vip" and r.target_entity == "VIP" for r in onto.relations)

    # Add & delete constraint
    onto.add_constraint(
        ConstraintDef(
            id="C_TEST_MAX",
            name="Test Max",
            kind="max_value",
            config={"entity": "Order", "prop": "total_amount", "limit": 99999},
        )
    )
    assert any(c.id == "C_TEST_MAX" for c in onto.constraints)
    onto.delete_constraint("C_TEST_MAX")
    assert all(c.id != "C_TEST_MAX" for c in onto.constraints)

    # Delete alias & property
    onto.delete_alias("VIP", "tier", "会员档位")
    assert "会员档位" not in onto.entities["VIP"].properties["tier"].aliases
    onto.delete_property("VIP", "tier")
    assert "tier" not in onto.entities["VIP"].properties

    # Cascade delete entity removes relations referencing VIP
    onto.delete_entity("VIP")
    assert "VIP" not in onto.entities
    assert all(r.target_entity != "VIP" for r in onto.relations)


def test_studio_ontology_crud_endpoints_and_reset():
    server = create_studio_server(host="127.0.0.1", port=0, initial_domain="ecommerce")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"

        def _post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
            req = urllib.request.Request(
                f"{base}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                return json.loads(resp.read().decode("utf-8"))

        # 1. Create VIP entity + field + relation Order -> VIP
        snap = _post("/api/ontology/entity/upsert", {"name": "VIP", "aliases": ["会员"], "is_collection": False})
        assert "VIP" in snap["ontology"]["entities"]

        snap = _post("/api/ontology/property", {"entity": "VIP", "prop_name": "vip_score", "prop_type": "number", "aliases": ["积分"]})
        assert "vip_score" in snap["ontology"]["entities"]["VIP"]["properties"]

        snap = _post("/api/ontology/relation/add", {"name": "has_vip", "source_entity": "Order", "target_entity": "VIP"})
        assert any(r["name"] == "has_vip" for r in snap["ontology"]["relations"])

        # 2. Delete property & reset restores clean state
        snap = _post("/api/ontology/property/delete", {"entity": "VIP", "prop_name": "vip_score"})
        assert "vip_score" not in snap["ontology"]["entities"]["VIP"]["properties"]

        snap_reset = _post("/api/reset", {})
        assert "VIP" not in snap_reset["ontology"]["entities"]
    finally:
        server.shutdown()
        server.server_close()


def test_studio_static_i18n_keys_complete():
    """Ensure every key in applyStaticI18n() textIds exists in BOTH I18N.zh and I18N.en."""
    html = Path(__file__).resolve().parents[1] / "src" / "ontofly" / "studio" / "index.html"
    src = html.read_text(encoding="utf-8")

    m_ids = re.search(r"const textIds = \[(.*?)\];", src, re.DOTALL)
    assert m_ids is not None
    ids = re.findall(r"'([^']+)'", m_ids.group(1))
    assert len(ids) >= 30

    m_zh = re.search(r"zh:\s*\{(.*?)\n  \},\n  en:", src, re.DOTALL)
    m_en = re.search(r"en:\s*\{(.*?)\n  \},\n\};", src, re.DOTALL)
    assert m_zh is not None and m_en is not None
    zh_block, en_block = m_zh.group(1), m_en.group(1)

    missing_zh = [k for k in ids if not re.search(rf"\b{re.escape(k)}\s*:", zh_block)]
    missing_en = [k for k in ids if not re.search(rf"\b{re.escape(k)}\s*:", en_block)]
    assert missing_zh == [], f"Missing keys in I18N.zh: {missing_zh}"
    assert missing_en == [], f"Missing keys in I18N.en: {missing_en}"
    assert "id=\"tour-stepper\"" in src
    assert "function findPropDef(" in src


def test_studio_pack_export_import_and_ecommerce_distillation():
    server = create_studio_server(host="127.0.0.1", port=0, initial_domain="ecommerce")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"

        def _post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
            req = urllib.request.Request(
                f"{base}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                return json.loads(resp.read().decode("utf-8"))

        # 1. Default ecommerce domain should distill L2 rule R_EC_05
        dist_res = _post("/api/flywheel/distill", {})
        assert any(p["target_rule_id"] == "R_EC_05" and p["kind"] == "DISTILL_TO_SYMBOLIC" for p in dist_res["created"])

        # 2. Export pack JSON
        with urllib.request.urlopen(f"{base}/api/pack/export") as resp:
            assert "attachment;" in (resp.headers.get("Content-Disposition") or "")
            exported = json.loads(resp.read().decode("utf-8"))
        assert exported["domain"] == "ecommerce"
        assert "Order" in exported["ontology"]["entities"]

        # 3. Modify exported pack as custom domain & import back
        exported["domain"] = "custom_pack_test"
        exported["ontology"]["domain"] = "custom_pack_test"
        exported["ontology"]["entities"]["Customer"] = {
            "name": "Customer",
            "aliases": ["客户"],
            "is_collection": False,
            "source_keys": ["customer"],
            "properties": {
                "code": {
                    "name": "code",
                    "type": "string",
                    "aliases": ["客户编码"],
                    "value_aliases": {},
                    "source_keys": ["code"],
                    "required": False,
                    "role": "text",
                }
            },
        }
        snap = _post("/api/pack/import", exported)
        assert snap["current_domain"] == "custom_pack_test"
        assert "Customer" in snap["ontology"]["entities"]
    finally:
        server.shutdown()
        server.server_close()
