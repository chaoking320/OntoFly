"""Transient FactGraph extraction and deterministic ConstraintEngine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .ontology import ConstraintDef, EntityDef, Ontology, PropertyDef


@dataclass
class FactGraph:
    """In-memory transient ABox extracted from a single record."""

    domain: str
    entities: dict[str, dict[str, Any] | list[dict[str, Any]]] = field(default_factory=dict)
    precheck_results: list[dict[str, Any]] = field(default_factory=list)

    def get_values(self, entity_name: str, prop_name: str) -> list[Any]:
        """Return all extracted values for (entity_name, prop_name)."""
        data = self.entities.get(entity_name)
        if data is None:
            return []
        if isinstance(data, list):
            vals = [item[prop_name] for item in data if prop_name in item and item[prop_name] is not None]
            return vals
        if isinstance(data, dict):
            if prop_name in data and data[prop_name] is not None:
                return [data[prop_name]]
        return []

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "entities": self.entities,
            "precheck_results": self.precheck_results,
        }


def _lookup_key(payload: dict[str, Any], candidates: list[str]) -> Any:
    for key in candidates:
        if key in payload:
            return payload[key]
    lower_map = {k.lower(): v for k, v in payload.items()}
    for key in candidates:
        if key.lower() in lower_map:
            return lower_map[key.lower()]
    return None


def _coerce_prop_value(prop: PropertyDef, raw: Any, ontology: Ontology, ent_name: str) -> Any:
    val = ontology.normalize_value(ent_name, prop.name, raw)
    if val is None:
        return None
    if prop.type == "number":
        try:
            return float(val)
        except (TypeError, ValueError):
            return val
    if prop.type == "boolean":
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            if val.strip().lower() in {"true", "1", "yes", "是"}:
                return True
            if val.strip().lower() in {"false", "0", "no", "否"}:
                return False
    return val


class FactExtractor:
    """Extract normalized FactGraph from heterogeneous raw record JSON."""

    def __init__(self, ontology: Ontology) -> None:
        self.ontology = ontology

    def extract(self, record: dict[str, Any]) -> FactGraph:
        entities_out: dict[str, dict[str, Any] | list[dict[str, Any]]] = {}
        for ent_name, ent_def in self.ontology.entities.items():
            if ent_def.is_collection:
                entities_out[ent_name] = self._extract_collection(ent_name, ent_def, record)
            else:
                entities_out[ent_name] = self._extract_scalar(ent_name, ent_def, record)
        return FactGraph(domain=self.ontology.domain, entities=entities_out)

    def _extract_scalar(
        self, ent_name: str, ent_def: EntityDef, record: dict[str, Any]
    ) -> dict[str, Any]:
        # Try nested sub-dict first, then top-level record
        sub = _lookup_key(record, [ent_name, *ent_def.source_keys, *ent_def.aliases])
        source_dict = sub if isinstance(sub, dict) else record

        extracted: dict[str, Any] = {}
        for prop_name, prop_def in ent_def.properties.items():
            candidates = [prop_name, *prop_def.source_keys, *prop_def.aliases]
            raw = _lookup_key(source_dict, candidates)
            if raw is None and source_dict is not record:
                raw = _lookup_key(record, candidates)
            if raw is not None:
                extracted[prop_name] = _coerce_prop_value(
                    prop_def, raw, self.ontology, ent_name
                )
        return extracted

    def _extract_collection(
        self, ent_name: str, ent_def: EntityDef, record: dict[str, Any]
    ) -> list[dict[str, Any]]:
        raw_list = _lookup_key(record, [ent_name, *ent_def.source_keys, *ent_def.aliases])
        if not isinstance(raw_list, list):
            return []

        items_out: list[dict[str, Any]] = []
        for row in raw_list:
            if not isinstance(row, dict):
                continue
            item_dict: dict[str, Any] = {}
            for prop_name, prop_def in ent_def.properties.items():
                candidates = [prop_name, *prop_def.source_keys, *prop_def.aliases]
                raw = _lookup_key(row, candidates)
                if raw is not None:
                    item_dict[prop_name] = _coerce_prop_value(
                        prop_def, raw, self.ontology, ent_name
                    )
            if item_dict:
                items_out.append(item_dict)
        return items_out


class ConstraintEngine:
    """Run deterministic cross-field & cross-entity constraints on FactGraph."""

    def __init__(self, ontology: Ontology) -> None:
        self.ontology = ontology

    def run(self, fact_graph: FactGraph) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for c in self.ontology.constraints:
            res = self._eval_constraint(c, fact_graph)
            results.append(res)
        fact_graph.precheck_results = results
        return results

    def _eval_constraint(self, c: ConstraintDef, fg: FactGraph) -> dict[str, Any]:
        cfg = c.config
        if c.kind == "sum_equals":
            left_ent, left_prop = cfg["left_entity"], cfg["left_prop"]
            right_ent, right_prop = cfg["right_entity"], cfg["right_prop"]
            tol = float(cfg.get("tolerance", 0.02))
            left_vals = [float(v) for v in fg.get_values(left_ent, left_prop)]
            right_vals = [float(v) for v in fg.get_values(right_ent, right_prop)]
            if not left_vals or not right_vals:
                return {
                    "id": c.id,
                    "name": c.name,
                    "status": "SKIPPED",
                    "detail": "Missing values for sum comparison",
                }
            left_sum, right_sum = sum(left_vals), sum(right_vals)
            ok = abs(left_sum - right_sum) <= tol
            return {
                "id": c.id,
                "name": c.name,
                "status": "PASSED" if ok else "FAILED",
                "detail": (
                    f"{left_ent}.{left_prop}={left_sum:.2f} vs "
                    f"{right_ent}.{right_prop}={right_sum:.2f}"
                ),
                "message": "" if ok else c.message,
            }

        if c.kind == "unique_field":
            ent_name, prop_name = cfg["entity"], cfg["prop"]
            vals = fg.get_values(ent_name, prop_name)
            seen: set[Any] = set()
            dups: list[Any] = []
            for v in vals:
                if v in seen and v not in dups:
                    dups.append(v)
                seen.add(v)
            ok = len(dups) == 0
            return {
                "id": c.id,
                "name": c.name,
                "status": "PASSED" if ok else "FAILED",
                "detail": f"Checked {len(vals)} values; duplicates={dups}",
                "message": "" if ok else c.message,
            }

        if c.kind == "max_value":
            ent_name, prop_name = cfg["entity"], cfg["prop"]
            limit = float(cfg["limit"])
            vals = [float(v) for v in fg.get_values(ent_name, prop_name)]
            if not vals:
                return {"id": c.id, "name": c.name, "status": "SKIPPED", "detail": "No values"}
            over = [v for v in vals if v > limit]
            ok = len(over) == 0
            return {
                "id": c.id,
                "name": c.name,
                "status": "PASSED" if ok else "FAILED",
                "detail": f"values={vals}, limit={limit}",
                "message": "" if ok else c.message,
            }

        if c.kind == "required_if":
            cond_ent, cond_prop, cond_val = (
                cfg["if_entity"],
                cfg["if_prop"],
                cfg["if_value"],
            )
            req_ent, req_prop = cfg["require_entity"], cfg["require_prop"]
            cond_vals = fg.get_values(cond_ent, cond_prop)
            triggered = any(str(v).lower() == str(cond_val).lower() for v in cond_vals)
            if not triggered:
                return {"id": c.id, "name": c.name, "status": "PASSED", "detail": "Condition not triggered"}
            req_vals = fg.get_values(req_ent, req_prop)
            ok = any(bool(str(v).strip()) for v in req_vals)
            return {
                "id": c.id,
                "name": c.name,
                "status": "PASSED" if ok else "FAILED",
                "detail": f"Triggered {cond_ent}.{cond_prop}={cond_val}; {req_ent}.{req_prop}={req_vals}",
                "message": "" if ok else c.message,
            }

        return {"id": c.id, "name": c.name, "status": "SKIPPED", "detail": f"Unknown kind {c.kind}"}
