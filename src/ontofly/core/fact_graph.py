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
    unknown_enum_values: dict[str, list[Any]] = field(default_factory=dict)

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
        out: dict[str, Any] = {
            "domain": self.domain,
            "entities": self.entities,
            "precheck_results": self.precheck_results,
        }
        if self.unknown_enum_values:
            out["unknown_enum_values"] = self.unknown_enum_values
        return out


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
        if isinstance(val, bool):
            return val
        cleaned = val.strip().replace(",", "").lstrip("¥￥$€£").strip() if isinstance(val, str) else val
        try:
            return float(cleaned)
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
        unknown_enums: dict[str, list[Any]] = {}
        for ent_name, ent_def in self.ontology.entities.items():
            if ent_def.is_collection:
                entities_out[ent_name] = self._extract_collection(ent_name, ent_def, record, unknown_enums)
            else:
                entities_out[ent_name] = self._extract_scalar(ent_name, ent_def, record, unknown_enums)
        return FactGraph(
            domain=self.ontology.domain,
            entities=entities_out,
            unknown_enum_values=unknown_enums,
        )

    def _record_if_unknown_enum(
        self,
        ent_name: str,
        prop_def: PropertyDef,
        coerced: Any,
        unknown_enums: dict[str, list[Any]],
    ) -> None:
        if prop_def.strict_values and prop_def.value_aliases and isinstance(coerced, str):
            norm_v = coerced.strip().lower()
            if norm_v and norm_v not in prop_def.canonical_values():
                key = f"{ent_name}.{prop_def.name}"
                bucket = unknown_enums.setdefault(key, [])
                if coerced not in bucket:
                    bucket.append(coerced)

    def _extract_scalar(
        self,
        ent_name: str,
        ent_def: EntityDef,
        record: dict[str, Any],
        unknown_enums: dict[str, list[Any]],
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
                coerced = _coerce_prop_value(prop_def, raw, self.ontology, ent_name)
                extracted[prop_name] = coerced
                self._record_if_unknown_enum(ent_name, prop_def, coerced, unknown_enums)
        return extracted

    def _extract_collection(
        self,
        ent_name: str,
        ent_def: EntityDef,
        record: dict[str, Any],
        unknown_enums: dict[str, list[Any]],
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
                    coerced = _coerce_prop_value(prop_def, raw, self.ontology, ent_name)
                    item_dict[prop_name] = coerced
                    self._record_if_unknown_enum(ent_name, prop_def, coerced, unknown_enums)
            if item_dict:
                items_out.append(item_dict)
        return items_out


_CONSTRAINT_REQUIRED_KEYS: dict[str, tuple[str, ...]] = {
    "sum_equals": ("left_entity", "left_prop", "right_entity", "right_prop"),
    "unique_field": ("entity", "prop"),
    "max_value": ("entity", "prop", "limit"),
    "min_value": ("entity", "prop", "limit"),
    "required_if": ("if_entity", "if_prop", "if_value", "require_entity", "require_prop"),
    "field_compare": ("left_entity", "left_prop", "op", "right_entity", "right_prop"),
    "count_max": ("entity", "limit"),
    "count_min": ("entity", "limit"),
}


def _parse_numeric_values(raw_vals: list[Any]) -> tuple[list[float], list[Any]]:
    """Parse numeric values safely, rejecting booleans and non-numeric strings."""
    parsed: list[float] = []
    invalid: list[Any] = []
    for v in raw_vals:
        if isinstance(v, bool):
            invalid.append(v)
            continue
        try:
            parsed.append(float(v))
        except (TypeError, ValueError):
            invalid.append(v)
    return parsed, invalid


class ConstraintEngine:
    """Run deterministic cross-field, cross-entity, and required-property constraints on FactGraph."""

    def __init__(self, ontology: Ontology) -> None:
        self.ontology = ontology

    @staticmethod
    def validate_constraint(c: ConstraintDef) -> None:
        """Validate constraint kind and required config keys."""
        if c.kind not in _CONSTRAINT_REQUIRED_KEYS:
            raise ValueError(f"Unknown constraint kind '{c.kind}' in constraint '{c.id}'")
        missing = [k for k in _CONSTRAINT_REQUIRED_KEYS[c.kind] if k not in c.config]
        if missing:
            raise ValueError(
                f"Constraint '{c.id}' ({c.kind}) missing required config keys: {missing}"
            )
        if c.kind == "field_compare" and c.config["op"] not in {"==", "!=", ">", ">=", "<", "<="}:
            raise ValueError(
                f"Constraint '{c.id}' (field_compare) has invalid op '{c.config['op']}'"
            )

    def _check_required_properties(self, fact_graph: FactGraph) -> list[dict[str, Any]]:
        findings: list[dict[str, Any]] = []
        for ent_name, ent_def in self.ontology.entities.items():
            req_props = [p for p in ent_def.properties.values() if p.required]
            if not req_props:
                continue
            ent_data = fact_graph.entities.get(ent_name)
            if not ent_def.is_collection:
                row = ent_data if isinstance(ent_data, dict) else {}
                for prop in req_props:
                    val = row.get(prop.name)
                    if val is None or (isinstance(val, str) and not val.strip()):
                        findings.append(
                            {
                                "id": f"REQ_{ent_name}_{prop.name}",
                                "name": f"Required: {ent_name}.{prop.name}",
                                "kind": "required",
                                "status": "FAILED",
                                "detail": f"Missing required property {ent_name}.{prop.name}",
                                "message": f"Required field '{ent_name}.{prop.name}' is missing.",
                            }
                        )
            else:
                rows = ent_data if isinstance(ent_data, list) else []
                if not rows:
                    continue
                for prop in req_props:
                    bad_idx = [
                        idx
                        for idx, r in enumerate(rows)
                        if r.get(prop.name) is None or (isinstance(r.get(prop.name), str) and not str(r.get(prop.name)).strip())
                    ]
                    if bad_idx:
                        findings.append(
                            {
                                "id": f"REQ_{ent_name}_{prop.name}",
                                "name": f"Required: {ent_name}.{prop.name}",
                                "kind": "required",
                                "status": "FAILED",
                                "detail": f"Missing required property {ent_name}.{prop.name} at items {bad_idx}",
                                "message": f"Required field '{ent_name}.{prop.name}' is missing in collection items.",
                            }
                        )
        return findings

    def run(self, fact_graph: FactGraph) -> list[dict[str, Any]]:
        for c in self.ontology.constraints:
            self.validate_constraint(c)
        results: list[dict[str, Any]] = self._check_required_properties(fact_graph)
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
            left_vals, left_bad = _parse_numeric_values(fg.get_values(left_ent, left_prop))
            right_vals, right_bad = _parse_numeric_values(fg.get_values(right_ent, right_prop))
            if left_bad or right_bad:
                return {
                    "id": c.id,
                    "name": c.name,
                    "status": "FAILED",
                    "detail": f"Invalid numeric values: left_invalid={left_bad}, right_invalid={right_bad}",
                    "message": c.message or "Invalid numeric value in sum_equals constraint.",
                }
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
            vals, bad_vals = _parse_numeric_values(fg.get_values(ent_name, prop_name))
            if bad_vals:
                return {
                    "id": c.id,
                    "name": c.name,
                    "status": "FAILED",
                    "detail": f"Invalid numeric values for {ent_name}.{prop_name}: {bad_vals}",
                    "message": c.message or f"Non-numeric value in {ent_name}.{prop_name}",
                }
            if not vals:
                return {"id": c.id, "name": c.name, "status": "SKIPPED", "detail": "No values"}
            over = [v for v in vals if v > limit]
            ok = len(over) == 0
            return {
                "id": c.id,
                "name": c.name,
                "status": "PASSED" if ok else "FAILED",
                "detail": f"values={vals}, max_limit={limit}",
                "message": "" if ok else c.message,
            }

        if c.kind == "min_value":
            ent_name, prop_name = cfg["entity"], cfg["prop"]
            limit = float(cfg["limit"])
            vals, bad_vals = _parse_numeric_values(fg.get_values(ent_name, prop_name))
            if bad_vals:
                return {
                    "id": c.id,
                    "name": c.name,
                    "status": "FAILED",
                    "detail": f"Invalid numeric values for {ent_name}.{prop_name}: {bad_vals}",
                    "message": c.message or f"Non-numeric value in {ent_name}.{prop_name}",
                }
            if not vals:
                return {"id": c.id, "name": c.name, "status": "SKIPPED", "detail": "No values"}
            under = [v for v in vals if v < limit]
            ok = len(under) == 0
            return {
                "id": c.id,
                "name": c.name,
                "status": "PASSED" if ok else "FAILED",
                "detail": f"values={vals}, min_limit={limit}",
                "message": "" if ok else c.message,
            }

        if c.kind == "field_compare":
            left_ent, left_prop = cfg["left_entity"], cfg["left_prop"]
            right_ent, right_prop = cfg["right_entity"], cfg["right_prop"]
            op = cfg["op"]
            l_vals = fg.get_values(left_ent, left_prop)
            r_vals = fg.get_values(right_ent, right_prop)
            if not l_vals or not r_vals:
                return {"id": c.id, "name": c.name, "status": "SKIPPED", "detail": "Missing values for field comparison"}
            lv, rv = l_vals[0], r_vals[0]
            if op == "==":
                ok = str(lv).strip().lower() == str(rv).strip().lower() if isinstance(lv, str) and isinstance(rv, str) else lv == rv
            elif op == "!=":
                ok = str(lv).strip().lower() != str(rv).strip().lower() if isinstance(lv, str) and isinstance(rv, str) else lv != rv
            else:
                l_nums, l_bad = _parse_numeric_values([lv])
                r_nums, r_bad = _parse_numeric_values([rv])
                if l_bad or r_bad:
                    return {
                        "id": c.id,
                        "name": c.name,
                        "status": "FAILED",
                        "detail": f"Invalid numeric values in field_compare: left={lv!r}, right={rv!r}",
                        "message": c.message or "Non-numeric value in field comparison.",
                    }
                ln, rn = l_nums[0], r_nums[0]
                if op == ">":
                    ok = ln > rn
                elif op == ">=":
                    ok = ln >= rn
                elif op == "<":
                    ok = ln < rn
                else:
                    ok = ln <= rn
            return {
                "id": c.id,
                "name": c.name,
                "status": "PASSED" if ok else "FAILED",
                "detail": f"{left_ent}.{left_prop}={lv} {op} {right_ent}.{right_prop}={rv}",
                "message": "" if ok else c.message,
            }

        if c.kind in {"count_max", "count_min"}:
            ent_name = cfg["entity"]
            limit = int(cfg["limit"])
            ent_data = fg.entities.get(ent_name)
            cnt = len(ent_data) if isinstance(ent_data, list) else (1 if ent_data else 0)
            ok = cnt <= limit if c.kind == "count_max" else cnt >= limit
            return {
                "id": c.id,
                "name": c.name,
                "status": "PASSED" if ok else "FAILED",
                "detail": f"{ent_name} count={cnt}, limit={limit}",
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

        raise ValueError(f"Unknown constraint kind: {c.kind}")
