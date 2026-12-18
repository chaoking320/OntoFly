"""Lightweight domain-agnostic TBox ontology metamodel."""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any


@dataclass
class PropertyDef:
    """Attribute definition inside an entity."""

    name: str
    type: str = "string"
    aliases: list[str] = field(default_factory=list)
    value_aliases: dict[str, str] = field(default_factory=dict)
    source_keys: list[str] = field(default_factory=list)
    required: bool = False
    role: str = ""  # "identifier" | "dimension" | "metric" | "text"
    strict_values: bool = False

    def canonical_values(self) -> set[str]:
        """Return lower-cased canonical values defined by value_aliases."""
        return {v.strip().lower() for v in self.value_aliases.values() if v.strip()}

    def effective_role(self) -> str:
        """Return explicit property role or infer a safe default."""
        if self.role.strip():
            return self.role.strip().lower()
        low = self.name.lower()
        if low.endswith(("_id", "_no", "_code", "_uuid")) or low in {
            "id",
            "uuid",
            "record_id",
            "order_id",
            "invoice_no",
            "product_id",
            "sku_id",
            "item_id",
        }:
            return "identifier"
        if self.type == "number":
            return "metric"
        if self.type == "boolean" or self.value_aliases:
            return "dimension"
        if any(
            kw in low
            for kw in (
                "remark",
                "note",
                "desc",
                "reason",
                "comment",
                "text",
                "justification",
                "summary",
                "prompt",
                "sql",
            )
        ):
            return "text"
        return "dimension"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.type,
            "aliases": list(self.aliases),
            "value_aliases": dict(self.value_aliases),
            "source_keys": list(self.source_keys),
            "required": self.required,
            "role": self.effective_role(),
            "strict_values": self.strict_values,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PropertyDef:
        return cls(
            name=data["name"],
            type=data.get("type", "string"),
            aliases=list(data.get("aliases", [])),
            value_aliases=dict(data.get("value_aliases", {})),
            source_keys=list(data.get("source_keys", [])),
            required=bool(data.get("required", False)),
            role=str(data.get("role", "")),
            strict_values=bool(data.get("strict_values", False)),
        )


@dataclass
class EntityDef:
    """Entity definition (scalar or collection) in a lightweight ontology."""

    name: str
    aliases: list[str] = field(default_factory=list)
    is_collection: bool = False
    source_keys: list[str] = field(default_factory=list)
    properties: dict[str, PropertyDef] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "aliases": list(self.aliases),
            "is_collection": self.is_collection,
            "source_keys": list(self.source_keys),
            "properties": {k: v.to_dict() for k, v in self.properties.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EntityDef:
        raw_props = data.get("properties", {})
        props = {
            k: PropertyDef.from_dict(v if isinstance(v, dict) else {"name": k})
            for k, v in raw_props.items()
        }
        return cls(
            name=data["name"],
            aliases=list(data.get("aliases", [])),
            is_collection=bool(data.get("is_collection", False)),
            source_keys=list(data.get("source_keys", [])),
            properties=props,
        )


@dataclass
class RelationDef:
    """Directed semantic relation between two entities."""

    name: str
    source_entity: str
    target_entity: str
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source_entity": self.source_entity,
            "target_entity": self.target_entity,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RelationDef:
        return cls(
            name=data["name"],
            source_entity=data["source_entity"],
            target_entity=data["target_entity"],
            description=data.get("description", ""),
        )


@dataclass
class ConstraintDef:
    """Declarative cross-field or cross-entity deterministic check."""

    id: str
    name: str
    kind: str  # "sum_equals" | "unique_field" | "max_value" | "required_if"
    config: dict[str, Any] = field(default_factory=dict)
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "config": dict(self.config),
            "message": self.message,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConstraintDef:
        return cls(
            id=data["id"],
            name=data["name"],
            kind=data["kind"],
            config=dict(data.get("config", {})),
            message=data.get("message", ""),
        )


@dataclass
class Ontology:
    """Lightweight TBox ontology: entities, relations, aliases, and deterministic constraints."""

    domain: str
    version: int = 1
    entities: dict[str, EntityDef] = field(default_factory=dict)
    relations: list[RelationDef] = field(default_factory=list)
    constraints: list[ConstraintDef] = field(default_factory=list)

    def resolve_entity(self, phrase: str) -> str | None:
        """Resolve an entity name or alias to its canonical entity name."""
        norm = phrase.strip().lower()
        if not norm:
            return None
        for ent_name, ent in self.entities.items():
            candidates = [ent_name, *ent.aliases, *ent.source_keys]
            if any(norm == c.strip().lower() for c in candidates if c.strip()):
                return ent_name
        return None

    def resolve_phrase(self, phrase: str) -> tuple[str, str] | None:
        """Resolve a natural-language phrase or alias to (entity_name, property_name)."""
        norm = phrase.strip().lower()
        if not norm:
            return None

        # Exact dot-notation match: entity.prop
        if "." in norm:
            ent_part, prop_part = norm.split(".", 1)
            for ent_name, ent in self.entities.items():
                if ent_name.lower() == ent_part or ent_part in [a.lower() for a in ent.aliases]:
                    for prop_name, prop in ent.properties.items():
                        if prop_name.lower() == prop_part or prop_part in [
                            a.lower() for a in prop.aliases
                        ]:
                            return (ent_name, prop_name)

        # Exact match across property names, aliases, and source_keys (longest wins if tie)
        best_match: tuple[int, str, str] | None = None
        for ent_name, ent in self.entities.items():
            for prop_name, prop in ent.properties.items():
                candidates = [prop_name, *prop.aliases, *prop.source_keys]
                for cand in candidates:
                    c_low = cand.strip().lower()
                    if not c_low:
                        continue
                    if norm == c_low:
                        score = len(c_low)
                        if best_match is None or score > best_match[0]:
                            best_match = (score, ent_name, prop_name)
        if best_match:
            return (best_match[1], best_match[2])
        return None

    def suggest_alias_matches(self, phrase: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Recommend candidate ontology properties for an unmapped phrase using similarity."""
        norm = phrase.strip().lower()
        if not norm:
            return []
        norm_chars = set(norm)
        ranked: list[dict[str, Any]] = []
        for ent_name, ent in self.entities.items():
            for prop_name, prop in ent.properties.items():
                candidates = [prop_name, *prop.aliases, *prop.source_keys]
                best_score = 0.0
                best_term = prop_name
                for cand in candidates:
                    c_low = cand.strip().lower()
                    if not c_low:
                        continue
                    seq = SequenceMatcher(None, norm, c_low).ratio()
                    c_chars = set(c_low)
                    jacc = len(norm_chars & c_chars) / max(1, len(norm_chars | c_chars))
                    score = 0.65 * seq + 0.35 * jacc
                    if score > best_score:
                        best_score = score
                        best_term = cand.strip()
                if best_score >= 0.25:
                    ranked.append(
                        {
                            "entity": ent_name,
                            "prop": prop_name,
                            "matched_term": best_term,
                            "score": round(best_score, 2),
                        }
                    )
        ranked.sort(key=lambda item: item["score"], reverse=True)
        return ranked[:top_k]

    def normalize_value(self, entity_name: str, prop_name: str, raw_value: Any) -> Any:
        """Normalize raw codes/slang using property value_aliases (up to 5 chained hops)."""
        ent = self.entities.get(entity_name)
        if not ent:
            return raw_value
        prop = ent.properties.get(prop_name)
        if not prop or raw_value is None:
            return raw_value

        if isinstance(raw_value, str):
            curr = raw_value.strip()
            visited: set[str] = set()
            for _ in range(5):
                low = curr.lower()
                if low in visited:
                    break
                visited.add(low)
                matched = next(
                    (canonical for alias_key, canonical in prop.value_aliases.items() if low == alias_key.strip().lower()),
                    None,
                )
                if matched is None:
                    break
                curr = matched.strip()
            return curr
        return raw_value

    def delete_value_alias(self, entity_name: str, prop_name: str, alias_key: str) -> int:
        """Remove a value_alias entry and bump ontology version."""
        ent = self.entities.get(entity_name)
        if not ent:
            raise KeyError(f"Unknown entity: {entity_name}")
        prop = ent.properties.get(prop_name)
        if not prop:
            raise KeyError(f"Unknown property: {entity_name}.{prop_name}")
        target = alias_key.strip().lower()
        prop.value_aliases = {k: v for k, v in prop.value_aliases.items() if k.strip().lower() != target}
        self.version += 1
        return self.version

    def add_alias(self, entity_name: str, prop_name: str, alias: str, value_alias: tuple[str, str] | None = None) -> int:
        """Hot-patch a phrase alias or value alias and bump ontology version."""
        ent = self.entities.get(entity_name)
        if not ent:
            raise KeyError(f"Unknown entity: {entity_name}")
        prop = ent.properties.get(prop_name)
        if not prop:
            raise KeyError(f"Unknown property: {entity_name}.{prop_name}")

        cleaned = alias.strip()
        if cleaned:
            c_low = cleaned.lower()
            for other_ent_name, other_ent in self.entities.items():
                for other_prop_name, other_prop in other_ent.properties.items():
                    if other_ent_name == entity_name and other_prop_name == prop_name:
                        continue
                    existing_terms = [other_prop_name, *other_prop.aliases, *other_prop.source_keys]
                    if any(c_low == t.strip().lower() for t in existing_terms if t.strip()):
                        raise ValueError(
                            f"Alias '{cleaned}' already belongs to {other_ent_name}.{other_prop_name}"
                        )
            if cleaned not in prop.aliases:
                prop.aliases.append(cleaned)
        if value_alias is not None:
            raw_k, canon_v = value_alias
            prop.value_aliases[raw_k.strip()] = canon_v.strip()
        self.version += 1
        return self.version

    def add_property(self, entity_name: str, prop: PropertyDef) -> int:
        """Hot-add or update a property on an entity and bump ontology version."""
        ent = self.entities.get(entity_name)
        if not ent:
            raise KeyError(f"Unknown entity: {entity_name}")
        ent.properties[prop.name] = prop
        self.version += 1
        return self.version

    def delete_property(self, entity_name: str, prop_name: str) -> int:
        """Delete a property from an entity and bump ontology version."""
        ent = self.entities.get(entity_name)
        if not ent:
            raise KeyError(f"Unknown entity: {entity_name}")
        if prop_name not in ent.properties:
            raise KeyError(f"Unknown property: {entity_name}.{prop_name}")
        del ent.properties[prop_name]
        self.version += 1
        return self.version

    def delete_alias(self, entity_name: str, prop_name: str, alias: str) -> int:
        """Remove an alias from a property and bump ontology version."""
        ent = self.entities.get(entity_name)
        if not ent:
            raise KeyError(f"Unknown entity: {entity_name}")
        prop = ent.properties.get(prop_name)
        if not prop:
            raise KeyError(f"Unknown property: {entity_name}.{prop_name}")
        target = alias.strip()
        prop.aliases = [a for a in prop.aliases if a != target]
        self.version += 1
        return self.version

    def upsert_entity(self, entity: EntityDef) -> int:
        """Create a new entity or update an existing entity's metadata, bumping version."""
        cleaned_name = entity.name.strip()
        if not cleaned_name:
            raise ValueError("Entity name cannot be empty.")
        existing = self.entities.get(cleaned_name)
        if existing is not None:
            existing.aliases = list(entity.aliases)
            existing.is_collection = bool(entity.is_collection)
            existing.source_keys = list(entity.source_keys)
            if entity.properties:
                existing.properties.update(entity.properties)
        else:
            entity.name = cleaned_name
            self.entities[cleaned_name] = entity
        self.version += 1
        return self.version

    def delete_entity(self, entity_name: str) -> int:
        """Delete an entity and cascade-remove its relations and constraints."""
        if entity_name not in self.entities:
            raise KeyError(f"Unknown entity: {entity_name}")
        del self.entities[entity_name]
        self.relations = [
            r for r in self.relations if r.source_entity != entity_name and r.target_entity != entity_name
        ]
        ref_keys = ("entity", "left_entity", "right_entity", "if_entity", "require_entity")
        self.constraints = [
            c
            for c in self.constraints
            if not any(c.config.get(k) == entity_name for k in ref_keys)
        ]
        self.version += 1
        return self.version

    def add_relation(self, relation: RelationDef) -> int:
        """Add a directed semantic relation between two existing entities."""
        rel_name = relation.name.strip()
        if not rel_name:
            raise ValueError("Relation name cannot be empty.")
        if relation.source_entity not in self.entities:
            raise ValueError(f"Unknown source entity: {relation.source_entity}")
        if relation.target_entity not in self.entities:
            raise ValueError(f"Unknown target entity: {relation.target_entity}")
        for existing in self.relations:
            if (
                existing.name == rel_name
                and existing.source_entity == relation.source_entity
                and existing.target_entity == relation.target_entity
            ):
                raise ValueError(
                    f"Relation '{rel_name}' between {relation.source_entity} and {relation.target_entity} already exists."
                )
        relation.name = rel_name
        self.relations.append(relation)
        self.version += 1
        return self.version

    def delete_relation(self, name: str, source_entity: str, target_entity: str) -> int:
        """Delete a directed semantic relation."""
        before = len(self.relations)
        self.relations = [
            r
            for r in self.relations
            if not (r.name == name and r.source_entity == source_entity and r.target_entity == target_entity)
        ]
        if len(self.relations) == before:
            raise KeyError(f"Relation '{name}' ({source_entity} -> {target_entity}) not found.")
        self.version += 1
        return self.version

    def add_constraint(self, constraint: ConstraintDef) -> int:
        """Validate and add or replace a deterministic constraint."""
        from .fact_graph import ConstraintEngine

        ConstraintEngine.validate_constraint(constraint)
        self.constraints = [c for c in self.constraints if c.id != constraint.id]
        self.constraints.append(constraint)
        self.version += 1
        return self.version

    def delete_constraint(self, constraint_id: str) -> int:
        """Delete a deterministic constraint by ID."""
        before = len(self.constraints)
        self.constraints = [c for c in self.constraints if c.id != constraint_id]
        if len(self.constraints) == before:
            raise KeyError(f"Constraint '{constraint_id}' not found.")
        self.version += 1
        return self.version

    def to_schema_prompt(self) -> str:
        """Render a concise schema prompt for LLM rule grounding and diagnosis."""
        lines = [f"Domain: {self.domain} (v{self.version})", "Entities:"]
        for ent_name, ent in self.entities.items():
            kind = "collection" if ent.is_collection else "scalar"
            lines.append(f"- {ent_name} ({kind}, aliases={ent.aliases})")
            for prop_name, prop in ent.properties.items():
                va = f", value_aliases={prop.value_aliases}" if prop.value_aliases else ""
                req = ", required=true" if prop.required else ""
                lines.append(
                    f"  * {prop_name}: {prop.type} [role={prop.effective_role()}{req}] (aliases={prop.aliases}{va})"
                )
        if self.constraints:
            lines.append("Deterministic Constraints:")
            for c in self.constraints:
                lines.append(f"- [{c.kind}] {c.name}: {c.message}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "version": self.version,
            "entities": {k: v.to_dict() for k, v in self.entities.items()},
            "relations": [r.to_dict() for r in self.relations],
            "constraints": [c.to_dict() for c in self.constraints],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Ontology:
        entities = {
            k: EntityDef.from_dict(v) for k, v in data.get("entities", {}).items()
        }
        relations = [RelationDef.from_dict(r) for r in data.get("relations", [])]
        constraints = [ConstraintDef.from_dict(c) for c in data.get("constraints", [])]
        return cls(
            domain=data["domain"],
            version=int(data.get("version", 1)),
            entities=entities,
            relations=relations,
            constraints=constraints,
        )
