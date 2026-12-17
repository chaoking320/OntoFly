"""Bidirectional rule-to-ontology bindings for coverage and impact analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .ast_engine import collect_leaves

if TYPE_CHECKING:
    from .dual_brain import Rule


@dataclass
class RuleBinding:
    """Flattened binding between a rule AST leaf and an ontology property."""

    rule_id: str
    raw_phrase: str
    entity: str | None
    prop: str | None
    mapped: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "raw_phrase": self.raw_phrase,
            "entity": self.entity,
            "prop": self.prop,
            "mapped": self.mapped,
        }


class BindingIndex:
    """Maintains bidirectional rule <-> ontology attribute bindings."""

    def __init__(self, rules: list[Rule] | None = None) -> None:
        self.bindings: list[RuleBinding] = []
        if rules:
            self.rebuild(rules)

    def rebuild(self, rules: list[Rule]) -> list[RuleBinding]:
        self.bindings = []
        for rule in rules:
            for leaf in collect_leaves(rule.compiled_ast):
                self.bindings.append(
                    RuleBinding(
                        rule_id=rule.id,
                        raw_phrase=leaf.raw_phrase,
                        entity=leaf.entity,
                        prop=leaf.prop,
                        mapped=leaf.mapped,
                    )
                )
                for ref_phrase, ref_ent, ref_prop, ref_mapped in getattr(leaf, "extra_refs", []):
                    self.bindings.append(
                        RuleBinding(
                            rule_id=rule.id,
                            raw_phrase=ref_phrase,
                            entity=ref_ent,
                            prop=ref_prop,
                            mapped=ref_mapped,
                        )
                    )
        return self.bindings

    def coverage_report(self) -> dict[str, Any]:
        total = len(self.bindings)
        mapped = sum(1 for b in self.bindings if b.mapped)
        unmapped = total - mapped
        pct = round((mapped / total) * 100.0, 1) if total > 0 else 100.0
        unmapped_phrases = sorted({b.raw_phrase for b in self.bindings if not b.mapped})
        return {
            "total_leaves": total,
            "mapped_count": mapped,
            "unmapped_count": unmapped,
            "coverage_pct": pct,
            "unmapped_phrases": unmapped_phrases,
        }

    def impact_analysis(self, entity: str, prop: str) -> list[str]:
        """Return unique rule IDs affected by changing an ontology attribute."""
        affected: list[str] = []
        for b in self.bindings:
            if b.mapped and b.entity == entity and b.prop == prop:
                if b.rule_id not in affected:
                    affected.append(b.rule_id)
        return affected
