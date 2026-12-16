"""3-valued logic AST engine and natural-language precondition compiler."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Union

from .fact_graph import FactGraph
from .ontology import Ontology


class TriState(str, Enum):
    """Kleene 3-valued truth state for conservative left-brain pruning."""

    TRUE = "TRUE"
    FALSE = "FALSE"
    UNKNOWN = "UNKNOWN"

    def __and__(self, other: TriState) -> TriState:
        if self is TriState.FALSE or other is TriState.FALSE:
            return TriState.FALSE
        if self is TriState.TRUE and other is TriState.TRUE:
            return TriState.TRUE
        return TriState.UNKNOWN

    def __or__(self, other: TriState) -> TriState:
        if self is TriState.TRUE or other is TriState.TRUE:
            return TriState.TRUE
        if self is TriState.FALSE and other is TriState.FALSE:
            return TriState.FALSE
        return TriState.UNKNOWN

    def invert(self) -> TriState:
        if self is TriState.TRUE:
            return TriState.FALSE
        if self is TriState.FALSE:
            return TriState.TRUE
        return TriState.UNKNOWN


@dataclass
class PredicateLeaf:
    """Atomic predicate leaf compiled from a natural-language clause."""

    raw_phrase: str
    entity: str | None = None
    prop: str | None = None
    op: str = "=="
    value: Any = None
    mapped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "leaf",
            "raw_phrase": self.raw_phrase,
            "entity": self.entity,
            "prop": self.prop,
            "op": self.op,
            "value": self.value,
            "mapped": self.mapped,
        }


@dataclass
class LogicalNode:
    """Boolean combinator node (AND / OR / NOT) over AST children."""

    op: str  # "AND" | "OR" | "NOT"
    children: list[ASTNode] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "logic",
            "op": self.op,
            "children": [c.to_dict() for c in self.children],
        }


ASTNode = Union[PredicateLeaf, LogicalNode]

_OP_PATTERNS: list[tuple[str, str]] = [
    (r"\s*(?:>=|大于等于|不少于|至少)\s*", ">="),
    (r"\s*(?:<=|小于等于|不超过|至多)\s*", "<="),
    (r"\s*(?:!=|<>|不等于|不是)\s*", "!="),
    (r"\s*(?:>|大于|超过|高于)\s*", ">"),
    (r"\s*(?:<|小于|低于|少于)\s*", "<"),
    (r"\s*(?:==|=|等于|为|是)\s*", "=="),
    (r"\s+(?:contains|包含|包括)\s+", "contains"),
    (r"\s+(?:in|属于)\s+", "in"),
]


def _coerce_literal(raw: str) -> Any:
    s = raw.strip().strip("\"'")
    if s.lower() in {"true", "是", "yes"}:
        return True
    if s.lower() in {"false", "否", "no"}:
        return False
    # Strip trailing currency/unit words like 元 / days / 天
    num_candidate = re.sub(r"(元|块|天|小时|%|次)$", "", s).strip()
    try:
        if "." in num_candidate:
            return float(num_candidate)
        return int(num_candidate)
    except ValueError:
        return s


class PredicateCompiler:
    """Compile bilingual (CN/EN) preconditions with parentheses against an Ontology."""

    def __init__(self, ontology: Ontology) -> None:
        self.ontology = ontology

    def compile(self, precondition: str) -> ASTNode | None:
        text = (precondition or "").strip()
        if not text:
            return None
        normalized = text.replace("（", "(").replace("）", ")")
        tokens = self._tokenize(normalized)
        if not tokens:
            return None
        node, _ = self._parse_or(tokens, 0)
        return node

    def _tokenize(self, text: str) -> list[str]:
        tokens: list[str] = []
        buf: list[str] = []
        quote: str | None = None
        i = 0
        n = len(text)

        def flush_buf() -> None:
            chunk = "".join(buf).strip()
            buf.clear()
            if chunk:
                tokens.append(chunk)

        while i < n:
            ch = text[i]
            if quote is not None:
                buf.append(ch)
                if ch == quote:
                    quote = None
                i += 1
                continue

            if ch in {'"', "'"}:
                quote = ch
                buf.append(ch)
                i += 1
                continue

            if ch in {"(", ")"}:
                flush_buf()
                tokens.append(ch)
                i += 1
                continue

            if ch in {";", "；"}:
                flush_buf()
                tokens.append("AND")
                i += 1
                continue

            # Match standalone OR / AND / 或 / 且 / 并且 operators
            if ch.isspace():
                rest = text[i:].lstrip()
                matched_op = None
                for kw, tok in (
                    ("OR ", "OR"),
                    ("or ", "OR"),
                    ("或 ", "OR"),
                    ("AND ", "AND"),
                    ("and ", "AND"),
                    ("并且 ", "AND"),
                    ("且 ", "AND"),
                ):
                    if rest.startswith(kw):
                        matched_op = (tok, len(text[i:]) - len(rest) + len(kw) - 1)
                        break
                if matched_op is not None:
                    flush_buf()
                    tokens.append(matched_op[0])
                    i += matched_op[1]
                    continue

            # Also support compact Chinese connectors without spaces (e.g., 条件A且条件B / 条件A或条件B)
            if ch in {"或", "且"} and buf:
                flush_buf()
                tokens.append("OR" if ch == "或" else "AND")
                i += 1
                continue
            if text.startswith("并且", i) and buf:
                flush_buf()
                tokens.append("AND")
                i += 2
                continue

            buf.append(ch)
            i += 1

        flush_buf()
        return tokens

    def _parse_or(self, tokens: list[str], pos: int) -> tuple[ASTNode, int]:
        node, pos = self._parse_and(tokens, pos)
        children = [node]
        while pos < len(tokens) and tokens[pos] == "OR":
            pos += 1
            if pos >= len(tokens):
                break
            rhs, pos = self._parse_and(tokens, pos)
            children.append(rhs)
        if len(children) == 1:
            return children[0], pos
        return LogicalNode(op="OR", children=children), pos

    def _parse_and(self, tokens: list[str], pos: int) -> tuple[ASTNode, int]:
        node, pos = self._parse_not(tokens, pos)
        children = [node]
        while pos < len(tokens) and tokens[pos] == "AND":
            pos += 1
            if pos >= len(tokens):
                break
            rhs, pos = self._parse_not(tokens, pos)
            children.append(rhs)
        if len(children) == 1:
            return children[0], pos
        return LogicalNode(op="AND", children=children), pos

    def _parse_not(self, tokens: list[str], pos: int) -> tuple[ASTNode, int]:
        if pos < len(tokens) and tokens[pos] == "(":
            inner, next_pos = self._parse_or(tokens, pos + 1)
            if next_pos < len(tokens) and tokens[next_pos] == ")":
                next_pos += 1
            return inner, next_pos

        clause = tokens[pos] if pos < len(tokens) else ""
        if clause.upper() == "NOT" or clause in {"非", "不满足"}:
            if pos + 1 < len(tokens) and tokens[pos + 1] == "(":
                inner, next_pos = self._parse_not(tokens, pos + 1)
                return LogicalNode(op="NOT", children=[inner]), next_pos

        return self._compile_clause(clause), pos + 1

    def _compile_clause(self, clause: str) -> ASTNode:
        cleaned = clause.strip()
        negated = False
        if cleaned.startswith(("NOT ", "not ", "非 ", "不满足 ")):
            negated = True
            cleaned = re.sub(r"^(?:NOT |not |非 |不满足 )", "", cleaned).strip()

        leaf = self._parse_leaf(cleaned)
        if negated:
            return LogicalNode(op="NOT", children=[leaf])
        return leaf

    def _parse_leaf(self, clause: str) -> PredicateLeaf:
        for pattern, op in _OP_PATTERNS:
            parts = re.split(pattern, clause, maxsplit=1, flags=re.IGNORECASE)
            if len(parts) == 2:
                lhs, rhs = parts[0].strip(), parts[1].strip()
                resolved = self.ontology.resolve_phrase(lhs)
                raw_val = _coerce_literal(rhs)
                if resolved is None:
                    return PredicateLeaf(
                        raw_phrase=lhs,
                        op=op,
                        value=raw_val,
                        mapped=False,
                    )
                ent_name, prop_name = resolved
                norm_val = self.ontology.normalize_value(ent_name, prop_name, raw_val)
                return PredicateLeaf(
                    raw_phrase=lhs,
                    entity=ent_name,
                    prop=prop_name,
                    op=op,
                    value=norm_val,
                    mapped=True,
                )

        # Fallback: bare phrase without explicit operator
        resolved = self.ontology.resolve_phrase(clause)
        if resolved is None:
            return PredicateLeaf(raw_phrase=clause, op="==", value=True, mapped=False)
        ent_name, prop_name = resolved
        return PredicateLeaf(
            raw_phrase=clause,
            entity=ent_name,
            prop=prop_name,
            op="==",
            value=True,
            mapped=True,
        )


def collect_leaves(node: ASTNode | None) -> list[PredicateLeaf]:
    """Flatten all PredicateLeaf nodes from an AST."""
    if node is None:
        return []
    if isinstance(node, PredicateLeaf):
        return [node]
    leaves: list[PredicateLeaf] = []
    for child in node.children:
        leaves.extend(collect_leaves(child))
    return leaves


def _compare(actual: Any, op: str, expected: Any) -> TriState:
    if actual is None:
        return TriState.UNKNOWN
    try:
        if op == "==":
            if isinstance(actual, str) and isinstance(expected, str):
                return TriState.TRUE if actual.strip().lower() == expected.strip().lower() else TriState.FALSE
            return TriState.TRUE if actual == expected else TriState.FALSE
        if op == "!=":
            if isinstance(actual, str) and isinstance(expected, str):
                return TriState.TRUE if actual.strip().lower() != expected.strip().lower() else TriState.FALSE
            return TriState.TRUE if actual != expected else TriState.FALSE
        if op == ">":
            return TriState.TRUE if float(actual) > float(expected) else TriState.FALSE
        if op == ">=":
            return TriState.TRUE if float(actual) >= float(expected) else TriState.FALSE
        if op == "<":
            return TriState.TRUE if float(actual) < float(expected) else TriState.FALSE
        if op == "<=":
            return TriState.TRUE if float(actual) <= float(expected) else TriState.FALSE
        if op == "contains":
            return TriState.TRUE if str(expected).lower() in str(actual).lower() else TriState.FALSE
        if op == "in":
            if isinstance(expected, (list, tuple, set)):
                return TriState.TRUE if actual in expected else TriState.FALSE
            items = [x.strip().lower() for x in str(expected).split(",")]
            return TriState.TRUE if str(actual).strip().lower() in items else TriState.FALSE
    except (TypeError, ValueError):
        return TriState.UNKNOWN
    return TriState.UNKNOWN


def evaluate_ast(node: ASTNode | None, fact_graph: FactGraph) -> TriState:
    """Evaluate compiled AST against FactGraph using 3-valued logic."""
    if node is None:
        return TriState.TRUE

    if isinstance(node, LogicalNode):
        if node.op == "NOT":
            if not node.children:
                return TriState.UNKNOWN
            return evaluate_ast(node.children[0], fact_graph).invert()
        if node.op == "AND":
            acc = TriState.TRUE
            for child in node.children:
                acc = acc & evaluate_ast(child, fact_graph)
                if acc is TriState.FALSE:
                    return TriState.FALSE
            return acc
        if node.op == "OR":
            acc = TriState.FALSE
            for child in node.children:
                acc = acc | evaluate_ast(child, fact_graph)
                if acc is TriState.TRUE:
                    return TriState.TRUE
            return acc
        return TriState.UNKNOWN

    # PredicateLeaf evaluation
    if not node.mapped or not node.entity or not node.prop:
        return TriState.UNKNOWN

    values = fact_graph.get_values(node.entity, node.prop)
    if not values:
        return TriState.UNKNOWN

    # For collection entities, return TRUE if any item matches; FALSE if all are FALSE; else UNKNOWN
    saw_unknown = False
    for val in values:
        res = _compare(val, node.op, node.value)
        if res is TriState.TRUE:
            return TriState.TRUE
        if res is TriState.UNKNOWN:
            saw_unknown = True
    return TriState.UNKNOWN if saw_unknown else TriState.FALSE
