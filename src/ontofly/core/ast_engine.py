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


_SENTINEL_MISSING = object()


@dataclass
class FieldRef:
    """Reference to an ontology entity.property inside a safe DSL expression."""

    raw_phrase: str
    entity: str | None = None
    prop: str | None = None
    mapped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "field",
            "raw_phrase": self.raw_phrase,
            "entity": self.entity,
            "prop": self.prop,
            "mapped": self.mapped,
        }


@dataclass
class AggregateExpr:
    """Aggregate call over a collection entity: SUM / COUNT / MAX / MIN."""

    func: str  # "SUM" | "COUNT" | "MAX" | "MIN"
    raw_target: str
    entity: str | None = None
    prop: str | None = None
    mapped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "aggregate",
            "func": self.func,
            "raw_target": self.raw_target,
            "entity": self.entity,
            "prop": self.prop,
            "mapped": self.mapped,
        }


@dataclass
class LiteralExpr:
    """Constant literal (or list of literals for IN)."""

    value: Any

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "literal", "value": self.value}


@dataclass
class BinaryArithExpr:
    """Safe binary arithmetic expression (+, -, *, /) without eval()."""

    op: str  # "+" | "-" | "*" | "/"
    left: Any
    right: Any

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "arith",
            "op": self.op,
            "left": self.left.to_dict() if hasattr(self.left, "to_dict") else self.left,
            "right": self.right.to_dict() if hasattr(self.right, "to_dict") else self.right,
        }


@dataclass
class PredicateLeaf:
    """Atomic predicate leaf compiled from a natural-language or DSL clause."""

    raw_phrase: str
    entity: str | None = None
    prop: str | None = None
    op: str = "=="
    value: Any = None
    mapped: bool = False
    lhs_expr: Any = None
    rhs_expr: Any = None
    extra_refs: list[tuple[str, str | None, str | None, bool]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "kind": "leaf",
            "raw_phrase": self.raw_phrase,
            "entity": self.entity,
            "prop": self.prop,
            "op": self.op,
            "value": self.value,
            "mapped": self.mapped,
        }
        if self.lhs_expr is not None:
            d["lhs_expr"] = self.lhs_expr.to_dict() if hasattr(self.lhs_expr, "to_dict") else self.lhs_expr
        if self.rhs_expr is not None:
            d["rhs_expr"] = self.rhs_expr.to_dict() if hasattr(self.rhs_expr, "to_dict") else self.rhs_expr
        return d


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


_AGG_RE = re.compile(r"^(SUM|COUNT|MAX|MIN)\s*\((.+)\)$", re.IGNORECASE)


def _split_top_level_arith(expr: str, ops: tuple[str, ...]) -> tuple[str, str, str] | None:
    """Split expr on the rightmost top-level arithmetic operator in ops."""
    depth = 0
    quote: str | None = None
    for i in range(len(expr) - 1, -1, -1):
        ch = expr[i]
        if quote is not None:
            if ch == quote:
                quote = None
            continue
        if ch in {'"', "'"}:
            quote = ch
            continue
        if ch == ")":
            depth += 1
            continue
        if ch == "(":
            depth -= 1
            continue
        if depth == 0 and ch in ops:
            left = expr[:i].strip()
            right = expr[i + 1 :].strip()
            if left and right:
                return left, ch, right
    return None


def _is_numeric_literal(s: str) -> bool:
    cleaned = re.sub(r"(元|块|天|小时|%|次)$", "", s.strip().strip("\"'")).strip()
    if not cleaned:
        return False
    try:
        float(cleaned)
        return True
    except ValueError:
        return False


def _collect_expr_refs(expr: Any) -> list[tuple[str, str | None, str | None, bool]]:
    if isinstance(expr, (FieldRef, AggregateExpr)):
        phrase = expr.raw_phrase if isinstance(expr, FieldRef) else expr.raw_target
        return [(phrase, expr.entity, expr.prop, expr.mapped)]
    if isinstance(expr, BinaryArithExpr):
        return _collect_expr_refs(expr.left) + _collect_expr_refs(expr.right)
    return []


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
        paren_depth = 0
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

            if ch == "(":
                buf_text = "".join(buf).strip()
                if not buf_text or buf_text.upper() in {"NOT", "非", "不满足"}:
                    flush_buf()
                    tokens.append("(")
                else:
                    paren_depth += 1
                    buf.append(ch)
                i += 1
                continue

            if ch == ")":
                if paren_depth > 0:
                    paren_depth -= 1
                    buf.append(ch)
                else:
                    flush_buf()
                    tokens.append(")")
                i += 1
                continue

            if paren_depth == 0 and ch in {";", "；"}:
                flush_buf()
                tokens.append("AND")
                i += 1
                continue

            # Match standalone OR / AND / 或 / 且 / 并且 operators only at paren_depth == 0
            if paren_depth == 0 and ch.isspace():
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
            if paren_depth == 0 and ch in {"或", "且"} and buf:
                flush_buf()
                tokens.append("OR" if ch == "或" else "AND")
                i += 1
                continue
            if paren_depth == 0 and text.startswith("并且", i) and buf:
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

    def _parse_expr(self, text: str, *, side: str, in_arith: bool = False) -> Any:
        s = text.strip()
        if s.startswith("(") and s.endswith(")"):
            # Strip outer balanced parentheses
            depth = 0
            balanced = True
            for idx, ch in enumerate(s):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0 and idx < len(s) - 1:
                        balanced = False
                        break
            if balanced:
                s = s[1:-1].strip()

        # Arithmetic: + / - then * / /
        split_add = _split_top_level_arith(s, ("+", "-"))
        if split_add is not None:
            left_s, op_ch, right_s = split_add
            return BinaryArithExpr(
                op=op_ch,
                left=self._parse_expr(left_s, side=side, in_arith=True),
                right=self._parse_expr(right_s, side=side, in_arith=True),
            )
        split_mul = _split_top_level_arith(s, ("*", "/"))
        if split_mul is not None:
            left_s, op_ch, right_s = split_mul
            return BinaryArithExpr(
                op=op_ch,
                left=self._parse_expr(left_s, side=side, in_arith=True),
                right=self._parse_expr(right_s, side=side, in_arith=True),
            )

        # Aggregate call: SUM(...) / COUNT(...) / MAX(...) / MIN(...)
        agg_m = _AGG_RE.match(s)
        if agg_m:
            func = agg_m.group(1).upper()
            target = agg_m.group(2).strip()
            if func == "COUNT":
                ent_only = self.ontology.resolve_entity(target)
                if ent_only is not None:
                    return AggregateExpr(func=func, raw_target=target, entity=ent_only, prop=None, mapped=True)
            resolved = self.ontology.resolve_phrase(target)
            if resolved is not None:
                return AggregateExpr(func=func, raw_target=target, entity=resolved[0], prop=resolved[1], mapped=True)
            return AggregateExpr(func=func, raw_target=target, entity=None, prop=None, mapped=False)

        # Quoted literal or numeric/boolean literal
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
            return LiteralExpr(_coerce_literal(s))
        if _is_numeric_literal(s) or s.lower() in {"true", "false", "是", "否", "yes", "no"}:
            return LiteralExpr(_coerce_literal(s))

        # Field reference
        resolved = self.ontology.resolve_phrase(s)
        if resolved is not None:
            return FieldRef(raw_phrase=s, entity=resolved[0], prop=resolved[1], mapped=True)

        if side == "lhs" or in_arith:
            return FieldRef(raw_phrase=s, entity=None, prop=None, mapped=False)
        return LiteralExpr(_coerce_literal(s))

    def _parse_leaf(self, clause: str) -> PredicateLeaf:
        for pattern, op in _OP_PATTERNS:
            parts = re.split(pattern, clause, maxsplit=1, flags=re.IGNORECASE)
            if len(parts) == 2:
                lhs_s, rhs_s = parts[0].strip(), parts[1].strip()
                lhs_expr = self._parse_expr(lhs_s, side="lhs")

                if op == "in":
                    inner = rhs_s.strip()
                    if inner.startswith("(") and inner.endswith(")"):
                        inner = inner[1:-1]
                    raw_items = [_coerce_literal(x) for x in inner.split(",") if x.strip()]
                    if isinstance(lhs_expr, FieldRef) and lhs_expr.mapped and lhs_expr.entity and lhs_expr.prop:
                        raw_items = [
                            self.ontology.normalize_value(lhs_expr.entity, lhs_expr.prop, item)
                            for item in raw_items
                        ]
                    rhs_expr: Any = LiteralExpr(raw_items)
                    raw_val: Any = raw_items
                else:
                    rhs_expr = self._parse_expr(rhs_s, side="rhs")
                    if isinstance(rhs_expr, LiteralExpr):
                        raw_val = rhs_expr.value
                        if isinstance(lhs_expr, FieldRef) and lhs_expr.mapped and lhs_expr.entity and lhs_expr.prop:
                            raw_val = self.ontology.normalize_value(lhs_expr.entity, lhs_expr.prop, raw_val)
                            rhs_expr = LiteralExpr(raw_val)
                    else:
                        raw_val = rhs_s

                # Determine primary entity/prop & mapped status for backward compatibility
                lhs_refs = _collect_expr_refs(lhs_expr)
                rhs_refs = _collect_expr_refs(rhs_expr)
                all_refs = lhs_refs + rhs_refs
                all_mapped = bool(all_refs) and all(r[3] for r in all_refs)

                if isinstance(lhs_expr, FieldRef):
                    prim_phrase = lhs_expr.raw_phrase
                    prim_ent = lhs_expr.entity
                    prim_prop = lhs_expr.prop
                    extra = rhs_refs
                    is_simple = isinstance(rhs_expr, LiteralExpr)
                elif isinstance(lhs_expr, AggregateExpr):
                    prim_phrase = f"{lhs_expr.func}({lhs_expr.raw_target})"
                    prim_ent = lhs_expr.entity
                    prim_prop = lhs_expr.prop
                    extra = rhs_refs
                    is_simple = False
                else:
                    prim_phrase = lhs_s
                    prim_ent = all_refs[0][1] if all_refs else None
                    prim_prop = all_refs[0][2] if all_refs else None
                    extra = all_refs[1:] if len(all_refs) > 1 else []
                    is_simple = False

                return PredicateLeaf(
                    raw_phrase=prim_phrase,
                    entity=prim_ent,
                    prop=prim_prop,
                    op=op,
                    value=raw_val,
                    mapped=all_mapped,
                    lhs_expr=None if is_simple else lhs_expr,
                    rhs_expr=None if is_simple else rhs_expr,
                    extra_refs=extra,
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


def _eval_expr_values(expr: Any, fact_graph: FactGraph) -> list[Any] | Any:
    """Evaluate a DSL expression to a list of values (for FieldRef) or a scalar, or _SENTINEL_MISSING."""
    if isinstance(expr, LiteralExpr):
        return expr.value

    if isinstance(expr, FieldRef):
        if not expr.mapped or not expr.entity or not expr.prop:
            return _SENTINEL_MISSING
        vals = fact_graph.get_values(expr.entity, expr.prop)
        return vals if vals else _SENTINEL_MISSING

    if isinstance(expr, AggregateExpr):
        if not expr.mapped or not expr.entity:
            return _SENTINEL_MISSING
        if expr.func == "COUNT":
            if expr.prop:
                return len(fact_graph.get_values(expr.entity, expr.prop))
            ent_data = fact_graph.entities.get(expr.entity)
            if ent_data is None:
                return _SENTINEL_MISSING
            if isinstance(ent_data, list):
                return len(ent_data)
            return 1 if ent_data else 0
        if not expr.prop:
            return _SENTINEL_MISSING
        vals = fact_graph.get_values(expr.entity, expr.prop)
        if not vals:
            return _SENTINEL_MISSING
        try:
            nums = [float(v) for v in vals]
        except (TypeError, ValueError):
            return _SENTINEL_MISSING
        if expr.func == "SUM":
            return sum(nums)
        if expr.func == "MAX":
            return max(nums)
        if expr.func == "MIN":
            return min(nums)
        return _SENTINEL_MISSING

    if isinstance(expr, BinaryArithExpr):
        lv = _eval_expr_values(expr.left, fact_graph)
        rv = _eval_expr_values(expr.right, fact_graph)
        if lv is _SENTINEL_MISSING or rv is _SENTINEL_MISSING:
            return _SENTINEL_MISSING
        l_scalar = lv[0] if isinstance(lv, list) else lv
        r_scalar = rv[0] if isinstance(rv, list) else rv
        try:
            lf = float(l_scalar)
            rf = float(r_scalar)
            if expr.op == "+":
                return lf + rf
            if expr.op == "-":
                return lf - rf
            if expr.op == "*":
                return lf * rf
            if expr.op == "/":
                return _SENTINEL_MISSING if rf == 0.0 else lf / rf
        except (TypeError, ValueError):
            return _SENTINEL_MISSING
        return _SENTINEL_MISSING

    return _SENTINEL_MISSING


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

    # Enhanced DSL leaf evaluation
    if node.lhs_expr is not None or node.rhs_expr is not None:
        if not node.mapped:
            return TriState.UNKNOWN
        lhs_res = _eval_expr_values(node.lhs_expr, fact_graph)
        rhs_res = _eval_expr_values(node.rhs_expr, fact_graph)
        if lhs_res is _SENTINEL_MISSING or rhs_res is _SENTINEL_MISSING:
            return TriState.UNKNOWN
        rhs_scalar = rhs_res[0] if isinstance(rhs_res, list) and node.op != "in" else rhs_res
        lhs_list = lhs_res if isinstance(lhs_res, list) else [lhs_res]
        unk_set: set[str] = set()
        if (
            node.op in {"==", "!=", "in"}
            and isinstance(node.lhs_expr, FieldRef)
            and node.lhs_expr.entity
            and node.lhs_expr.prop
        ):
            unk_raw = getattr(fact_graph, "unknown_enum_values", {}).get(
                f"{node.lhs_expr.entity}.{node.lhs_expr.prop}", []
            )
            unk_set = {str(x).strip().lower() for x in unk_raw}
        saw_unknown = False
        for val in lhs_list:
            if unk_set and str(val).strip().lower() in unk_set:
                saw_unknown = True
                continue
            res = _compare(val, node.op, rhs_scalar)
            if res is TriState.TRUE:
                return TriState.TRUE
            if res is TriState.UNKNOWN:
                saw_unknown = True
        return TriState.UNKNOWN if saw_unknown else TriState.FALSE

    # Legacy simple PredicateLeaf evaluation
    if not node.mapped or not node.entity or not node.prop:
        return TriState.UNKNOWN

    values = fact_graph.get_values(node.entity, node.prop)
    if not values:
        return TriState.UNKNOWN

    unk_set = set()
    if node.op in {"==", "!=", "in"}:
        unk_raw = getattr(fact_graph, "unknown_enum_values", {}).get(
            f"{node.entity}.{node.prop}", []
        )
        unk_set = {str(x).strip().lower() for x in unk_raw}

    # For collection entities, return TRUE if any item matches; FALSE if all are FALSE; else UNKNOWN
    saw_unknown = False
    for val in values:
        if unk_set and str(val).strip().lower() in unk_set:
            saw_unknown = True
            continue
        res = _compare(val, node.op, node.value)
        if res is TriState.TRUE:
            return TriState.TRUE
        if res is TriState.UNKNOWN:
            saw_unknown = True
    return TriState.UNKNOWN if saw_unknown else TriState.FALSE
