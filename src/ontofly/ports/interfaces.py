"""5 standard SPI Protocol interfaces decoupling OntoFly core from infrastructure."""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from ..core.dual_brain import AuditItemResult, AuditRunResult, Rule
    from ..core.fact_graph import FactGraph
    from ..core.flywheel import GroundTruthFeedback, Precedent, RuleProposal
    from ..core.ontology import Ontology


class StoragePort(Protocol):
    """Port 1: Persistence for versioned ontologies, rules, runs, and proposals."""

    def save_ontology(self, ontology: Ontology) -> int: ...
    def load_ontology(self, domain: str) -> Ontology | None: ...
    def list_ontology_versions(self, domain: str) -> list[int]: ...
    def rollback_ontology(self, domain: str, version: int) -> Ontology | None: ...
    def save_rules(self, domain: str, rules: list[Rule]) -> None: ...
    def load_rules(self, domain: str) -> list[Rule]: ...
    def save_audit_run(self, run: AuditRunResult) -> None: ...
    def list_audit_runs(self, domain: str) -> list[dict[str, Any]]: ...
    def save_proposal(self, domain: str, proposal: RuleProposal) -> None: ...
    def list_proposals(self, domain: str) -> list[RuleProposal]: ...
    def save_precedent(self, domain: str, precedent: Precedent) -> None: ...
    def list_precedents(self, domain: str, rule_id: str | None = None) -> list[Precedent]: ...


class SearchPort(Protocol):
    """Port 2: Rule indexing and candidate retrieval."""

    def index_rules(self, domain: str, rules: list[Rule]) -> None: ...
    def search_rules(self, domain: str, query: str = "") -> list[Rule]: ...


class LLMPort(Protocol):
    """Port 3: Right-Brain audit reasoning and flywheel rule diagnosis/mining."""

    def audit_rules(
        self,
        record: dict[str, Any],
        fact_graph: FactGraph,
        rules: list[Rule],
        precheck_findings: list[dict[str, Any]],
        attachment_text: str = "",
        precedents: dict[str, list[dict[str, Any]]] | None = None,
    ) -> list[AuditItemResult]: ...

    def propose_rule_change(
        self,
        ontology: Ontology,
        audit_run: AuditRunResult,
        feedback: GroundTruthFeedback,
        diff_tag: str,
        existing_rules: list[Rule],
    ) -> dict[str, Any]: ...


class ParserPort(Protocol):
    """Port 4: Attachment / document text extraction (plain text or OCR)."""

    def parse(self, attachments: Any) -> str: ...


class LockPort(Protocol):
    """Port 5: Concurrency lock for safe ontology/binding rebuilds."""

    def acquire(self, key: str, timeout: float = 10.0) -> AbstractContextManager[None]: ...
