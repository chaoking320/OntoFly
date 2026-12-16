"""Declarative domain pack loader/saver (zero-dependency JSON + optional YAML)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .dual_brain import Rule
from .flywheel import GroundTruthFeedback
from .ontology import Ontology


def _parse_pack_file(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "PyYAML is required to load .yaml/.yml domain packs; use .json or `pip install pyyaml`."
            ) from exc
        data = yaml.safe_load(raw)
    else:
        data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Domain pack must be a JSON/YAML object: {path}")
    return data


def load_domain_pack(path: str | Path) -> dict[str, Any]:
    """Load a declarative OntoFly domain pack (ontology, rules, sample records, labeled truths)."""
    p = Path(path)
    data = _parse_pack_file(p)

    onto_data = dict(data.get("ontology", {}))
    domain = str(data.get("domain") or onto_data.get("domain") or p.stem)
    onto_data.setdefault("domain", domain)
    ontology = Ontology.from_dict(onto_data)

    rules: list[Rule] = []
    for item in data.get("rules", []):
        rules.append(
            Rule(
                id=str(item["id"]),
                name=str(item["name"]),
                domain=str(item.get("domain") or domain),
                precondition=str(item.get("precondition", "")),
                check=str(item.get("check", "")),
                body=str(item.get("body", "")),
                severity=str(item.get("severity", "FAIL")),
                enabled=bool(item.get("enabled", True)),
                version=int(item.get("version", 1)),
            )
        )

    records = list(data.get("records", []))
    labeled_truths = {str(k): str(v) for k, v in dict(data.get("labeled_truths", {})).items()}

    fb_raw = data.get("feedback_sample")
    feedback_sample: GroundTruthFeedback | None = None
    if isinstance(fb_raw, dict):
        feedback_sample = GroundTruthFeedback(
            run_id=str(fb_raw.get("run_id", "")),
            record_id=str(fb_raw.get("record_id", "")),
            truth_decision=str(fb_raw.get("truth_decision", "FAIL")),
            reason=str(fb_raw.get("reason", "")),
            missed_rule_hint=str(fb_raw.get("missed_rule_hint", "")),
        )

    return {
        "domain": domain,
        "ontology": ontology,
        "rules": rules,
        "records": records,
        "labeled_truths": labeled_truths,
        "feedback_sample": feedback_sample,
    }


def save_domain_pack(
    path: str | Path,
    domain: str,
    ontology: Ontology,
    rules: list[Rule],
    records: list[dict[str, Any]] | None = None,
    labeled_truths: dict[str, str] | None = None,
) -> None:
    """Serialize an ontology, rule set, and optional sample records to a JSON domain pack."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "domain": domain,
        "ontology": ontology.to_dict(),
        "rules": [
            {
                "id": r.id,
                "name": r.name,
                "domain": r.domain,
                "precondition": r.precondition,
                "check": r.check,
                "body": r.body,
                "severity": r.severity,
                "enabled": r.enabled,
                "version": r.version,
            }
            for r in rules
        ],
        "records": list(records or []),
        "labeled_truths": dict(labeled_truths or {}),
    }
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
