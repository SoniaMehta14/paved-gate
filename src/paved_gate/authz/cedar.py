"""Cedar policies decide allow, deny or hold for each agent tool call.

Request shape: principal ``Agent::"<agent_id>"`` (attribute ``owner``), action ``Action::"<tool>"``, resource
``Resource::"default"`` (a placeholder until calls carry real resources), and a context built from
``ToolCallContext``. The schema declares one action per allowed tool, so an undeclared tool is denied.

Every policy carries ``@id("...")`` and ``@control("...")`` annotations; ``@control`` holds one control ID or several
separated by commas. A ``forbid`` with a hold annotation (``@hold`` by default) means "hold for human approval": write
it with ``unless { context.has_human_approval }``. Anything Cedar does not allow is denied.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from cedarpy import (
    Decision,
    PolicySet,
    Schema,
    is_authorized,
    policies_to_json_str,
    validate_policies,
)

from paved_gate.authz.models import CEDAR_DECIMAL_PLACES, AuthzDecision, AuthzOutcome, ToolCall
from paved_gate.policy.loader import LoadedPolicy

DEFAULT_RESOURCE = 'Resource::"default"'
_QUANTUM = Decimal(1).scaleb(-CEDAR_DECIMAL_PLACES)


class PolicyLintError(ValueError):
    """The policy files or schema break a rule every policy set must follow."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = list(problems)
        super().__init__("Cedar policy lint failed:\n" + "\n".join(f"  {p}" for p in self.problems))


@dataclass(frozen=True)
class _Rule:
    policy_id: str  # the @id annotation
    controls: tuple[str, ...]
    hold: bool


def control_ids(annotation: str | None) -> tuple[str, ...]:
    if not annotation:
        return ()
    return tuple(c.strip() for c in annotation.split(",") if c.strip())


def _static_policies(text: str) -> dict[str, dict[str, object]]:
    """The policies of one Cedar text as policy JSON, keyed by Cedar's positional ID."""
    est = json.loads(policies_to_json_str(text))
    if est.get("templates"):
        raise ValueError("policy templates are not supported")
    policies: dict[str, dict[str, object]] = est["staticPolicies"]
    return policies


def _annotations(policy: dict[str, object]) -> dict[str, str | None]:
    annotations = policy.get("annotations") or {}
    assert isinstance(annotations, dict)
    return annotations


def _policy_files(policy_dir: Path) -> list[Path]:
    return sorted(policy_dir.glob("*.cedar"))


def lint_policies(policy_dir: Path, schema_path: Path | None, hold_annotations: Iterable[str] = ("hold",)) -> list[str]:
    """Every problem with the policy files, as ``file: message``. Empty means the set is fit to load.

    With ``schema_path`` None only the annotation rules are checked, not the schema.
    """
    holds = set(hold_annotations)
    problems: list[str] = []
    schema: Schema | None = None
    if schema_path is not None:
        try:
            schema = Schema.from_str(schema_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            problems.append(f"{schema_path.name}: schema does not load: {e}")
    files = _policy_files(policy_dir)
    if not files:
        problems.append(f"{policy_dir}: no .cedar policy files")
    seen: dict[str, str] = {}
    for f in files:
        text = f.read_text(encoding="utf-8")
        try:
            policies = _static_policies(text)
        except ValueError as e:
            problems.append(f"{f.name}: {e}")
            continue
        if not policies:
            problems.append(f"{f.name}: no policies")
        for pos, policy in policies.items():
            ann = _annotations(policy)
            pid = ann.get("id")
            where = f"{f.name}: {pid or pos}"
            if not pid:
                problems.append(f"{where}: missing @id")
            elif pid in seen:
                problems.append(f"{where}: @id also used in {seen[pid]}")
            else:
                seen[pid] = f.name
            if not control_ids(ann.get("control")):
                problems.append(f"{where}: missing @control")
            if policy.get("effect") == "permit" and holds & set(ann):
                problems.append(f"{where}: a hold annotation is only meaningful on a forbid policy")
        if schema is not None:
            result = validate_policies(text, schema)
            for err in result.errors:
                pid = _annotations(policies.get(err.policy_id, {})).get("id") or err.policy_id
                problems.append(f"{f.name}: {pid}: {err.error}")
    return problems


def policy_set_hash(policy_dir: Path, schema_path: Path, hold_annotations: Iterable[str]) -> str:
    h = hashlib.sha256()
    for f in _policy_files(policy_dir):
        for part in (b"file\0", f.name.encode(), b"\0", f.read_bytes(), b"\0"):
            h.update(part)
    h.update(b"schema\0" + schema_path.read_bytes() + b"\0")
    h.update(b"hold\0" + json.dumps(sorted(set(hold_annotations))).encode())
    return "sha256:" + h.hexdigest()


def _cedar_value(v: object) -> object:
    if isinstance(v, Decimal):
        # Cedar wants a point and at most 4 places; the model already rejected anything that would need rounding.
        return {"__extn": {"fn": "decimal", "arg": f"{v.quantize(_QUANTUM):f}"}}
    return v


def _uid(entity_type: str, entity_id: str) -> str:
    # Cedar string literals take JSON style escapes for quotes and backslashes, but not \uXXXX, so keep non ASCII as is.
    return f"{entity_type}::{json.dumps(entity_id, ensure_ascii=False)}"


class CedarAuthorizer:
    """Loads a directory of ``.cedar`` files and a Cedar schema once, then decides each tool call."""

    def __init__(self, policy_dir: Path, schema_path: Path, hold_annotations: Iterable[str] = ("hold",)) -> None:
        holds = sorted(set(hold_annotations))
        problems = lint_policies(policy_dir, schema_path, holds)
        if problems:
            raise PolicyLintError(problems)
        text = "\n".join(f.read_text(encoding="utf-8") for f in _policy_files(policy_dir))
        est = json.loads(policies_to_json_str(text))
        self._rules: dict[str, _Rule] = {}
        for pos, policy in est["staticPolicies"].items():
            ann = _annotations(policy)
            pid = ann["id"]
            assert pid is not None
            self._rules[pos] = _Rule(pid, control_ids(ann.get("control")), bool(set(holds) & set(ann)))
        without_holds = {
            **est,
            "staticPolicies": {k: v for k, v in est["staticPolicies"].items() if not self._rules[k].hold},
        }
        self._policies = PolicySet.from_str(text)
        self._policies_without_holds = PolicySet.from_json_str(json.dumps(without_holds))
        self._schema = Schema.from_str(schema_path.read_text(encoding="utf-8"))
        self.hold_annotations = holds
        self.policy_set_hash = policy_set_hash(policy_dir, schema_path, holds)

    def _request(self, call: ToolCall) -> tuple[dict[str, object], list[dict[str, object]]]:
        ctx = call.context
        context: dict[str, object] = {"session": call.session_id, "has_human_approval": ctx.has_human_approval}
        for key in ("amount", "record_count", "purpose_of_use", "data_class"):
            value = getattr(ctx, key)
            if value is not None:
                context[key] = _cedar_value(value)
        request: dict[str, object] = {
            "principal": _uid("Agent", call.agent_id),
            "action": _uid("Action", call.tool),
            "resource": DEFAULT_RESOURCE,
            "context": context,
        }
        entities: list[dict[str, object]] = [
            {"uid": {"type": "Agent", "id": call.agent_id}, "attrs": {"owner": call.owner}, "parents": []},
            {"uid": {"type": "Resource", "id": "default"}, "attrs": {}, "parents": []},
        ]
        return request, entities

    def _decide(self, call: ToolCall) -> tuple[AuthzOutcome, list[_Rule], list[str]]:
        request, entities = self._request(call)
        result = is_authorized(request, self._policies, entities, schema=self._schema)
        errors = [str(e) for e in result.diagnostics.errors]
        rules = [self._rules[r] for r in result.diagnostics.reasons]
        if errors:
            # Cedar skips a policy whose evaluation fails, which could hide a forbid: fail closed.
            return "deny", rules, errors
        if result.decision == Decision.Allow:
            return "allow", rules, []
        if not rules:
            return "deny", [], []  # nothing permits this call
        if any(not r.hold for r in rules):
            return "deny", [r for r in rules if not r.hold], []
        # Only hold rules stand in the way: hold only if approval would actually lead to an allow.
        again = is_authorized(request, self._policies_without_holds, entities, schema=self._schema)
        if again.decision == Decision.Allow and not again.diagnostics.errors:
            return "hold", rules, []
        return "deny", rules, []

    def authorize(self, call: ToolCall) -> AuthzDecision:
        start = time.perf_counter()
        outcome, rules, errors = self._decide(call)
        return AuthzDecision(
            decision=outcome,
            policy_ids=sorted({r.policy_id for r in rules}),
            control_ids=sorted({c for r in rules for c in r.controls}),
            errors=errors,
            policy_set_hash=self.policy_set_hash,
            latency_ms=(time.perf_counter() - start) * 1000,
        )


def load_authorizer(loaded: LoadedPolicy) -> CedarAuthorizer:
    """Build the authorizer a version 2 policy describes, with its paths taken relative to the YAML file."""
    config = loaded.policy.authz
    if config is None:
        raise ValueError(f"{loaded.source}: the policy has no authz block")
    base = Path(loaded.source).parent
    return CedarAuthorizer(base / config.policy_dir, base / config.schema_path, config.hold_annotations)
