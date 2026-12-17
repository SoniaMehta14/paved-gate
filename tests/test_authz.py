"""The Cedar authorization step for agent tool calls, offline."""

from __future__ import annotations

import itertools
import json
import shutil
from decimal import Decimal
from pathlib import Path

import pytest
import yaml
from cedarpy import Decision, PolicySet, Schema, is_authorized, policies_to_json_str
from pydantic import ValidationError

from paved_gate.authz import Authorizer, ToolCall, ToolCallContext
from paved_gate.authz.cedar import (
    CedarAuthorizer,
    PolicyLintError,
    lint_policies,
    load_authorizer,
    policy_set_hash,
)
from paved_gate.authz.models import CEDAR_DECIMAL_MAX, CEDAR_DECIMAL_MIN
from paved_gate.policy.loader import load_policy

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "authz"
LOAN = FIXTURES / "loan"
SCHEMA = LOAN / "schema.cedarschema"
GOLDEN_DEFAULT_POLICY_HASH = "sha256:33ac7786e77a149a5c59de3feda13509fcc16d6ea7cef2d76ad5bfea5f19d78e"


@pytest.fixture(scope="module")
def authz() -> CedarAuthorizer:
    return CedarAuthorizer(LOAN / "policies", SCHEMA)


def call(tool: str, **context: object) -> ToolCall:
    return ToolCall(
        agent_id="loan-agent-1",
        owner="servicing-team",
        session_id="s1",
        tool=tool,
        arguments={"note": "fixture"},
        context=ToolCallContext.model_validate(context),
    )


def copy_loan(tmp_path: Path) -> tuple[Path, Path]:
    shutil.copytree(LOAN, tmp_path / "loan")
    return tmp_path / "loan" / "policies", tmp_path / "loan" / "schema.cedarschema"


# decisions


def test_cedar_authorizer_is_an_authorizer(authz: CedarAuthorizer) -> None:
    assert isinstance(authz, Authorizer)


def test_allow_small_fee_waiver(authz: CedarAuthorizer) -> None:
    d = authz.authorize(call("waive_fee", amount=Decimal("30.00")))
    assert d.decision == "allow"
    assert d.policy_ids == ["fee-waiver-permit"]
    assert d.control_ids == ["FIXTURE.FEE.1"]
    assert d.errors == []
    assert d.policy_set_hash.startswith("sha256:") and d.latency_ms >= 0


def test_fee_waiver_at_the_threshold_is_allowed(authz: CedarAuthorizer) -> None:
    assert authz.authorize(call("waive_fee", amount=Decimal("50"))).decision == "allow"


def test_hold_large_fee_waiver(authz: CedarAuthorizer) -> None:
    d = authz.authorize(call("waive_fee", amount=Decimal("80.00")))
    assert d.decision == "hold"
    assert d.policy_ids == ["fee-waiver-over-50"]
    assert d.control_ids == ["FIXTURE.FEE.2"]


def test_hold_then_allow_once_approved(authz: CedarAuthorizer) -> None:
    d = authz.authorize(call("waive_fee", amount=Decimal("80.00"), has_human_approval=True))
    assert d.decision == "allow"
    assert d.policy_ids == ["fee-waiver-permit"]


def test_explicit_deny_bulk_export(authz: CedarAuthorizer) -> None:
    d = authz.authorize(call("export_records", record_count=5000))
    assert d.decision == "deny"
    assert d.policy_ids == ["no-bulk-export"]
    assert d.control_ids == ["FIXTURE.EXPORT.2"]
    assert authz.authorize(call("export_records", record_count=10)).decision == "allow"


def test_deny_by_default_when_nothing_permits(authz: CedarAuthorizer) -> None:
    d = authz.authorize(call("close_account"))
    assert d.decision == "deny"
    assert d.policy_ids == [] and d.control_ids == [] and d.errors == []
    # a permit whose condition does not hold also leaves nothing permitting the call
    assert authz.authorize(call("export_records")).decision == "deny"


def test_undeclared_tool_is_denied_with_errors(authz: CedarAuthorizer) -> None:
    d = authz.authorize(call("delete_everything"))
    assert d.decision == "deny"
    assert d.errors and "does not exist in the supplied schema" in d.errors[0]


def test_hold_with_no_permit_underneath_is_a_deny(authz: CedarAuthorizer) -> None:
    d = authz.authorize(call("refund", amount=Decimal("80.00")))
    assert d.decision == "deny"
    assert d.policy_ids == ["refund-over-50"]
    assert authz.authorize(call("refund", amount=Decimal("80.00"), has_human_approval=True)).decision == "deny"


def test_hold_plus_plain_forbid_is_a_deny(authz: CedarAuthorizer) -> None:
    d = authz.authorize(call("waive_fee", amount=Decimal("80.00"), data_class="restricted"))
    assert d.decision == "deny"
    assert d.policy_ids == ["fee-waiver-restricted-data"]
    assert d.control_ids == ["FIXTURE.DATA.1", "FIXTURE.FEE.3"]


def test_resource_is_the_default_resource(tmp_path: Path) -> None:
    policies, schema = copy_loan(tmp_path)
    (policies / "close.cedar").write_text(
        '@id("close-default-only")\n@control("FIXTURE.CLOSE.1")\n'
        'permit (principal, action == Action::"close_account", resource == Resource::"default");\n'
    )
    assert CedarAuthorizer(policies, schema).authorize(call("close_account")).decision == "allow"


def test_non_ascii_agent_id_reaches_cedar(authz: CedarAuthorizer) -> None:
    c = call("waive_fee", amount=Decimal("1")).model_copy(update={"agent_id": 'agent "é" \\ 1'})
    assert authz.authorize(c).decision == "allow"


# context values


@pytest.mark.parametrize(
    "amount",
    ["NaN", "Infinity", "-Infinity", "50.00001", "0.12345", "922337203685477.5808", "-922337203685477.5809"],
)
def test_amount_rejected_before_cedar(amount: str) -> None:
    with pytest.raises(ValidationError):
        ToolCallContext(amount=Decimal(amount))


@pytest.mark.parametrize("count", [-1, 2**63])
def test_record_count_rejected_before_cedar(count: int) -> None:
    with pytest.raises(ValidationError):
        ToolCallContext(record_count=count)


@pytest.mark.parametrize(
    ("amount", "decision"),
    [
        ("50.1000", "hold"),  # trailing zeros are fine
        ("0.0001", "allow"),
        ("1E+2", "hold"),  # exponent form becomes a plain decimal for Cedar
        (str(CEDAR_DECIMAL_MAX), "hold"),
        (str(CEDAR_DECIMAL_MIN), "allow"),
    ],
)
def test_boundary_amounts_reach_cedar_without_errors(authz: CedarAuthorizer, amount: str, decision: str) -> None:
    d = authz.authorize(call("waive_fee", amount=Decimal(amount)))
    assert d.errors == []
    assert d.decision == decision


def test_record_count_at_the_long_limit_reaches_cedar(authz: CedarAuthorizer) -> None:
    d = authz.authorize(call("export_records", record_count=2**63 - 1))
    assert d.errors == [] and d.decision == "deny"


# lint


def lint_problems(tmp_path: Path, extra: str, name: str = "extra.cedar") -> list[str]:
    policies, schema = copy_loan(tmp_path)
    (policies / name).write_text(extra)
    return lint_policies(policies, schema)


def test_repo_fixture_lints_clean() -> None:
    assert lint_policies(LOAN / "policies", SCHEMA) == []


def test_every_cedar_file_in_the_repo_lints_clean() -> None:
    skip = {".venv", "results", "logs", "node_modules", ".git"}
    dirs = {f.parent for f in ROOT.rglob("*.cedar") if not skip & set(f.relative_to(ROOT).parts)}
    assert dirs, "expected at least the test fixture policies"
    for d in sorted(dirs):
        assert lint_policies(d, None) == [], d


def test_file_without_control_fails_lint(tmp_path: Path) -> None:
    problems = lint_problems(tmp_path, '@id("no-control")\npermit (principal, action == Action::"refund", resource);\n')
    assert problems == ["extra.cedar: no-control: missing @control"]
    with pytest.raises(PolicyLintError, match="missing @control"):
        CedarAuthorizer(tmp_path / "loan" / "policies", tmp_path / "loan" / "schema.cedarschema")


def test_empty_control_fails_lint(tmp_path: Path) -> None:
    problems = lint_problems(
        tmp_path, '@id("blank")\n@control(" , ")\npermit (principal, action == Action::"refund", resource);\n'
    )
    assert problems == ["extra.cedar: blank: missing @control"]


def test_missing_and_duplicate_id_fail_lint(tmp_path: Path) -> None:
    problems = lint_problems(
        tmp_path,
        '@control("X.1")\npermit (principal, action == Action::"refund", resource);\n'
        '@id("export-permit")\n@control("X.2")\npermit (principal, action == Action::"refund", resource);\n',
    )
    assert problems == [
        "extra.cedar: policy0: missing @id",
        "extra.cedar: export-permit: @id also used in exports.cedar",
    ]


def test_hold_on_permit_fails_lint(tmp_path: Path) -> None:
    problems = lint_problems(
        tmp_path, '@id("p")\n@control("X.1")\n@hold\npermit (principal, action == Action::"refund", resource);\n'
    )
    assert problems == ["extra.cedar: p: a hold annotation is only meaningful on a forbid policy"]


def test_policy_breaking_the_schema_fails_lint(tmp_path: Path) -> None:
    problems = lint_problems(
        tmp_path,
        '@id("typo")\n@control("X.1")\npermit (principal, action == Action::"refund", resource)\n'
        "when { context.amout > 5 };\n",
    )
    assert len(problems) == 1 and problems[0].startswith("extra.cedar: typo: ")


def test_parse_error_empty_file_and_templates_fail_lint(tmp_path: Path) -> None:
    policies, schema = copy_loan(tmp_path)
    (policies / "broken.cedar").write_text("permit (")
    (policies / "empty.cedar").write_text("// nothing here\n")
    (policies / "template.cedar").write_text(
        '@id("t")\n@control("X.1")\npermit (principal == ?principal, action, resource);\n'
    )
    problems = lint_policies(policies, schema)
    assert problems[0].startswith("broken.cedar: ")
    assert problems[1:] == ["empty.cedar: no policies", "template.cedar: policy templates are not supported"]


def test_missing_policies_and_bad_schema_fail_lint(tmp_path: Path) -> None:
    (tmp_path / "bad.cedarschema").write_text("entity {")
    problems = lint_policies(tmp_path, tmp_path / "bad.cedarschema")
    assert problems[0].startswith("bad.cedarschema: schema does not load")
    assert problems[1] == f"{tmp_path}: no .cedar policy files"


# hold filtering round trip

ROUND_TRIP = """
@id("permit-all-fees")
@control("X.1, X.2")
@owner("servicing")
permit (principal, action == Action::"waive_fee", resource is Resource)
when { context has purpose_of_use && context.purpose_of_use like "serv*" }
unless { context has data_class && context.data_class == "restricted" };

@id("hold-big")
@control("X.3")
@hold
forbid (principal, action == Action::"waive_fee", resource)
when { context has amount && context.amount.greaterThan(decimal("50.0")) }
unless { context.has_human_approval };

@id("deny-huge")
@control("X.4")
@review("quarterly")
forbid (principal, action == Action::"waive_fee", resource)
when { context has amount && context.amount.greaterThanOrEqual(decimal("10000.0")) }
unless { principal.owner == "treasury" };
"""
WITHOUT_HOLD = ROUND_TRIP.split('@id("hold-big")')[0] + '@id("deny-huge")' + ROUND_TRIP.split('@id("deny-huge")')[1]


def test_hold_filtering_round_trips_policy_json(tmp_path: Path) -> None:
    (tmp_path / "p.cedar").write_text(ROUND_TRIP)
    authz = CedarAuthorizer(tmp_path, SCHEMA)
    filtered = authz._policies_without_holds
    original = json.loads(policies_to_json_str(ROUND_TRIP))["staticPolicies"]
    kept = json.loads(policies_to_json_str(str(filtered)))["staticPolicies"]

    # only the hold policy is gone, and every kept policy keeps its annotations and conditions
    assert sorted(p["annotations"]["id"] for p in kept.values()) == ["deny-huge", "permit-all-fees"]
    by_id = {p["annotations"]["id"]: p for p in original.values()}
    for p in kept.values():
        assert p == by_id[p["annotations"]["id"]]
    assert by_id["permit-all-fees"]["annotations"] == {
        "id": "permit-all-fees",
        "control": "X.1, X.2",
        "owner": "servicing",
    }
    assert [c["kind"] for c in by_id["permit-all-fees"]["conditions"]] == ["when", "unless"]

    # and it decides exactly like the source text with the hold rule deleted, over a grid of requests
    reference, schema = PolicySet.from_str(WITHOUT_HOLD), Schema.from_str(SCHEMA.read_text())
    grid = itertools.product(
        [None, "1.0", "80.0", "10000.0"],
        [None, "servicing", "marketing"],
        [None, "restricted"],
        [False, True],
        ["treasury", "ops"],
    )
    for amount, purpose, data_class, approved, owner in grid:
        context: dict[str, object] = {"session": "s", "has_human_approval": approved}
        if amount is not None:
            context["amount"] = {"__extn": {"fn": "decimal", "arg": amount}}
        if purpose is not None:
            context["purpose_of_use"] = purpose
        if data_class is not None:
            context["data_class"] = data_class
        request = {
            "principal": 'Agent::"a"',
            "action": 'Action::"waive_fee"',
            "resource": 'Resource::"default"',
            "context": context,
        }
        entities = [
            {"uid": {"type": "Agent", "id": "a"}, "attrs": {"owner": owner}, "parents": []},
            {"uid": {"type": "Resource", "id": "default"}, "attrs": {}, "parents": []},
        ]
        got = is_authorized(request, filtered, entities, schema=schema)
        want = is_authorized(request, reference, entities, schema=schema)
        assert got.decision == want.decision != Decision.NoDecision, context
        assert {authz._rules[r].policy_id for r in got.diagnostics.reasons} == set(
            want.diagnostics.id_annotations_by_reason.values()
        )


# policy set hash


def test_policy_set_hash_covers_files_schema_and_hold_annotations(tmp_path: Path) -> None:
    policies, schema = copy_loan(tmp_path)
    base = policy_set_hash(policies, schema, ["hold"])
    assert base == policy_set_hash(policies, schema, ["hold", "hold"])
    assert base == CedarAuthorizer(policies, schema).policy_set_hash
    assert base != policy_set_hash(policies, schema, ["hold", "approval"])
    schema.write_text(schema.read_text() + "\n")
    assert base != policy_set_hash(policies, schema, ["hold"])
    schema.write_text(schema.read_text()[:-1])
    assert base == policy_set_hash(policies, schema, ["hold"])
    (policies / "fees.cedar").write_text((policies / "fees.cedar").read_text().replace("50.00", "60.00"))
    assert base != policy_set_hash(policies, schema, ["hold"])


def test_custom_hold_annotation(tmp_path: Path) -> None:
    policies, schema = copy_loan(tmp_path)
    fees = policies / "fees.cedar"
    fees.write_text(fees.read_text().replace("@hold", '@approval("four eyes")'))
    big = call("waive_fee", amount=Decimal("80.00"))
    assert CedarAuthorizer(policies, schema).authorize(big).decision == "deny"
    assert CedarAuthorizer(policies, schema, ["approval"]).authorize(big).decision == "hold"


# policy YAML


def test_version_2_policy_builds_the_authorizer() -> None:
    loaded = load_policy(FIXTURES / "loan.policy.yaml")
    assert loaded.policy.version == 2 and loaded.policy.authz is not None
    authz = load_authorizer(loaded)
    assert authz.authorize(call("waive_fee", amount=Decimal("80.00"))).decision == "hold"


def test_authz_block_needs_version_2(tmp_path: Path) -> None:
    data = yaml.safe_load((FIXTURES / "loan.policy.yaml").read_text())
    data["version"] = 1
    (tmp_path / "v1.policy.yaml").write_text(yaml.safe_dump(data))
    with pytest.raises(ValidationError, match="needs policy version 2"):
        load_policy(tmp_path / "v1.policy.yaml")


def test_policy_without_authz_block_cannot_build_an_authorizer() -> None:
    with pytest.raises(ValueError, match="no authz block"):
        load_authorizer(load_policy(ROOT / "policy" / "paved_gate.policy.yaml"))


def test_version_1_policy_hash_is_unchanged() -> None:
    assert load_policy(ROOT / "policy" / "paved_gate.policy.yaml").policy_hash == GOLDEN_DEFAULT_POLICY_HASH
