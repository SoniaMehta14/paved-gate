"""Typed inputs and outputs of the tool call authorization step, independent of the policy engine."""

from __future__ import annotations

from decimal import Decimal
from typing import Literal, Protocol, runtime_checkable

from pydantic import Field, JsonValue, field_validator

from paved_gate.policy.models import _Strict

# Cedar's decimal is a signed 64 bit integer scaled by 10,000: four places after the point.
CEDAR_DECIMAL_PLACES = 4
CEDAR_DECIMAL_MIN = Decimal("-922337203685477.5808")
CEDAR_DECIMAL_MAX = Decimal("922337203685477.5807")
CEDAR_LONG_MAX = 2**63 - 1


class ToolCallContext(_Strict):
    """The facts about one tool call that policies decide on.

    Trust contract: only the trusted enforcement point (the proxy or hook that will execute the call) builds this
    object. It is never filled from model output, from tool arguments as the model wrote them, or from a caller's
    payload.

    * ``amount``, ``record_count``, ``purpose_of_use`` and ``data_class`` are derived and checked by the enforcement
      point from the exact ``ToolCall.arguments`` it will forward, and it forwards exactly those arguments. Otherwise a
      context that passes policy could sit next to arguments that do something else.
    * ``has_human_approval`` may be true only after the enforcement point has verified an approval for this exact
      call. It is a boolean in Phase 1; it is the slot that becomes a verified approval reference once approvals are
      recorded in the ledger.

    The authorizer cannot check this contract itself; it is a precondition of every decision.
    """

    amount: Decimal | None = None
    record_count: int | None = Field(default=None, ge=0, le=CEDAR_LONG_MAX)
    has_human_approval: bool = False
    purpose_of_use: str | None = None
    data_class: str | None = None

    @field_validator("amount")
    @classmethod
    def _cedar_decimal(cls, v: Decimal | None) -> Decimal | None:
        # Rejected rather than rounded: rounding a money amount can change the decision.
        if v is None:
            return v
        if not v.is_finite():
            raise ValueError("amount must be a finite number")
        exponent = v.normalize().as_tuple().exponent
        if isinstance(exponent, int) and exponent < -CEDAR_DECIMAL_PLACES:
            raise ValueError(f"amount has more than {CEDAR_DECIMAL_PLACES} decimal places")
        if not CEDAR_DECIMAL_MIN <= v <= CEDAR_DECIMAL_MAX:
            raise ValueError(f"amount must be within [{CEDAR_DECIMAL_MIN}, {CEDAR_DECIMAL_MAX}]")
        return v


class ToolCall(_Strict):
    """One tool call an agent wants to make. Built by the trusted enforcement point; see ``ToolCallContext``."""

    agent_id: str = Field(min_length=1)
    owner: str
    session_id: str
    tool: str = Field(min_length=1)
    arguments: dict[str, JsonValue] = Field(default_factory=dict)
    context: ToolCallContext = ToolCallContext()


AuthzOutcome = Literal["allow", "deny", "hold"]


class AuthzDecision(_Strict):
    decision: AuthzOutcome
    policy_ids: list[str]  # the @id of each policy that determined the decision
    control_ids: list[str]  # the @control IDs of those policies, sorted and unique
    errors: list[str]  # why a request could not be evaluated; any error is a deny
    policy_set_hash: str  # sha256 over the policy files, the schema and the hold annotations
    latency_ms: float


@runtime_checkable
class Authorizer(Protocol):
    """Decides allow, deny or hold for a tool call, deterministically and locally.

    Synchronous on purpose: the yes or no decision must not depend on a network call or an LLM, and an in process
    policy evaluation takes microseconds, so async would add overhead without benefit. Async callers call it directly.
    """

    def authorize(self, call: ToolCall) -> AuthzDecision: ...
