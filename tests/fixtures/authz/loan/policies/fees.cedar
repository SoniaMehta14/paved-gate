// Test fixture. Control IDs here are placeholders, not a mapping to any regulation.

@id("fee-waiver-permit")
@control("FIXTURE.FEE.1")
permit (principal is Agent, action == Action::"waive_fee", resource is Resource);

@id("fee-waiver-over-50")
@control("FIXTURE.FEE.2")
@hold
forbid (principal, action == Action::"waive_fee", resource)
when { context has amount && context.amount.greaterThan(decimal("50.00")) }
unless { context.has_human_approval };

@id("fee-waiver-restricted-data")
@control("FIXTURE.DATA.1, FIXTURE.FEE.3")
forbid (principal, action == Action::"waive_fee", resource)
when { context has data_class && context.data_class == "restricted" };

// A hold with no permit underneath: approval would not make this call allowed.
@id("refund-over-50")
@control("FIXTURE.REFUND.1")
@hold
forbid (principal, action == Action::"refund", resource)
when { context has amount && context.amount.greaterThan(decimal("50.00")) }
unless { context.has_human_approval };
