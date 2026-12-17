// Test fixture. Control IDs here are placeholders, not a mapping to any regulation.

@id("export-permit")
@control("FIXTURE.EXPORT.1")
permit (principal, action == Action::"export_records", resource is Resource)
when { context has record_count };

@id("no-bulk-export")
@control("FIXTURE.EXPORT.2")
forbid (principal, action == Action::"export_records", resource)
when { context has record_count && context.record_count > 1000 };
