# ResearchLens --- Module Implementation Guide

> **Historical Reference (v1.0, aligned with initial v2.1 spec):** Describes the foundational Modules 1–7 cycle prior to later duplicate-decision, enrichment, and Hybrid Search / LLM Q&A milestones (`a3378e7`). Use `IMPLEMENTATION_STATUS.md`, `DECISIONS.md`, and `GEMINI.md` for current architecture and progress.

**Version:** 1.0\
**Aligned with:** ResearchLens v2.1 project specification\
**Purpose:** Explain what each implementation module is responsible for,
how its workflows should behave, how to implement it, and how to verify
completion.

------------------------------------------------------------------------

## 1. How to use this guide

This document is the module-level implementation reference for
ResearchLens. Before starting a module, the coding agent must:

1.  Read `PROJECT_CONTEXT.md`, `.agents/rules/database-schema.md`,
    `.agents/rules/service-boundaries.md`, `GEMINI.md`, `DECISIONS.md`,
    and `IMPLEMENTATION_STATUS.md`.
2.  Inspect the current repository and relevant existing code.
3.  Read the corresponding module section in this guide.
4.  Confirm the module's dependencies and current status.
5.  Implement only that module, with focused tests.
6.  Run the required checks and update `IMPLEMENTATION_STATUS.md` only
    after verifying the work.

**Precedence:** The six project files above remain authoritative for
product requirements, schema, architecture, security, and actual
progress. This guide explains implementation. If this guide appears to
conflict with an authoritative project file or a newer explicit user
decision, follow the authoritative source and flag the discrepancy. Do
not silently change scope.

### Implementation conventions

-   Django + Django REST Framework is the only backend and sole schema
    owner.
-   React + JavaScript + Vite + Tailwind CSS is the frontend.
-   PostgreSQL 16 is the database.
-   Use the existing Docker Compose services: `db`, `backend`, and
    `frontend`.
-   Keep exactly five core tables: `departments`, `users`,
    `faculty_profiles`, `publications`, and `publication_authors`.
-   Implement one module at a time. Keep code readable, testable, and
    proportionate to the requirement.
-   Enforce authorization on the backend. Frontend hiding is not
    security.
-   Do not add a service, dependency, table, background worker, or
    infrastructure component without explicit approval.
-   Do not store PDFs or full research papers. Store metadata and
    external links only.
-   Do not implement deferred AI, analytics, citation metrics, fuzzy
    matching, automatic merging, or full deduplication as part of
    unrelated modules.

------------------------------------------------------------------------

## 2. Overall module map and dependencies

  -------------------------------------------------------------------------
  Module            Name              Main responsibility Current status
  ----------------- ----------------- ------------------- -----------------
  1                 Core foundation,  Database            Complete
                    schema,           foundation,         
                    authentication &  identity, JWT,      
                    RBAC              roles, core         
                                      permissions         

  2                 Department &      Department          Complete
                    faculty           administration,     
                    administration    faculty onboarding  
                                      and lifecycle       

  3                 Faculty profile & Faculty             Complete
                    directory         self-service        
                                      profile APIs and    
                                      public active       
                                      directory           

  4                 Publication       Canonical           Complete
                    repository &      publication APIs    
                    associations      and independent     
                                      faculty association 
                                      management          

  5                 Manual            Faculty-submitted   Next (Pending)
                    publication       publications and    
                    submission &      Crossref/OpenAlex   
                    enrichment        enrichment          

  6                 Publication       Permitted Google    Pending
                    discovery &       Scholar             
                    confirmation      import/discovery    
                                      and independent     
                                      faculty             
                                      confirmation        

  7                 Search, filtering Search/filter APIs  Pending
                    & frontend        and React user      
                    integration       interface           
                                      integration         
  -------------------------------------------------------------------------

### Dependency order

-   Modules 1 and 2 provide the foundation and administration needed by
    later modules.
-   Module 3 depends on authentication, roles, departments, and faculty
    profiles.
-   Module 4 depends on the canonical publication and publication-author
    schema plus association permissions.
-   Module 5 depends on Module 4 because manual submission must reuse
    the central repository and its association rules.
-   Module 6 depends on Modules 4 and 5 because discovery must reuse
    canonical records and create independent faculty associations
    safely.
-   Module 7 integrates the completed backend capabilities. Basic UI
    work may be developed incrementally, but do not let frontend work
    redefine backend rules.

Do not start a dependent module while its required behavior in an
earlier module is missing or unstable. If a small prerequisite is
needed, identify it explicitly rather than quietly expanding the module.

------------------------------------------------------------------------

# Module 1 --- Core foundation, schema, authentication & RBAC

**Status: Complete.** This section documents the expected behavior and
helps prevent regressions. Do not rebuild completed work.

## Objective

Establish the application's technical foundation: Django project
structure, PostgreSQL schema, authentication, role definitions, and
reusable server-side authorization.

## Responsibilities

-   Configure Django and Django REST Framework.
-   Connect Django to PostgreSQL 16.
-   Define the five core models and their constraints.
-   Provide JWT login, refresh, and authenticated-user identity.
-   Establish the three stored roles: `FACULTY`, `DEPT_ADMIN`,
    `SUPER_ADMIN`.
-   Provide reusable permission logic for role, ownership, and
    department scope.
-   Keep Django migrations as the only schema-change mechanism.

## Data model

The five core tables are:

1.  `departments`
2.  `users`
3.  `faculty_profiles`
4.  `publications`
5.  `publication_authors`

Use `.agents/rules/database-schema.md` for the authoritative fields,
nullability, constraints, indexes, and relationships. Do not create
additional tables.

Important identity rules:

-   A `FACULTY` user's `User.department_id` is `NULL`; the faculty
    department is stored in `FacultyProfile.department_id`.
-   A `DEPT_ADMIN` user must have `User.department_id`; this is their
    authorization scope.
-   A `SUPER_ADMIN` may have a null department.
-   Public visitors are unauthenticated read-only users, not a stored
    role.

## Authentication behavior

Existing endpoints, as recorded in implementation status:

-   `POST /api/v1/auth/login/`
-   `POST /api/v1/auth/refresh/`
-   `GET /api/v1/auth/me/`

Use `djangorestframework-simplejwt`. Never store plaintext passwords.
Inactive users must not be able to authenticate.

## Authorization design

Keep distinct concepts separate:

-   **Role permission:** Is the caller a faculty member, department
    admin, or super admin?
-   **Department scope:** Is the requested faculty/department within the
    admin's department?
-   **Association ownership:** Does this association belong to the
    authenticated faculty member?
-   **Association eligibility:** Is the faculty member associated with
    this publication?
-   **Public visibility:** Is the association approved and not removed?

Do not turn these into one overly restrictive global permission. For
example, faculty must be able to inspect their own pending, approved,
and rejected associations, while public visibility remains limited to
approved and not removed associations.

## Implementation and verification notes

Module 1 is complete, including normalized DOI/title support, the
partial unique normalized DOI constraint, the title/year index,
bulk-safe normalization, and `GOOGLE_SCHOLAR` metadata source choice.
The latest verified backend suite reports 26/26 tests passing across
Modules 1--4.

If a later module exposes a genuine foundation defect:

1.  Identify the exact defect and affected rule.
2.  Add a focused regression test.
3.  Make the smallest compatible fix.
4.  Check migrations for unintended schema changes.
5.  Update status only after the fix passes validation.

Do not use a later module as an excuse to redesign authentication or the
schema.

------------------------------------------------------------------------

# Module 2 --- Department & faculty administration

**Status: Complete.** This section documents existing behavior; do not
recreate it.

## Objective

Allow authorized administrators to manage departments and onboard/manage
faculty while enforcing department boundaries and preserving historical
records.

## A. Department administration

Existing route family:

-   `/api/v1/departments/`

Expected operations:

-   `SUPER_ADMIN`: create, list, retrieve, update, activate, and
    deactivate departments.
-   `DEPT_ADMIN`: read-only access to their own department.
-   `FACULTY`: no department-administration access (`403`).

Implementation behavior:

1.  Derive the department-admin scope from the authenticated user's
    `department_id`.
2.  Never accept a department-admin's scope from a request-body field or
    query parameter.
3.  Validate department code uniqueness and required fields.
4.  Preserve existing department records; deactivation is a status
    change, not deletion.
5.  Ensure list and detail queries are scoped before serialization.

## B. Faculty onboarding and administration

Existing route family:

-   `/api/v1/admin/faculty/`

Expected operations:

-   Authorized admins create faculty accounts and profiles.
-   `DEPT_ADMIN` can manage faculty only in their own department.
-   `SUPER_ADMIN` can manage faculty institution-wide and choose the
    department.
-   Admins can update admin-controlled fields and deactivate/reactivate
    faculty.

Faculty onboarding should create the `User` and `FacultyProfile`
atomically:

1.  Validate the supplied profile and account data.
2.  For a `DEPT_ADMIN`, derive the faculty profile's department from
    `request.user.department_id`.
3.  For a `SUPER_ADMIN`, validate the explicitly selected department.
4.  Create a `User` with role `FACULTY` and `User.department_id = NULL`.
5.  Create the corresponding `FacultyProfile`.
6.  If either creation fails, roll back both records.
7.  Do not return a plaintext password. Use the project's agreed secure
    initial-credential approach; do not invent an email-delivery
    workflow.

Admin-controlled fields include designation, department assignment,
institutional email, official profile URL, Scholar profile URL, Scholar
ID, and ORCID, as permitted by the current schema and API contract.
Never guess institutional email addresses.

## C. Faculty activation and departure

Deactivation/reactivation must update both:

-   `User.is_active`
-   `FacultyProfile.is_active`

Perform the paired update atomically. Deactivation must prevent
authentication but must not delete the profile, publication records, or
publication-author associations. Preserve history.

## Module 2 verification

Tests should cover:

-   Super-admin department CRUD and activation behavior.
-   Department-admin own-department read-only scope.
-   Faculty denial.
-   Department-admin cannot create, view, or update faculty outside
    their department.
-   Super-admin can manage faculty across departments.
-   Faculty onboarding creates both records or neither.
-   Faculty users have `User.department_id = NULL`.
-   Department-admin department is derived from the authenticated user,
    not client input.
-   Duplicate email and invalid/inactive department validation.
-   Deactivation/reactivation synchronizes user and profile status.
-   Deactivated faculty cannot authenticate.
-   Existing publication history remains intact.

The current implementation status reports Modules 1--4 complete and
26/26 tests passing. Re-run tests when modifying dependent behavior; do
not assume this historical result proves new code is correct.

------------------------------------------------------------------------

# Module 3 --- Faculty profile & public directory APIs

**Status: Complete.**

## Objective

Provide faculty with a safe self-service profile endpoint and allow
public visitors to browse the active faculty directory and public
faculty profiles.

This module is about faculty identity/profile information. It is not the
publication repository module.

## Responsibilities

### Faculty self-service

A logged-in faculty member should be able to:

-   Retrieve their own faculty profile.
-   Update only the permitted personal fields:
    -   `qualifications`
    -   `research_interests`

The backend must identify the faculty profile through `request.user` and
its related `FacultyProfile`. Do not accept a client-supplied faculty ID
as proof of ownership.

Faculty must not be able to modify:

-   Full name, unless a later explicit requirement permits it.
-   Designation.
-   Department.
-   Institutional email.
-   Official profile URL.
-   Scholar profile URL or Scholar ID.
-   ORCID.
-   User role or account activation.
-   Another faculty member's profile.

Admin-controlled profile fields remain under Module 2's administrative
APIs.

### Public directory

Unauthenticated visitors should be able to:

-   List active faculty profiles.
-   View an individual active faculty profile.
-   Discover faculty by department.
-   See only information intended for public display.

Directory queries must exclude inactive faculty profiles and users. Do
not expose password hashes, JWT data, internal account fields, or other
private account information.

The public directory must not expose pending/rejected/removed
publications by attempting to implement publication logic independently.
Publication visibility belongs to Module 4 and must use its canonical
association rule.

## Suggested API shape

Follow existing URL and serializer conventions in the repository. A
reasonable route family is:

-   `GET /api/v1/faculty/me/` --- current faculty member's profile.
-   `PATCH /api/v1/faculty/me/` --- update permitted self-service
    fields.
-   `GET /api/v1/faculty/` --- public active directory, with department
    filtering.
-   `GET /api/v1/faculty/<id>/` --- public active faculty profile.

These are implementation suggestions, not permission to duplicate or
replace routes that already exist. Inspect the current URL configuration
first.

## Backend implementation sequence

1.  Inspect the existing `FacultyProfile` model, Module 2
    serializers/views, URL patterns, and permission classes.
2.  Define separate serializers for:
    -   Faculty self-service read/update.
    -   Public directory list.
    -   Public faculty detail.
3.  Use a strict allowlist for self-service writable fields. Do not use
    unrestricted `fields = "__all__"` for writes.
4.  Resolve the current user's profile from the authenticated request.
5.  Implement public list/detail querysets that include only active
    faculty and active users.
6.  Add department filtering using a validated department identifier or
    code consistent with existing conventions.
7.  Add pagination if the project already uses a standard pagination
    configuration; avoid introducing a new pagination framework.
8.  Ensure public serializers expose only intended profile fields.
9.  Add tests for permissions, filtering, inactive profiles, and
    field-level write restrictions.

## Frontend responsibility

This module may provide the data contracts consumed later by the UI. Do
not build the entire frontend here unless the current implementation
plan explicitly combines it with Module 7.

## Module 3 acceptance criteria

-   Faculty can retrieve and update their own profile.
-   Faculty can change only `qualifications` and `research_interests`.
-   Attempts to change protected fields are rejected or ignored safely
    according to the API's established validation convention; tests must
    prove protected values do not change.
-   Faculty cannot access or modify another faculty member's private
    self-service endpoint.
-   Public visitors can list and view active faculty.
-   Inactive users/profiles are excluded from public results.
-   Department filtering works and does not bypass active-status rules.
-   Public responses do not expose private account fields.
-   Tests cover authenticated and unauthenticated behavior.

------------------------------------------------------------------------

# Module 4 --- Publication repository & faculty associations

**Status: Complete.**

## Objective

Build the central publication repository and the APIs through which
faculty view, confirm, reject, remove, restore, and edit publication
associations.

This is the core domain module. The central design rule is:

**One canonical publication record; one independent association for each
DDU faculty co-author.**

## A. Canonical publication record

The `Publication` row stores shared bibliographic metadata once. Use the
existing schema; do not create a separate publication row for every
faculty member.

Fields include title, DOI, normalized DOI/title, abstract, publication
year/date, venue, venue type, publisher, keywords, paper URL, source
URL, metadata source, last updater, and timestamps. Consult
`database-schema.md` for exact constraints.

Store metadata and external URLs only. Never upload or store PDFs.

## B. Ordered authors and faculty associations

`PublicationAuthor` stores the ordered author list.

-   External authors: `faculty_id = NULL`, `approval_status = NULL`.
-   DDU faculty authors: linked `faculty_id`, with `PENDING`,
    `APPROVED`, or `REJECTED`.
-   `author_position` is 1-based and preserves the author order.
-   `is_removed` controls whether that faculty member displays the
    publication on their own profile.

Do not create duplicate associations for the same publication/faculty
pair. Respect the database constraints.

## C. Association state and visibility

A publication appears on a faculty member's public profile if and only
if:

`approval_status == "APPROVED" AND is_removed == FALSE`

The state is independent for each faculty member.

  ------------------------------------------------------------------------
  Association state           Public on that faculty Meaning
                                            profile? 
  --------------------- ---------------------------- ---------------------
  `PENDING`, not                                  No Awaiting that faculty
  removed                                            member's decision

  `APPROVED`, not                                Yes Confirmed and visible
  removed                                            

  `REJECTED`, not                                 No Rejected by that
  removed                                            faculty member

  Any status, removed                             No Hidden by that
                                                     faculty member
  ------------------------------------------------------------------------

A rejected association is retained and may later be approved by that
same faculty member. Removing an association does not delete it.
Restoring it changes only that faculty member's `is_removed` flag.

**Rediscovery and repeated requests must not silently alter association
state.** In particular, if `is_removed = TRUE`, imports or rediscovery
must preserve it. Only the faculty member can explicitly restore their
own association.

## D. Faculty operations

Faculty should be able to:

1.  List their own associations, including pending, approved, and
    rejected states.
2.  View association details.
3.  Approve their own pending association.
4.  Reject their own pending association.
5.  Approve a previously rejected association if the agreed workflow
    permits the faculty member to change their decision.
6.  Remove an association from their own profile.
7.  Restore their own removed association.
8.  View public/approved publication information as appropriate.

Every operation must resolve the target association against the
authenticated faculty profile. Never trust a supplied `faculty_id`.

Approval/rejection endpoints should validate the requested transition
and act only on the requesting faculty member's own association. Do not
allow a faculty member to change another co-author's state.

## E. Shared metadata editing

Any faculty member associated with a publication may directly edit the
shared publication metadata.

Implementation behavior:

1.  Resolve the publication.
2.  Verify the authenticated faculty member has an association with that
    publication, using the agreed association eligibility rule.
3.  Validate only publication metadata fields that are editable under
    the API contract.
4.  Update the single canonical `Publication` row.
5.  Set `last_updated_by` to the authenticated user and update the
    timestamp.
6.  Ensure all faculty associations refer to the same updated
    publication record.

There is no change-request or admin-approval workflow for ordinary
shared metadata edits in the initial version. Do not add
`PublicationChangeRequest` or audit tables.

Do not confuse the permission to edit shared metadata with permission to
approve, reject, remove, or restore another faculty member's
association. These are separate operations with separate ownership
checks.

## Suggested API shape

Inspect existing routes before creating new ones. A possible route
family is:

-   `GET /api/v1/publications/` --- repository listing/search baseline.
-   `GET /api/v1/publications/<id>/` --- publication detail.
-   `GET /api/v1/faculty/me/publications/` --- current faculty member's
    associations and states.
-   `POST /api/v1/publications/<id>/association/approve/`
-   `POST /api/v1/publications/<id>/association/reject/`
-   `POST /api/v1/publications/<id>/association/remove/`
-   `POST /api/v1/publications/<id>/association/restore/`
-   `PATCH /api/v1/publications/<id>/` --- shared metadata update for an
    associated faculty member.

These are suggested shapes only. Follow existing URL naming and API
conventions; do not create duplicate endpoints if equivalent routes
exist.

## Backend implementation sequence

1.  Inspect the current `Publication` and `PublicationAuthor` models,
    normalization services, constraints, permissions, and URL structure.
2.  Define serializers for publication read/write and association
    read/state operations.
3.  Implement repository list/detail querysets without exposing internal
    or unauthorized association state.
4.  Implement the current faculty member's association listing,
    including all three approval states.
5.  Implement approval/rejection with ownership and transition
    validation.
6.  Implement remove/restore as updates to only the caller's
    association.
7.  Implement shared metadata editing with association eligibility
    checks.
8.  Keep public faculty publication output filtered by `APPROVED` and
    not removed.
9.  Ensure external authors remain valid with null faculty and approval
    status.
10. Add tests for co-author independence, duplicate association
    prevention, state transitions, visibility, metadata editing, and
    history retention.

## Module 4 acceptance criteria

-   A publication is stored once and shared by all co-authors.
-   Author order is preserved.
-   External authors use null faculty and null approval status.
-   Each DDU faculty member has an independent association.
-   Faculty can see their own pending, approved, and rejected
    associations.
-   Only approved and not removed associations appear on public faculty
    profiles.
-   Approval/rejection/removal/restoration affects only the caller's
    association.
-   Removed associations remain stored; central publications are never
    deleted by these operations.
-   Rediscovery-like repeated association creation does not overwrite an
    existing status or removal flag.
-   Associated faculty can directly edit shared metadata.
-   Shared metadata updates the canonical row and records
    `last_updated_by`.
-   Unassociated faculty cannot edit a publication.
-   Tests prove one co-author's decision does not affect another
    co-author.

------------------------------------------------------------------------

# Module 5 --- Manual publication submission & metadata enrichment

**Status: Completed**

## Objective

Allow a faculty member to submit a publication manually while reusing an
existing canonical record whenever possible and enriching incomplete
metadata through Crossref/OpenAlex where useful.

## Workflow

1.  Faculty searches the central repository before submitting.
2.  If the publication already exists, the faculty member confirms their
    association with that canonical record.
3.  If it does not exist, the backend may query Crossref and/or OpenAlex
    for metadata.
4.  The faculty member reviews the retrieved information and supplies
    missing required fields.
5.  The backend validates the final metadata.
6.  Create one canonical publication record.
7.  Create the submitting faculty member's association as `APPROVED`,
    because the faculty member explicitly submitted/confirmed it.
8.  Other identified DDU faculty co-authors receive independent
    `PENDING` associations, where those co-authors can be reliably
    identified.
9.  Preserve the ordered author list.

## Important validation rules

-   `publication_year` is required. Do not create an incomplete
    publication without a valid year.
-   `source_url` is required by the schema; use `''` when no external
    discovery/source URL applies.
-   `paper_url` is optional and points to the paper/publisher landing
    page.
-   `metadata_source` must use the agreed choices: `GOOGLE_SCHOLAR`,
    `OPENALEX`, `CROSSREF`, `MANUAL`.
-   Keep original DOI/title values and their normalized matching fields
    separate.
-   Never assume that a matching author name proves identity.
-   Do not accept a client-supplied faculty ID as the submitter
    identity.
-   Do not store paper files.

## Enrichment design

Use Crossref and OpenAlex as external metadata retrieval/enrichment
sources, not as additional backend services.

A simple implementation is sufficient:

1.  Accept a DOI or search phrase from the authenticated faculty member.
2.  Query the relevant provider through a small, testable backend
    integration.
3.  Normalize provider responses into the existing `Publication` field
    vocabulary.
4.  Return candidate metadata for faculty review.
5.  Do not silently create a publication just because a provider
    returned a result.
6.  Let the faculty member confirm the candidate and submit missing
    details.
7.  Handle timeouts, no matches, malformed responses, and provider
    errors gracefully.

Keep provider-specific parsing separate from API serializers where that
improves testability, but do not create an elaborate plugin framework or
separate service.

Use configured contact information from the environment when required by
provider practices. Do not hardcode personal contact information.

## Duplicate checks

Use only the currently agreed basic matching behavior:

1.  Exact `normalized_doi` match first.
2.  If DOI is unavailable, exact `normalized_title` plus
    `publication_year` can be presented as a candidate for confirmation.
3.  Do not automatically merge uncertain matches.
4.  Preserve distinct preprint, conference, and journal versions.
5.  Check for an existing faculty association before creating one.
6.  If the association already exists, preserve its `approval_status`
    and `is_removed` state.

The full deduplication workflow is deferred. Do not add fuzzy matching,
automatic merging, duplicate-candidate tables, or background processing.

## Suggested API shape

Possible route family, subject to existing conventions:

-   `POST /api/v1/publications/enrichment/search/` --- retrieve metadata
    candidates.
-   `POST /api/v1/publications/manual-submit/` --- submit confirmed
    metadata and authors.
-   Existing repository lookup/detail endpoints from Module 4 should be
    reused.

Do not create a second copy of repository search solely for manual
submission.

## Backend implementation sequence

1.  Reuse Module 4 repository lookup and association services.
2.  Implement provider clients for Crossref/OpenAlex with predictable
    input/output and timeouts.
3.  Normalize provider responses to the existing publication schema.
4.  Add serializers that validate required fields and ordered authors.
5.  Implement the confirmation/submission transaction so the canonical
    publication and author associations are created consistently.
6.  Ensure the submitting faculty association is approved and other
    identified DDU faculty associations are pending.
7.  Handle existing canonical records by reusing them rather than
    creating duplicates.
8.  Add tests using mocked provider responses; tests must not depend on
    live external APIs.

## Module 5 acceptance criteria

-   Faculty can search for an existing publication before submitting.
-   Existing records are reused.
-   Crossref/OpenAlex enrichment returns candidates for review and does
    not silently create records.
-   Faculty can supply missing metadata.
-   Required year and other schema constraints are enforced.
-   Submitting faculty association is approved.
-   Other identified DDU faculty associations are pending.
-   Author order is preserved.
-   Duplicate association creation is prevented.
-   Existing approval/removal state is preserved.
-   Provider errors do not crash the application.
-   Tests use mocked external responses and cover success, no result,
    malformed result, and timeout/error cases.

------------------------------------------------------------------------

# Module 6 --- Publication discovery & faculty confirmation

**Status: Completed**

## Objective

Support publication discovery primarily through permitted Google Scholar
exports/imports or authorized providers, then create or reuse canonical
publications and independent faculty associations for confirmation.

This module is not permission to scrape Google Scholar without
authorization.

## Permitted input sources

-   Faculty-provided Google Scholar exports/imports.
-   Authorized providers or integrations.
-   OpenAlex and Crossref for secondary metadata retrieval/enrichment.

Do not bypass CAPTCHA, access controls, rate limits, or provider
restrictions. Do not build an unauthorized scraper.

## Discovery workflow

1.  Obtain a permitted publication dataset for a faculty member.
2.  Parse and validate the imported records.
3.  Normalize DOI/title using the existing normalization services.
4.  Look for an exact normalized DOI match.
5.  If DOI is absent, identify exact normalized title + year candidates
    for confirmation.
6.  Reuse a confirmed canonical publication or create one canonical
    record when appropriate.
7.  Preserve the author list and author order.
8.  Identify possible DDU faculty co-authors using available profile
    data.
9.  Create independent `PENDING` associations for identified DDU faculty
    members.
10. Let each faculty member confirm or reject their own association.

A Google Scholar profile match alone does not prove every listed
publication belongs to the faculty member. Publication-level matching
and faculty confirmation are required. A name match alone must never
make a publication publicly visible.

## State preservation is mandatory

When an import encounters an existing publication or association:

-   Do not reset `APPROVED` to `PENDING`.
-   Do not reset `REJECTED` to `PENDING`.
-   Do not change one faculty member's decision based on another faculty
    member's decision.
-   Do not change `is_removed = TRUE` to false.
-   Do not create a duplicate association.
-   Do not overwrite shared metadata blindly with incomplete provider
    data.

Only the faculty member may explicitly restore their own removed
association. Rediscovery must preserve the existing state.

## Import implementation approach

Keep the first version simple and synchronous unless a concrete measured
need justifies another approach.

1.  Define the accepted import format based on the actual permitted
    export/provider data available to the project.
2.  Parse records into a normalized internal representation.
3.  Validate required fields, especially publication year before
    creating a publication.
4.  Reuse existing normalization and repository lookup services.
5.  Process records in a transaction-safe manner.
6.  Record useful validation errors in the response so the user can
    correct the source data.
7.  Make repeated imports idempotent with respect to canonical records
    and faculty associations.
8.  Do not add ingestion-job, source-history, provenance, or
    duplicate-candidate tables.
9.  Do not introduce Celery, Redis, or a background worker for this
    initial module.

The schema's `source_url`, `paper_url`, and `metadata_source` must
retain their distinct meanings. `metadata_source` is a source label, not
a full provenance history.

## Suggested API shape

A possible route family is:

-   `POST /api/v1/discovery/import/` --- submit a permitted
    export/import payload.
-   `POST /api/v1/discovery/preview/` --- validate and preview records
    before applying them, if useful for the selected import format.

These are suggestions, not mandatory routes. Reuse publication and
association services from Module 4 and enrichment logic from Module 5.

## Module 6 acceptance criteria

-   Only permitted exports/imports or authorized provider access are
    used.
-   Records are parsed and validated safely.
-   DOI/title normalization is reused.
-   Existing canonical publications are reused when confidently matched.
-   Ambiguous title/year candidates require confirmation.
-   No fuzzy matching or automatic merging is introduced.
-   DDU faculty associations are independently created as pending when
    discovered.
-   Name matching alone does not make a publication visible.
-   Existing approval and removal state survives repeated imports.
-   Imports do not create duplicate faculty associations.
-   Import errors are reported clearly.
-   Tests cover repeated imports, existing states, removed associations,
    malformed records, and provider/input errors.

------------------------------------------------------------------------

# Module 7 --- Search, filtering & frontend integration

**Status: Completed**

## Objective

Make the core ResearchLens capabilities usable through a React interface
and provide practical repository/directory search and filtering.

This module integrates the APIs; it must not duplicate business rules in
the browser.

## Frontend areas

Build the interface around the actual backend capabilities:

1.  Public landing page and department/faculty directory.
2.  Public faculty profile page.
3.  Authentication screens.
4.  Faculty dashboard/profile editing.
5.  Faculty publication list with pending, approved, and rejected
    states.
6.  Association actions: approve, reject, remove, restore.
7.  Publication repository list and detail.
8.  Manual publication submission and metadata enrichment flow.
9.  Permitted discovery import/preview/confirmation flow, once Module 6
    is available.
10. Admin department and faculty management screens using Module 2 APIs.

Do not build all pages before the relevant API contracts exist.
Implement and test a vertical slice at a time.

## Search and filtering

The initial search should be practical and database-backed. Likely
search dimensions include:

-   Publication title.
-   Publication year or year range.
-   Venue name/type.
-   Department.
-   Faculty member/author.
-   DOI where appropriate.

Faculty directory filtering should include department and other fields
supported by the actual API. Do not introduce semantic search,
embeddings, vector search, `pg_trgm`, or fuzzy matching.

Use Django ORM queries and existing indexes. Add a database index only
when supported by a concrete query requirement and explicit schema
alignment.

Search results must respect visibility and authorization:

-   Public users see only public faculty and approved, non-removed
    faculty publication associations.
-   A faculty member can see their own pending/rejected associations in
    their authenticated dashboard.
-   Admin results remain within their permitted department/institution
    scope.
-   Never expose another faculty member's private association state to
    an unauthorized user.

## Frontend implementation approach

1.  Inspect existing Vite/Tailwind setup and current components before
    adding structure.
2.  Establish a small, consistent API client for the existing backend
    base URL.
3.  Keep access-token handling and authenticated requests consistent
    with the current JWT implementation. Do not invent a new
    authentication architecture.
4.  Build reusable layout/navigation only where it is actually shared.
5.  Implement one workflow end-to-end:
    -   load data,
    -   display loading/empty/error states,
    -   submit an action,
    -   handle validation errors,
    -   refresh the relevant data.
6.  Add route protection for user experience, but remember that backend
    authorization remains authoritative.
7.  Use role-aware navigation without treating hidden buttons as
    security controls.
8.  Keep forms aligned with backend serializer validation.
9.  Test important flows at the component/API integration level using
    the project's existing test setup. Do not add a large testing
    framework without approval.

## Module 7 acceptance criteria

-   Public users can browse departments, active faculty, public
    profiles, and public publication information.
-   Faculty can log in, view/update permitted profile fields, and manage
    their own associations.
-   Faculty can submit publications and use available
    enrichment/discovery workflows.
-   Admins can manage departments/faculty within their scope.
-   Search and filters return correct, permission-safe results.
-   Loading, empty, validation, and server-error states are handled.
-   UI role restrictions match backend permissions.
-   No deferred feature is introduced as part of frontend integration.

------------------------------------------------------------------------

## 3. Cross-module rules that must never be broken

### Canonical publication and independent associations

-   One publication row is shared by all co-authors.
-   Each DDU faculty member has an independent association.
-   One faculty member's approval, rejection, removal, or restoration
    never changes another faculty member's association.
-   External authors have null `faculty_id` and null `approval_status`.
-   Public visibility is exactly approved and not removed.

### Faculty and department security

-   Resolve the current user from the authenticated request.
-   Derive department-admin scope from the authenticated user's stored
    department.
-   Never trust client-provided role, faculty ownership, or department
    scope.
-   Faculty users have a null `User.department_id`; their department
    belongs to their profile.
-   Deactivate rather than delete departing faculty.

### Data integrity

-   Use Django models, validation, transactions, and migrations.
-   Preserve raw DOI/title separately from normalized values.
-   Do not create duplicate canonical publications or faculty
    associations when a confident existing match is found.
-   Do not automatically merge uncertain publication matches.
-   Do not delete orphaned central publications in the initial version.
-   Preserve association state during rediscovery.

### External sources

-   Google Scholar is the primary discovery source, through permitted
    exports/imports or authorized providers only.
-   Crossref and OpenAlex are secondary metadata enrichment sources.
-   Keep `source_url`, `paper_url`, and `metadata_source` distinct.
-   Treat external data as untrusted input; validate it before
    persistence.

------------------------------------------------------------------------

## 4. Standard module completion checklist

Before marking any module complete:

-   [ ] Requirements match `PROJECT_CONTEXT.md` and `DECISIONS.md`.
-   [ ] No conflict with the authoritative database schema or
    service-boundary rules.
-   [ ] Existing code was inspected; completed functionality was not
    recreated.
-   [ ] API contracts and authorization behavior are documented.
-   [ ] Validation and error handling are implemented.
-   [ ] Focused tests cover success, failure, ownership, and relevant
    edge cases.
-   [ ] No unauthorized schema/table/service/dependency was added.
-   [ ] `python manage.py check` passes in the backend container.
-   [ ] `python manage.py makemigrations --check --dry-run` passes.
-   [ ] `python manage.py migrate` completes successfully.
-   [ ] `python manage.py test` passes.
-   [ ] Frontend build/type/lint checks are run when frontend code
    changes, using scripts that actually exist in `package.json`.
-   [ ] `IMPLEMENTATION_STATUS.md` is updated with verified results
    only.
-   [ ] Remaining limitations and deferred work are recorded accurately.

Do not claim a module is complete merely because files or endpoints were
generated. Completion means the acceptance criteria are implemented and
verified.

------------------------------------------------------------------------

## 5. Explicitly out of scope unless separately approved

Do not add these to any module by assumption:

-   FastAPI or a separate NLP/AI service.
-   Redis, Celery, background workers, or extra containers.
-   `pgvector`, `pg_trgm`, embeddings, vector databases, or semantic
    search.
-   LLM question answering, topic clustering, or AI research analytics.
-   Citation counts, H-index, or citation history.
-   `PublicationChangeRequest`, `AuditLog`,
    source-record/provenance-history, ingestion-job,
    duplicate-candidate, or verification-history tables.
-   Unauthorized Google Scholar scraping, CAPTCHA bypass, or
    access-control evasion.
-   PDF/full-paper storage.
-   Fuzzy title matching or automatic publication merging.
-   Automatic restoration of faculty-removed associations.
-   Automatic deletion of orphaned publications.

Any proposed change to this list requires explicit discussion and
approval before implementation.

------------------------------------------------------------------------

## 6. Current handoff point

According to `IMPLEMENTATION_STATUS.md`:

-   Modules 1, 2, 3, 4, 5, 6, and 7 are complete.

All planned core modules (Modules 1--7) are implemented and verified within
the agreed five-table architecture. Any future work (such as deferred full
deduplication or analytics) should be scoped as a separate approved milestone.
