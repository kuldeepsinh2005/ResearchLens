# ResearchLens --- Development Cycle Implementation Plan

> **Historical Plan (earlier development cycle):** Captures the pre-LLM Q&A development cycle (faculty seeding through approval). Later Hybrid Search & LLM Q&A Steps 1–7 (`3bb1029`–`a3378e7`) are tracked in `IMPLEMENTATION_STATUS.md` and `DECISIONS.md`.

## Faculty Seeding, Researcher Identity, Publication Discovery, Deduplication, Author Identification and Approval

**Status:** Proposed implementation baseline\
**Project:** ResearchLens --- B.Tech Final Year Project\
**Stack:** React + Vite + Tailwind, Django + Django REST Framework,
PostgreSQL 16, FastAPI for selected NLP operations, Docker Compose.

**Cycle objective:** Complete the paper-related functionality in this
development cycle. LLM-based research question answering, conversational
research assistant and RAG are explicitly deferred to the next
development cycle.

------------------------------------------------------------------------

# 1. Purpose and expected outcome

This plan defines the scope, architecture, workflows, business rules,
implementation sequence and acceptance criteria for the next
ResearchLens development cycle.

At completion, ResearchLens should:

1.  Seed the initial DDU faculty directory from reviewed public
    institutional information.
2.  Maintain external researcher identifiers for faculty.
3.  Discover historical and newly published research using scholarly
    metadata providers.
4.  Identify registered DDU faculty among publication authors.
5.  Detect duplicate publication records and resolve them safely.
6.  Maintain one canonical publication shared by multiple faculty
    members.
7.  Maintain independent faculty-publication associations and approval
    states.
8.  Initiate discovery when a department admin creates a new faculty
    account.
9.  Support historical/legacy publication discovery for newly onboarded
    faculty.
10. Work for current and future departments without department-specific
    discovery code.
11. Use FastAPI for bounded NLP assistance without transferring
    canonical data ownership from Django.

This is a publication discovery, identity, data-quality and
publication-management cycle---not an LLM research assistant cycle.

# 2. Existing system baseline and constraints

Antigravity must inspect the current repository and project
documentation before changing code. This plan does not authorize
rewriting working modules.

## 2.1 Current baseline

-   Frontend: React, JavaScript, Vite and Tailwind.
-   Core backend: Django and Django REST Framework (DRF).
-   Database: PostgreSQL 16.
-   Containers: existing Docker Compose setup.
-   Authentication: existing custom User model, roles and permissions.
-   Existing features: My Publications, Manual Submit & Enrich, Link
    Existing Publication, Discovery Import and Profile Settings.
-   Canonical schema baseline: five core tables:
    -   `departments`
    -   `users`
    -   `faculty_profiles`
    -   `publications`
    -   `publication_authors`

The five-table architecture remains the baseline. Any proposed new
table, field, index or migration must be justified and approved before
implementation.

## 2.2 Business rules to preserve

-   Django is the sole owner of canonical schema, migrations and
    business rules.
-   Faculty users get their department through `FacultyProfile`;
    `User.department_id` remains null for faculty.
-   Department admins use `User.department_id`.
-   One canonical publication may be associated with multiple faculty
    members.
-   Each faculty member has an independent publication association and
    independent approval/removal state.
-   One faculty member's approval must never approve another faculty
    member's association.
-   A faculty-removed association must not be automatically restored by
    discovery or re-import.
-   Repeated discovery/import must not reset existing association
    states.
-   A publication with no currently visible/active faculty associations
    remains in the canonical repository. Do not implement automatic
    orphan cleanup.
-   Exact normalized DOI is the strongest existing canonical reuse key.
-   Title/year and fuzzy matches must not cause unsafe silent merges.
-   Store publication metadata and external links, not full paper files.
-   Do not use Google Scholar CAPTCHA bypass, authentication
    circumvention or prohibited scraping.
-   Do not introduce Redis, Celery, background workers, pgvector,
    audit/history tables, notification tables or other
    infrastructure/schema additions without approval.

## 2.3 Explicitly deferred

-   LLM-based research question answering.
-   Conversational research assistant.
-   RAG over papers or full-text documents.
-   LLM-based publication Q&A.
-   Advanced semantic research assistant.

FastAPI may still provide bounded NLP capabilities such as author-name
similarity assistance and research-topic extraction.

# 3. Architecture and component responsibilities

## 3.1 React frontend

Responsible for faculty directory/profile screens, researcher identifier
management, discovery initiation and candidate review, publication
submission/editing, duplicate comparison, My Publications, pending
co-author associations, approval/rejection/removal/restoration, and
publication details.

The frontend is not an authorization boundary. Django remains
authoritative.

## 3.2 Django + Django REST Framework

Django is the core backend and canonical business-logic owner.

Responsibilities:

-   Authentication and RBAC.
-   Department and faculty administration.
-   Faculty onboarding.
-   Canonical publication creation and updates.
-   OpenAlex/Crossref provider orchestration.
-   Google Scholar export import.
-   Publication normalization and deduplication decisions.
-   Author-to-faculty matching orchestration.
-   Association creation and state transitions.
-   Approval, rejection, removal and restoration.
-   Discovery initiation, retry and failure handling.
-   Validation, transactions and idempotency.

DRF is the REST API layer within Django, not a separate backend service.

## 3.3 FastAPI NLP service

FastAPI is a separate service for selected NLP computations.

Initial responsibilities:

-   Author-name similarity assistance.
-   Optional author disambiguation signals using supplied context.
-   Research-topic extraction from available titles/abstracts.

FastAPI must not own/migrate the canonical schema, independently write
canonical publications, approve associations, or make final
authorization/identity decisions.

Django calls FastAPI over HTTP, validates the returned information and
makes the final business decision. FastAPI failure must not break
ordinary CRUD, DOI matching or deterministic matching.

## 3.4 PostgreSQL

PostgreSQL remains the canonical data store owned by Django. Do not add
tables merely to represent a proposed workflow. First inspect whether
current models/fields support it. If not, document the gap and request
approval.

## 3.5 External providers

-   **OpenAlex:** primary automated discovery provider and
    researcher/work metadata.
-   **Crossref:** DOI lookup, metadata enrichment and supplementary work
    search.
-   **Google Scholar:** permitted faculty-provided BibTeX or structured
    JSON imports; no CAPTCHA bypass or prohibited automated scraping.
-   **Official DDU website:** initial public professional faculty
    information for the seed utility.

Provider adapters must isolate provider-specific response formats from
the rest of the application.

------------------------------------------------------------------------

# 4. Phase 0 --- Repository and existing workflow audit

## Objective

Understand current behaviour and identify reusable code before
implementation.

## Tasks

1.  Read current project instructions and architecture documents.
2.  Inspect the five canonical models and migrations.
3.  Inspect UserManager, faculty onboarding and permissions.
4.  Trace Manual Submit & Enrich end to end.
5.  Trace Link Existing Publication end to end.
6.  Trace Discovery Import end to end.
7.  Inspect publication/association services, serializers, views and
    tests.
8.  Inspect author representation, author ordering and author-position
    behaviour.
9.  Inspect existing Scholar ID, ORCID and other identifier fields.
10. Inspect existing OpenAlex/Crossref integration.
11. Inspect duplicate detection and state-preservation behaviour.
12. Record reusable code, gaps and risks.

## Deliverable

An audit report listing existing APIs, models, constraints, services,
association transitions, tests, missing functionality and the smallest
recommended changes.

## Acceptance criteria

-   No code changes during the initial audit.
-   Current behaviour is traced, not guessed.
-   Existing working Link Existing Publication behaviour is understood
    and protected.
-   No feature is called missing or complete without evidence.

------------------------------------------------------------------------

# 5. Phase 1 --- Initial DDU faculty scraper

## Objective

Collect initial DDU faculty information as a one-time/semi-repeatable
administrative utility. It is not part of normal faculty onboarding.

## Technology

-   Python.
-   Requests.
-   BeautifulSoup4.
-   Python CSV/JSON utilities.
-   Playwright only if JavaScript rendering is necessary and ordinary
    HTTP extraction is insufficient.

## Fields to collect when publicly available

-   Full name.
-   Designation.
-   Department.
-   Official institutional email.
-   Official faculty profile URL.
-   Google Scholar profile URL/ID.
-   ORCID URL/ID.
-   Source page URL.

Missing fields remain empty/null and are reported. Do not invent data or
collect unrelated personal information.

## Tasks

### 1.1 Inspect official sources

-   Identify current official DDU faculty directory pages.
-   Identify department pages and individual profiles.
-   Check pagination and linked profiles.
-   Inspect actual HTML before writing selectors.
-   Check access rules and robots policy.
-   Prefer current official pages; use older pages only for
    cross-checking.
-   Record source URLs.

### 1.2 Implement extraction

-   Fetch pages with timeouts and a descriptive user agent.
-   Use reasonable request rates.
-   Handle failed pages and malformed records.
-   Extract only fields actually present.
-   Keep extraction separate from normalization and export.

### 1.3 Normalize and validate

-   Normalize whitespace and email casing.
-   Normalize URLs and department labels.
-   Normalize designation labels without changing their meaning.
-   Detect duplicate emails and repeated profile URLs.
-   Flag similar names for review; never merge people solely on name
    similarity.
-   Report missing email, designation, department or research
    identifiers.

### 1.4 Export review files

Generate:

-   `faculty_seed.json`
-   `faculty_seed.csv`
-   `faculty_seed_report.json`

Include extraction date and source URL where practical.

## Suggested location

``` text
scripts/
  faculty_scraper/
    scraper.py
    extractors.py
    normalizers.py
    validators.py
    exporters.py
    README.md
```

This is a suggested layout, not a reason to restructure unrelated code.

## Acceptance criteria

-   Target faculty records are extracted from official pages.
-   Records retain source references.
-   Missing/conflicting fields are reported.
-   Scraper does not modify the database.
-   Re-running it does not mutate application data.

------------------------------------------------------------------------

# 6. Phase 2 --- Initial faculty database seeding

## Objective

Import the reviewed faculty dataset into existing Django models and
create initial faculty user accounts.

## Tasks

1.  Inspect the custom User model, UserManager and FacultyProfile
    creation flow.
2.  Reuse existing account/profile validation.
3.  Implement a Django management command accepting the reviewed seed
    file.
4.  Validate department existence and required fields.
5.  Normalize official emails.
6.  Check existing users and faculty profiles.
7.  Create faculty users and corresponding profiles consistently.
8.  Preserve role and department rules.
9.  Report created, existing, skipped, invalid and failed records.
10. Use transactions so a partial user/profile pair is not left
    inconsistent.

Example:

``` bash
docker compose exec backend python manage.py import_faculty faculty_seed.json
```

## Initial password decision

The project owner selected `1234567890` as the temporary initial
password for initially seeded faculty accounts.

Requirements:

-   Use Django's existing password hashing.
-   Never store plaintext.
-   Never print the password in logs/reports.
-   Never overwrite an existing account password on re-import.
-   Do not expose the application publicly while all seeded accounts
    share this predictable password.
-   Secure password reset/account activation remains a prerequisite
    before public deployment.

## Idempotency

Repeated import must not create duplicate users/profiles, change
existing passwords, or unexpectedly overwrite profile data, roles or
department assignments.

## Acceptance criteria

-   Approved faculty are imported correctly.
-   Each has one corresponding user and profile.
-   Department relationships are correct.
-   Existing accounts are preserved.
-   Repeat imports are safe and accurately reported.

------------------------------------------------------------------------

# 7. Phase 3 --- Researcher identity management

## Objective

Associate faculty profiles with verified external researcher identities.

## Identifiers

Support where available:

-   OpenAlex Author ID.
-   ORCID iD.
-   Google Scholar profile ID.

Identifiers are optional.

## Tasks

1.  Inspect FacultyProfile before proposing schema changes.
2.  Reuse existing fields where possible.
3.  Allow faculty or authorized department admins to manage permitted
    identifiers.
4.  Validate and normalize identifier formats.
5.  Retrieve external profile metadata where supported.
6.  Compare external profile name/affiliation with the registered
    faculty identity.
7.  Present uncertain matches for confirmation.
8.  Do not assume a user-supplied identifier is correct.
9.  Keep discovery usable when identifiers are missing.

Distinguish: identifier supplied, format valid, external profile found,
identity reviewed/verified.

## Acceptance criteria

-   Identifiers can be stored and validated.
-   Invalid identifiers are flagged.
-   Existing faculty information is preserved.
-   Discovery uses verified identifiers.
-   Missing identifiers do not break manual submission/import.

------------------------------------------------------------------------

# 8. Phase 4 --- Provider integration and automatic publication discovery

## Objective

Build a reusable discovery engine accepting a faculty identity and
returning publication candidates.

## 8.1 OpenAlex adapter

Use OpenAlex as the first automated discovery provider.

Implement:

-   Retrieve an author using a verified OpenAlex ID.
-   Retrieve works for that author.
-   Handle pagination.
-   Normalize work metadata.
-   Respect rate limits and API requirements.
-   Handle errors, timeouts and empty results.

Documentation: https://docs.openalex.org/

A search result must not automatically be trusted as the correct
researcher identity. Ambiguous researcher resolution requires review.

## 8.2 Crossref adapter

Use Crossref for DOI metadata lookup, enrichment, and supplementary
search where useful.

Documentation:
https://www.crossref.org/documentation/retrieve-metadata/rest-api/

Crossref metadata does not prove that a particular faculty member
authored a work.

## 8.3 Google Scholar import adapter

Support faculty-provided BibTeX and supported structured JSON imports.
Normalize both into the common internal publication format.

Do not implement CAPTCHA bypass, login/session circumvention or
prohibited automated scraping. Do not claim Google Scholar has a
supported general-purpose public API.

## 8.4 Common provider format

Normalize provider records into a common candidate structure using
fields supported by the existing publication model:

-   Title.
-   Publication year.
-   DOI and normalized DOI.
-   Venue.
-   Venue type.
-   Ordered author list.
-   Source URL.
-   Metadata source.
-   Available external identifiers.

Do not silently discard useful source information. Do not add
provenance/history tables without approval.

## 8.5 Discovery workflow

1.  Faculty clicks Discover Publications, or onboarding initiates
    discovery.
2.  Django retrieves the faculty profile and verified identifiers.
3.  Django calls provider adapters.
4.  Results are normalized.
5.  Results are checked against canonical publications.
6.  Author identity is evaluated.
7.  Candidates are classified.
8.  Faculty reviews candidates before import.
9.  Faculty selects candidates.
10. Django creates/reuses canonical publications and invokes the unified
    association workflow.

## 8.6 Candidate classifications

-   New candidate.
-   Existing canonical publication.
-   Potential duplicate.
-   Ambiguous author identity.
-   Incomplete metadata.
-   Unmatched/uncertain candidate.

Classification is not approval.

## 8.7 Failures and retries

Handle provider timeout, rate limiting, outage, invalid identifiers,
empty results, pagination errors, partial metadata and duplicate
provider results.

Provider failure must not break faculty accounts or ordinary application
functionality. Discovery must be retryable and idempotent.

Do not add a background-job platform solely for the first
implementation. Start with the existing Django service/request
architecture and user-triggered retry. If execution time requires a
durable job system, propose the smallest design separately for approval.

## Acceptance criteria

-   Faculty can initiate discovery.
-   OpenAlex results are normalized and reviewable.
-   Crossref DOI enrichment works.
-   Scholar exports are accepted through permitted import paths.
-   Provider failures are handled gracefully.
-   Repeated discovery is idempotent.
-   Faculty reviews candidates before import.

------------------------------------------------------------------------

# 9. Phase 5 --- Author identification and faculty matching

## Objective

Identify registered ResearchLens faculty among publication authors using
one shared service across all ingestion paths.

## 9.1 Name normalization

Normalize case, whitespace, punctuation, surname-first formatting and
common formatting variations. Preserve meaningful initials; do not
assume an initial uniquely identifies a person.

Example:

``` text
Brijesh S. Bhatt
Bhatt, Brijesh S.
Brijesh Bhatt
```

These are potential variations, not conclusive proof of identity.

## 9.2 Evidence hierarchy

1.  Verified ORCID or another strong external author identifier.
2.  Verified OpenAlex author identity.
3.  Exact normalized full-name match.
4.  Explicitly reviewed/approved aliases.
5.  Additional contextual evidence such as affiliation and co-author
    context.
6.  NLP similarity assistance for uncertain candidates.

Do not use login email as a publication-author identifier.

## 9.3 Outcomes

Return a structured outcome:

-   `CONFIDENT_MATCH`
-   `AMBIGUOUS_MATCH`
-   `NO_MATCH`

Include reason/evidence information for the UI.

Only confident matches may be used to propose association creation
automatically. Ambiguous matches require review. Unmatched authors
remain external authors.

## 9.4 Shared service

Manual Submit & Enrich, Link Existing Publication, Discovery Import and
automatic discovery must use the same author-identification/association
orchestration where applicable. Do not duplicate matching logic in
views.

## Acceptance criteria

-   Exact and common formatted-name variants are handled.
-   Similar but different names are not silently conflated.
-   Ambiguous matches require review.
-   Unregistered authors remain in the author list.
-   Matching works across departments.

------------------------------------------------------------------------

# 10. Phase 6 --- Publication deduplication and safe automatic merging

## Objective

Prevent duplicate canonical publications while avoiding incorrect
merges.

Deduplication applies across Manual Submit, Discovery Import, OpenAlex,
Crossref and permitted Scholar imports.

## 10.1 Matching tiers

### Tier 1 --- Exact normalized DOI

If records have the same valid normalized DOI:

-   Reuse the canonical publication.
-   Enrich missing metadata only when safe.
-   Do not blindly overwrite better/verified metadata.
-   Do not create a second canonical record.

The existing normalized DOI uniqueness constraint remains authoritative.

### Tier 2 --- Strong bibliographic match

Compare exact normalized title, compatible publication year, compatible
author list and venue where available.

Automatic canonical reuse is allowed only when evidence is unambiguous
and no conflict exists.

### Tier 3 --- Fuzzy title candidate

Use title similarity to find possible duplicates. Similarity alone must
never trigger an irreversible merge.

Compare normalized title, year, author overlap/order, DOI
presence/conflict, venue and source links.

### Tier 4 --- Conflict or insufficient evidence

Do not merge automatically. Present a comparison for human review.

## 10.2 Automatic merge policy

Automate high-confidence duplicate detection and safe canonical reuse.
Automatic merge/reuse requires sufficient evidence and no conflicting
DOI or materially incompatible bibliographic information.

Fuzzy similarity alone is never sufficient for an irreversible merge.

Uncertain cases become review candidates.

## 10.3 Review UI

Show both records' titles, years, DOIs, ordered authors, venues, source
URLs, metadata sources and faculty associations/states.

An authorized user must explicitly confirm ambiguous merges or choose to
keep records separate.

## 10.4 Merge integrity

When two records are confirmed as the same work:

-   Select one canonical record.
-   Preserve valid metadata.
-   Resolve author-order differences deliberately.
-   Consolidate faculty associations without duplicates.
-   Preserve every association's approval/rejection/removal state.
-   Never restore a removed association.
-   Never change one faculty member's state because another faculty
    member approved.
-   Preserve the orphan-retention rule.
-   Do not discard a record until all required relationships and
    metadata are reconciled.

If the current schema cannot safely support merge/review behaviour, stop
and document the gap for approval rather than adding tables
unilaterally.

## Acceptance criteria

-   Exact DOI duplicates reuse the canonical publication.
-   Strong matches follow documented deterministic rules.
-   Fuzzy candidates are detected and reviewed safely.
-   Conflicting DOI records are never automatically merged.
-   Confirmed merges preserve associations and states.
-   Repeated imports do not create duplicates.

------------------------------------------------------------------------

# 11. Phase 7 --- Unified publication submission and association workflow

## Objective

Ensure all ingestion paths behave consistently:

-   Manual Submit & Enrich.
-   Link Existing Publication.
-   Discovery Import.
-   OpenAlex discovery.
-   Crossref enrichment.
-   Google Scholar BibTeX/JSON import.

## Unified sequence

1.  Validate incoming metadata.
2.  Normalize publication fields.
3.  Check exact normalized DOI.
4.  Evaluate strong/fuzzy duplicate candidates.
5.  Reuse or create canonical publication according to policy.
6.  Normalize ordered authors.
7.  Identify registered faculty authors.
8.  Create or reuse independent faculty associations.
9.  Preserve existing association states.
10. Return a clear result.

The existing working Link Existing Publication behaviour must be
inspected and preserved.

## Co-author example

Brijesh imports a publication authored by Brijesh Bhatt, Jatayu Baxi and
an external researcher.

Expected:

-   One canonical publication.
-   Brijesh's association.
-   Jatayu's separate association, pending his own confirmation.
-   External researcher remains an author without a faculty association.

If an association exists, do not duplicate it or reset its state. If
faculty previously removed it, discovery must preserve the removal.

## Acceptance criteria

All ingestion paths converge on consistent canonical publication and
association behaviour. Tests prove that importing the same paper through
two sources does not create duplicate publications or associations.

------------------------------------------------------------------------

# 12. Phase 8 --- Independent co-author approval and notifications

## Objective

Make co-author association confirmation reliable and visible to each
faculty member.

## Required behaviour

-   A registered co-author receives their own pending association.
-   It is visible in their ResearchLens account.
-   They can approve/reject only their own association.
-   One faculty member's approval never approves another's.
-   Importer's approval does not approve co-authors.
-   Re-import preserves approved/rejected/removed states.
-   Removed associations remain removed until the owning faculty member
    restores them.

## Notifications

At minimum, implement an in-application pending-request experience using
existing data/APIs.

Email notification may be implemented only if reliable email
configuration exists or is separately included after inspection. Do not
claim an email was sent unless it was actually sent.

Do not add a notification table/platform without approval. First
determine whether the existing association model supports the pending
state and UI.

## Acceptance criteria

-   Pending associations appear in the correct faculty account.
-   Each faculty member can act only on their own association.
-   Approval/rejection is independent.
-   Re-import preserves states.
-   Notification claims match actual behaviour.

------------------------------------------------------------------------

# 13. Phase 9 --- Legacy publication discovery

## Objective

Discover historical publications when a faculty member newly joins
ResearchLens.

## Workflow

1.  Department admin creates the faculty account/profile.
2.  Available verified researcher identifiers are collected.
3.  Discovery is initiated.
4.  Historical works are retrieved from supported providers.
5.  Candidates are compared with the canonical repository.
6.  Existing canonical works are reused where appropriate.
7.  Faculty reviews candidates.
8.  Faculty imports confirmed publications.
9.  Registered co-authors are identified.
10. Independent co-author associations are created.

Distinguish clearly between a publication discovered externally, a
publication imported into the repository, and a faculty association
confirmed by its owner.

Do not introduce `LEGACY_IMPORTED` or new workflow tables unless
explicitly approved.

## Acceptance criteria

-   Newly onboarded faculty can discover historical works.
-   Existing canonical publications are reused.
-   Faculty can reject incorrect candidates.
-   Faculty can add missing publications through existing
    submission/import.
-   Co-author associations follow independent approval rules.

------------------------------------------------------------------------

# 14. Phase 10 --- Onboarding trigger and discovery retry

## Objective

Connect faculty onboarding to discovery without coupling account
creation to external provider availability.

## Workflow

1.  Department admin submits faculty account form.
2.  Django validates and creates user/profile.
3.  Account transaction completes.
4.  Discovery is initiated after successful creation.
5.  Discovery uses verified identifiers.
6.  Candidate results become available for faculty review.
7.  If discovery fails, account remains valid.
8.  Faculty/admin can retry.

## Reliability

-   Do not perform slow external API calls inside the account-creation
    transaction.
-   Provider failure must not roll back a valid faculty account.
-   Retry must not duplicate publications or associations.
-   Do not add Redis/Celery solely for this first version.
-   If a durable background-job mechanism is required, document and seek
    approval.

The trigger must accept a faculty identity, not a hardcoded department
name.

## Acceptance criteria

-   New faculty creation initiates discovery.
-   Account creation succeeds if discovery fails.
-   Retry is available.
-   Repeated triggers are idempotent.
-   Same workflow works across departments.

------------------------------------------------------------------------

# 15. Phase 11 --- FastAPI NLP assistance

## Objective

Implement bounded NLP capabilities. LLM research Q&A is deferred.

## Proposed endpoints

``` text
GET  /health/
POST /nlp/author-match/
POST /nlp/extract-topics/
```

Inspect existing conventions before finalizing endpoint names.

## Author matching assistance

Input may include publication author names, candidate faculty names and
available contextual evidence.

Output may include candidate faculty identifier, similarity score,
supporting signals and ambiguity indication.

Django decides whether the match is confident or requires review.

Start with deterministic methods and lightweight local techniques.
Evaluate whether sentence-transformers materially improves matching
before adding model dependencies.

## Research-topic extraction

Where permitted abstracts are available, extract candidate topic terms,
normalize/deduplicate them and return results to Django.

Do not scrape full papers or assume abstracts are always available.
Store results only if the existing schema supports it or after explicit
schema approval.

## Failure isolation

-   FastAPI is independently health-checkable.
-   Django handles timeouts/service errors.
-   Deterministic matching remains available without FastAPI.
-   FastAPI performs no canonical database writes or approval actions.

## Acceptance criteria

-   FastAPI runs in existing Docker Compose.
-   Django can call its endpoints.
-   Django validates NLP results.
-   FastAPI outages do not break core workflows.
-   Local inference is possible without mandatory paid cloud APIs.

------------------------------------------------------------------------

# 16. Phase 12 --- Publication details and metadata quality

## Objective

Provide a trustworthy publication detail experience.

Display available fields:

-   Title.
-   Ordered authors.
-   Publication year.
-   Venue and venue type.
-   DOI.
-   Source URL.
-   Metadata source.
-   Associated DDU faculty.
-   Individual association status where the viewer is authorized to see
    it.

## Enrichment rules

-   Prefer verified and more complete metadata.
-   Do not replace good metadata with empty provider values.
-   Do not silently overwrite manually corrected information.
-   Preserve DOI normalization and uniqueness.
-   Keep external links as links; do not store full papers.
-   Make incomplete metadata visible for correction.

## Acceptance criteria

-   Details are consistent across ingestion sources.
-   Author order is preserved.
-   Enrichment does not erase valid fields.
-   Private association states are not leaked.

------------------------------------------------------------------------

# 17. Cross-cutting data integrity and security

These rules apply to every phase.

## Database integrity

-   Django owns schema changes.
-   Preserve the five-table baseline unless a justified change is
    approved.
-   Use transactions for related publication/association writes.
-   Preserve normalized DOI uniqueness.
-   Use existing case-insensitive email uniqueness.
-   Do not bypass model validation or permissions.

## Idempotency

Repeated operations must not create duplicate publications/associations,
reset approval states, restore removed associations, change existing
passwords during seed re-import, or overwrite verified metadata with
empty values.

## Permissions

-   Department admins manage faculty within their authorized department.
-   Faculty manage only permitted profile data and their own
    associations.
-   Faculty cannot approve/reject another faculty member's association.
-   Super-admin actions follow existing permissions.
-   Backend permission checks are authoritative.

## External provider safety

-   Use supported APIs and permitted exports.
-   Respect rate limits and terms.
-   Set timeouts.
-   Validate external responses.
-   Treat external metadata as untrusted input.
-   Do not execute or trust instructions embedded in imported metadata.
-   Do not implement CAPTCHA bypass/access-control circumvention.

## Temporary initial password

`1234567890` is a temporary controlled-testing decision only.

-   Hash with Django's password hasher.
-   Do not log/export it.
-   Do not reset existing users on re-import.
-   Keep the application restricted.
-   Secure password reset/account activation is required before public
    deployment.

------------------------------------------------------------------------

# 18. Testing and validation strategy

Each phase requires targeted and regression tests.

## Faculty scraper/seeding

-   Multiple faculty pages.
-   Missing fields.
-   Duplicate emails.
-   Similar names.
-   Invalid URLs.
-   Existing accounts.
-   Repeat import.
-   Partial failure.
-   Department mismatch.

## Researcher identity

-   Valid/invalid ORCID.
-   Valid/invalid OpenAlex ID.
-   Scholar ID formats.
-   Unverified identity.
-   Missing identifiers.
-   External profile mismatch.

## Discovery

-   Valid author ID.
-   No works.
-   Provider timeout.
-   Rate limiting.
-   Pagination.
-   Partial metadata.
-   Multiple providers returning one paper.
-   Repeated discovery.

## Author identification

-   Exact full name.
-   Initials.
-   Surname-first format.
-   Punctuation differences.
-   Similar but different names.
-   Ambiguous initials.
-   External author without faculty profile.
-   Verified identifier match.

## Deduplication

-   Exact normalized DOI.
-   DOI normalization.
-   Exact title/year/author match.
-   Fuzzy title candidate.
-   Conflicting DOI.
-   Same title but different year/authors.
-   Confirmed manual merge.
-   Association consolidation.
-   No duplicate associations.
-   State preservation after merge.

## Association/approval

-   Two registered faculty co-authors.
-   One faculty and one external author.
-   Independent approval.
-   Independent rejection.
-   Faculty removal/restoration.
-   Re-import after approval/rejection/removal.
-   One faculty cannot act on another's association.

## End-to-end integration

1.  Create a faculty account.
2.  Trigger discovery.
3.  Retrieve external works.
4.  Identify faculty authors.
5.  Review candidates.
6.  Detect/reuse canonical publications.
7.  Import publication.
8.  Create independent associations.
9.  Display pending request to the other faculty member.
10. Approve/reject independently.
11. Repeat discovery and verify no duplicates/state resets.

## Validation commands

Run commands using the existing project setup:

``` bash
docker compose exec backend python manage.py check
docker compose exec backend python manage.py makemigrations --check --dry-run
docker compose exec backend python manage.py test
docker compose build
```

Also run the frontend build and configured lint/type checks.

Never report tests as passed unless actually executed and results
recorded.

------------------------------------------------------------------------

# 19. Implementation sequence and dependencies

  Phase   Deliverable                                 Dependency
  ------- ------------------------------------------- ---------------------
  0       Existing implementation audit               None
  1       Faculty scraper and reviewed seed files     0
  2       Idempotent faculty seeding command          1
  3       Researcher identity management              0
  4       OpenAlex/Crossref/Scholar import adapters   0, 3
  5       Shared author identification                0, 3
  6       Deduplication and safe merge workflow       4, 5
  7       Unified publication association workflow    5, 6
  8       Independent approval and pending requests   7
  9       Legacy publication discovery                3--8
  10      Onboarding trigger and retry                4, 9
  11      FastAPI NLP assistance                      5
  12      Publication details and metadata quality    4--8
  13      End-to-end/regression acceptance            All required phases

Parallel work is allowed only after dependencies and interfaces are
established. Do not implement dependent phases against guessed APIs or
unfinished models.

------------------------------------------------------------------------

# 20. Antigravity implementation rules

1.  Read this plan and existing project instructions before
    implementation.
2.  Inspect current code before proposing changes.
3.  Do not assume a feature is absent because it is not obvious in the
    UI.
4.  Reuse working services, serializers, permissions and frontend
    components.
5.  Preserve the five-table architecture unless a schema change is
    justified and approved.
6.  Do not rewrite completed modules without demonstrated need.
7.  Do not introduce services, tables, queues or dependencies without
    approval.
8.  Implement one phase or tightly scoped subtask at a time.
9.  Add tests for every new business rule.
10. Run regression tests after changes.
11. Report changed files, migrations, tests executed and known
    limitations.
12. Update implementation status documentation after each completed
    phase.
13. Do not commit or push unless explicitly instructed.
14. If implementation conflicts with an established business rule, stop
    and report it.
15. If the current schema cannot safely support a requirement, document
    the gap and request approval.

------------------------------------------------------------------------

# 21. Definition of done

This cycle is complete when:

-   Initial DDU faculty data is extracted, reviewed and seeded.
-   Department admins can onboard faculty through the application.
-   New faculty onboarding can initiate reusable discovery.
-   Faculty can discover historical publications from supported
    providers.
-   OpenAlex and Crossref integrations work reliably.
-   Google Scholar exports are supported through permitted formats.
-   Author identification works across all publication ingestion paths.
-   Duplicate publications are detected and safely resolved.
-   High-confidence duplicate reuse/merging is implemented with
    integrity safeguards.
-   Ambiguous duplicate candidates can be reviewed.
-   Manual Submit, Link Existing Publication and discovery use
    consistent association rules.
-   Each registered co-author has an independent association and
    approval decision.
-   Pending requests appear to the correct faculty member.
-   Re-imports preserve existing association states.
-   Legacy publication discovery works for new faculty.
-   FastAPI provides bounded NLP assistance without owning canonical
    data.
-   The same discovery engine works for future departments.
-   End-to-end and regression tests pass.
-   Documentation reflects actual implemented behaviour.

**Final outcome:** ResearchLens becomes a reusable institutional
research publication discovery and management platform. LLM-based
research question answering and the conversational research assistant
remain the focus of the next development cycle.
