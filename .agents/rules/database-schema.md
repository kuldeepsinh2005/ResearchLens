# ResearchLens — Database Schema v2.1

**Status:** Agreed logical schema for the initial implementation  
**Database:** PostgreSQL 16  
**Schema owner:** Django migrations  
**Core tables:** Exactly five — `departments`, `users`, `faculty_profiles`, `publications`, `publication_authors`

This schema reflects the agreed initial scope. It intentionally excludes additional workflow, audit, ingestion-history, and AI tables.

## 1. Design principles

- ResearchLens is a centralized research-publication repository for DDU faculty.
- Store publication metadata and external links only. Do not store PDFs or full papers.
- One canonical `Publication` record is shared by all co-authors.
- Each DDU faculty member has an independent `PublicationAuthor` association.
- Faculty approval, rejection, removal, and restoration affect only that faculty member's association.
- Build core repository functionality first. Keep the initial implementation simple and testable.

## 2. Entity relationship

```mermaid
erDiagram
    DEPARTMENTS ||--o{ USERS : "department admin scope"
    DEPARTMENTS ||--o{ FACULTY_PROFILES : "contains"
    USERS ||--o| FACULTY_PROFILES : "owns"
    USERS ||--o{ PUBLICATIONS : "last updated by"
    PUBLICATIONS ||--o{ PUBLICATION_AUTHORS : "has authors"
    FACULTY_PROFILES o|--o{ PUBLICATION_AUTHORS : "DDU faculty association"
```

## 3. Tables

### 3.1 `departments`

| Field | Type | Constraints / notes |
|---|---|---|
| `id` | UUID | Primary key |
| `code` | VARCHAR(16) | Unique, not null |
| `name` | VARCHAR(150) | Not null |
| `is_active` | BOOLEAN | Not null, default true |
| `created_at` | TIMESTAMPTZ | Not null |
| `updated_at` | TIMESTAMPTZ | Not null |

### 3.2 `users`

Use Django's authentication conventions and password hashing. Never store plaintext passwords.

| Field | Type | Constraints / notes |
|---|---|---|
| `id` | UUID | Primary key |
| `department_id` | UUID | Nullable FK to `departments`; scope for `DEPT_ADMIN` |
| `email` | VARCHAR(254) | Not null; unique case-insensitively |
| `password` | VARCHAR(128) | Django-compatible password hash |
| `role` | VARCHAR(20) | `FACULTY`, `DEPT_ADMIN`, `SUPER_ADMIN` |
| `is_active` | BOOLEAN | Not null, default true |
| `created_at` | TIMESTAMPTZ | Not null |
| `updated_at` | TIMESTAMPTZ | Not null |

Role rules:
- `FACULTY`: `department_id` is NULL. Their department is stored on `faculty_profiles`.
- `DEPT_ADMIN`: `department_id` is required and scopes them to that department.
- `SUPER_ADMIN`: `department_id` may be NULL.
- Public visitors are unauthenticated read-only users, not a stored role.

### 3.3 `faculty_profiles`

| Field | Type | Constraints / notes |
|---|---|---|
| `id` | UUID | Primary key |
| `user_id` | UUID | Unique, not-null FK to `users` |
| `department_id` | UUID | Not-null FK to `departments` |
| `full_name` | VARCHAR(200) | Not null |
| `designation` | VARCHAR(120) | Not null; admin-controlled |
| `qualifications` | VARCHAR(250) | Nullable |
| `research_interests` | TEXT | Nullable |
| `institutional_email` | VARCHAR(254) | Nullable; never guess |
| `official_profile_url` | VARCHAR(500) | Nullable |
| `scholar_profile_url` | VARCHAR(500) | Nullable |
| `scholar_id` | VARCHAR(100) | Nullable |
| `orcid` | VARCHAR(100) | Nullable |
| `is_active` | BOOLEAN | Not null, default true |
| `created_at` | TIMESTAMPTZ | Not null |
| `updated_at` | TIMESTAMPTZ | Not null |

Rules:
- A faculty profile belongs to exactly one user and one department.
- Faculty may update permitted personal fields, initially `qualifications` and `research_interests`.
- Department/super admins control designation, department assignment, and activation.
- Deactivation sets both `User.is_active` and `FacultyProfile.is_active` to false. Retain the profile and all publication associations.
- Store institutional email only when obtained from a reliable source or confirmed by an administrator.

### 3.4 `publications`

One row per canonical publication. Metadata fields that may be unavailable are nullable.

| Field | Type | Constraints / notes |
|---|---|---|
| `id` | UUID | Primary key |
| `title` | TEXT | Not null |
| `doi` | VARCHAR(255) | Nullable; preserve the DOI value |
| `normalized_doi` | VARCHAR(255) | Nullable; normalized value used for exact deduplication |
| `normalized_title` | VARCHAR(512) | Not null; normalized value used for title matching |
| `abstract` | TEXT | Nullable |
| `publication_year` | INTEGER | Not null; required for every publication |
| `publication_date` | DATE | Nullable |
| `venue_name` | VARCHAR(350) | Nullable |
| `venue_type` | VARCHAR(30) | Nullable; enforce Django choices `JOURNAL`, `CONFERENCE`, `BOOK_CHAPTER`, `PATENT`, `OTHER` |
| `publisher` | VARCHAR(200) | Nullable |
| `keywords` | JSONB | Not null, default `[]` |
| `paper_url` | VARCHAR(1000) | Nullable; link to paper or publisher landing page |
| `source_url` | VARCHAR(1000) | Not null, default `''`; empty string when no external source URL applies |
| `metadata_source` | VARCHAR(30) | Not null; `GOOGLE_SCHOLAR`, `OPENALEX`, `CROSSREF`, `MANUAL` |
| `last_updated_by` | UUID | Nullable FK to `users` |
| `created_at` | TIMESTAMPTZ | Not null |
| `updated_at` | TIMESTAMPTZ | Not null |

Important source distinction:
- **Google Scholar is the primary publication discovery source**, because it is commonly used by DDU faculty.
- `source_url` records the discovery/source page, often a Google Scholar profile or publication record.
- `paper_url` points to the actual paper or publisher landing page, when available.
- `metadata_source` identifies the primary source used to create/enrich the record. OpenAlex and Crossref are secondary metadata retrieval/enrichment sources.
- Google Scholar may be used only through permitted exports/imports or authorized providers. Do not scrape without authorization, bypass CAPTCHA, or evade access controls.
- `metadata_source` is a source label, not a full provenance history.
- `publication_year` is required on every publication record. If the year cannot be established, do not create an incomplete publication record until the required year is supplied or verified.
- `source_url` is required; use `''` when no external source URL applies.
- Do not store citation counts, H-index, or citation-metric history in the initial version.

### 3.5 `publication_authors`

Stores the ordered author list and each DDU faculty member's independent association with a publication. External authors use `faculty_id = NULL`.

| Field | Type | Constraints / notes |
|---|---|---|
| `id` | UUID | Primary key |
| `publication_id` | UUID | Not-null FK to `publications` |
| `faculty_id` | UUID | Nullable FK to `faculty_profiles`; NULL for external authors |
| `author_name` | VARCHAR(200) | Not null; displayed author name |
| `author_position` | INTEGER | Not null; 1-based order |
| `approval_status` | VARCHAR(20) | NULL for external authors; required for DDU faculty: `PENDING`, `APPROVED`, `REJECTED` |
| `is_removed` | BOOLEAN | Not null, default false |
| `created_at` | TIMESTAMPTZ | Not null |
| `updated_at` | TIMESTAMPTZ | Not null |

Rules:
- One DDU faculty association per publication.
- Preserve author order.
- External authors have `faculty_id = NULL` and `approval_status = NULL`.
- DDU faculty associations must have an approval status.
- Removing a publication from a profile does not delete the association or central publication.

## 4. Visibility and association behavior

A publication appears on a faculty member's public profile if and only if:

```python
approval_status == "APPROVED" and is_removed is False
```

| Approval status | `is_removed` | Visible on that faculty profile? |
|---|---:|---|
| `PENDING` | false | No |
| `APPROVED` | false | Yes |
| `REJECTED` | false | No |
| `APPROVED` | true | No |
| `REJECTED` | true | No |

- Each faculty member decides independently.
- Rejected associations are retained and may later be approved by that faculty member.
- A faculty member can restore their own removed association.
- Rediscovery must not silently approve, reject, or restore an association.
- If `is_removed = TRUE`, all future discovery/import runs must preserve that value. Only that faculty member can restore the association by explicitly setting `is_removed = FALSE`.
- Departing faculty records and publication associations remain for historical integrity.

## 5. Core workflows

### Automatically discovered publication
1. Discover publications primarily through permitted Google Scholar imports/exports.
2. Normalize DOI/title and search the central repository.
3. Reuse a confirmed existing publication or create one canonical record.
4. Identify possible DDU faculty co-authors.
5. Create a separate `PENDING` association for each identified DDU faculty member.
6. Each faculty member independently approves or rejects their own association.
7. A name match alone never makes a publication visible.

### Manual submission
1. Faculty searches the central repository first.
2. If an existing publication is found, faculty confirms the association and reuses it.
3. Otherwise, attempt Crossref/OpenAlex metadata retrieval where useful.
4. Faculty supplies missing metadata.
5. Create one central publication record.
6. The submitting faculty member's association is `APPROVED`, because they explicitly submitted/confirmed it.
7. Other identified DDU faculty co-authors receive independent `PENDING` associations.

### Shared metadata editing
- Any faculty member associated with a publication may directly edit the shared publication metadata.
- Update the single `publications` row, including `last_updated_by` and `updated_at`.
- All associated faculty see the same updated metadata.
- No `PublicationChangeRequest` or admin-approval workflow is part of the initial version.

### Remove / restore
- Remove: set `is_removed = TRUE` on only the requesting faculty member's association.
- Restore: that same faculty member may set `is_removed = FALSE`.
- Never delete the central publication or affect another faculty member's association.

## 6. Duplicate prevention

Keep the first implementation straightforward:
1. Normalize DOI and look for an exact `normalized_doi` match.
2. If no DOI match is available, look for an exact `normalized_title` + `publication_year` candidate.
3. Ask the user to confirm a title/year candidate before reusing it.
4. Do not automatically merge uncertain matches.
5. Do not merge distinct preprint, conference, and journal versions solely because titles are similar.
6. Check for an existing faculty association before creating one.
7. Preserve existing `approval_status` and `is_removed` state during rediscovery.

Normalization:
- DOI: remove URL/prefix variants, trim whitespace, lowercase for matching; preserve the original DOI in `doi`.
- Title: Unicode normalize, lowercase, standardize/remove punctuation, and collapse whitespace; preserve original `title`.

The detailed deduplication workflow is documented separately and its full implementation is deferred until scheduled. Do not expand the initial implementation into fuzzy matching or automated merging.

## 7. Constraints and indexes

Implement using Django models/migrations and PostgreSQL constraints:
- Unique case-insensitive `users.email`.
- Unique `departments.code`.
- Unique partial `publications.normalized_doi` where not NULL.
- Index `faculty_profiles(department_id, is_active)`.
- Index `publications(publication_year)`.
- Index `publications(normalized_title, publication_year)`.
- Index `publication_authors(faculty_id, approval_status, is_removed)`.
- Unique partial `publication_authors(publication_id, faculty_id)` where `faculty_id IS NOT NULL`.
- Unique `publication_authors(publication_id, author_position)`.
- Check `author_position >= 1`.
- Check DDU faculty author rows have an approval status; external author rows have NULL approval status.

Do not add `pgvector`, `pg_trgm`, custom triggers, extra workflow tables, or complex database machinery without explicit approval.

## 8. Authorization summary

- Faculty: own permitted profile fields; own publication associations; shared metadata for publications they are associated with.
- Department admin: faculty onboarding, department/designation changes, activation/deactivation within their department.
- Super admin: institution-wide administration.
- Backend permissions must enforce ownership and department scope. Frontend hiding is not security.
- Faculty cannot alter another faculty member's profile or association, delete a central publication, or change admin-controlled profile fields.

## 9. Deferred lifecycle details

- Do not implement orphaned-central-publication cleanup in the initial build. Leave orphaned publication records untouched.
- A publication with no remaining active/visible faculty associations remains in the central repository. Current rule: retain it.
- Do not add tables to solve these lifecycle questions. Any future change requires explicit user approval.

## 10. Final principle

**One shared publication record. One independent faculty association per DDU faculty co-author.**

Keep the initial product focused on the faculty directory, publication repository, manual submission, discovery, and independent association management.
