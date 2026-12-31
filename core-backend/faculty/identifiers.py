"""Researcher identifier normalization, validation, and external lookup/verification."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any
from urllib.parse import parse_qs, quote, urlparse

import httpx
from django.conf import settings
from rest_framework.exceptions import ValidationError

PROVIDER_CONNECT_TIMEOUT_SECONDS = 3.0
PROVIDER_TIMEOUT_SECONDS = 8.0


def _build_provider_timeout() -> httpx.Timeout:
    connect_s = min(PROVIDER_CONNECT_TIMEOUT_SECONDS, PROVIDER_TIMEOUT_SECONDS)
    return httpx.Timeout(
        connect=connect_s,
        read=PROVIDER_TIMEOUT_SECONDS,
        write=connect_s,
        pool=connect_s,
    )

_ORCID_RAW_RE = re.compile(r"^(?:https?://orcid\.org/)?(\d{4}-\d{4}-\d{4}-\d{3}[\dX])$", re.I)
_ORCID_COMPACT_RE = re.compile(r"^(\d{15}[\dX])$", re.I)
_OPENALEX_RE = re.compile(r"^(?:https?://openalex\.org/(?:authors/)?)?(A\d+)$", re.I)
_SCHOLAR_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,32}$")
_SCHOLAR_HOST_RE = re.compile(
    r"^scholar\.google\.(?:com(?:\.[a-z]{2})?|co\.[a-z]{2}|[a-z]{2,3})$"
)


def validate_orcid_checksum(orcid_digits: str) -> bool:
    """Validate 16-char ORCID string (without hyphens) using ISO 7064 MOD 11-2."""
    total = 0
    for ch in orcid_digits[:15]:
        if not ch.isdigit():
            return False
        total = (total + int(ch)) * 2
    remainder = total % 11
    result = (12 - remainder) % 11
    expected = "X" if result == 10 else str(result)
    return orcid_digits[15].upper() == expected


def normalize_orcid(value: str | None) -> str | None:
    """Normalize ORCID ID or URL to XXXX-XXXX-XXXX-XXXX and verify checksum."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None

    m = _ORCID_RAW_RE.match(cleaned)
    if m:
        canonical = m.group(1).upper()
        compact = canonical.replace("-", "")
    else:
        m_compact = _ORCID_COMPACT_RE.match(cleaned)
        if not m_compact:
            raise ValidationError("Invalid ORCID format. Expected XXXX-XXXX-XXXX-XXXX or https://orcid.org/URL.")
        compact = m_compact.group(1).upper()
        canonical = f"{compact[0:4]}-{compact[4:8]}-{compact[8:12]}-{compact[12:16]}"

    if not validate_orcid_checksum(compact):
        raise ValidationError("Invalid ORCID checksum.")
    return canonical


def normalize_openalex_id(value: str | None) -> str | None:
    """Normalize OpenAlex author ID or URL to canonical A<digits>."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    m = _OPENALEX_RE.match(cleaned)
    if not m:
        raise ValidationError("Invalid OpenAlex author ID. Expected A<digits> or https://openalex.org/A<digits>.")
    return "A" + m.group(1)[1:]


def normalize_scholar_id(value: str | None) -> str | None:
    """Extract and validate Google Scholar user ID from a raw ID or profile URL."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None

    lowered = cleaned.lower()
    if lowered.startswith(("http://", "https://")) or "://" in cleaned or "/" in cleaned or "?" in cleaned:
        parsed = urlparse(cleaned)
        hostname = (parsed.hostname or "").lower()
        if parsed.scheme.lower() not in ("http", "https") or not _SCHOLAR_HOST_RE.match(hostname):
            raise ValidationError("Google Scholar URL must use an official scholar.google.* host.")
        if parsed.path.rstrip("/") != "/citations":
            raise ValidationError("Google Scholar URL must point to the /citations profile path.")
        qs = parse_qs(parsed.query)
        user_vals = qs.get("user")
        if not user_vals or not user_vals[0].strip():
            raise ValidationError("Google Scholar URL must contain a non-empty 'user' query parameter.")
        candidate = user_vals[0].strip()
    else:
        candidate = cleaned

    if not _SCHOLAR_ID_RE.match(candidate):
        raise ValidationError("Invalid Google Scholar user ID format.")
    return candidate


def _name_similarity(a: str | None, b: str | None) -> float:
    if not a or not b:
        return 0.0
    clean_a = re.sub(r"\b(dr|prof|mr|mrs|ms)\b\.?", "", a.lower())
    clean_b = re.sub(r"\b(dr|prof|mr|mrs|ms)\b\.?", "", b.lower())
    clean_a = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", clean_a)).strip()
    clean_b = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", clean_b)).strip()
    if not clean_a or not clean_b:
        return 0.0
    return SequenceMatcher(None, clean_a, clean_b).ratio()


def _has_ddu_affiliation(affiliations: list[str]) -> bool:
    for aff in affiliations:
        low = aff.lower()
        if "dharmsinh desai" in low or "ddu" in low.split():
            return True
    return False


def _evaluate_match(
    *,
    faculty_profile,
    external_name: str | None,
    external_affiliations: list[str],
    external_orcid: str | None = None,
    external_openalex_id: str | None = None,
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    name_score = _name_similarity(faculty_profile.full_name, external_name)
    ddu_aff = _has_ddu_affiliation(external_affiliations)

    if name_score >= 0.85:
        reasons.append(f"Name matches ({name_score:.2f}).")
    elif name_score >= 0.60:
        reasons.append(f"Partial name similarity ({name_score:.2f}).")
    else:
        reasons.append(f"Low name similarity ({name_score:.2f}).")

    if ddu_aff:
        reasons.append("Institutional affiliation mentions DDU.")

    id_corroborated = False
    if external_orcid and faculty_profile.orcid and external_orcid.upper() == faculty_profile.orcid.upper():
        id_corroborated = True
        reasons.append("ORCID matches existing profile.")
    if (
        external_openalex_id
        and faculty_profile.openalex_id
        and external_openalex_id.upper() == faculty_profile.openalex_id.upper()
    ):
        id_corroborated = True
        reasons.append("OpenAlex ID matches existing profile.")

    if name_score >= 0.85 and (ddu_aff or id_corroborated):
        return "VERIFIED_MATCH", reasons
    return "UNCERTAIN_MATCH", reasons


def _openalex_headers() -> dict[str, str]:
    mailto = getattr(settings, "OPENALEX_MAILTO", "") or ""
    ua = f"ResearchLens/1.0 (mailto:{mailto})" if mailto else "ResearchLens/1.0"
    return {"User-Agent": ua, "Accept": "application/json"}


def _extract_openalex_affiliations(payload: dict[str, Any]) -> list[str]:
    affiliations: list[str] = []
    for aff in payload.get("affiliations") or []:
        if isinstance(aff, dict):
            inst = aff.get("institution")
            if isinstance(inst, dict) and inst.get("display_name"):
                affiliations.append(str(inst["display_name"]))
    for inst in payload.get("last_known_institutions") or []:
        if isinstance(inst, dict) and inst.get("display_name"):
            affiliations.append(str(inst["display_name"]))
    return list(dict.fromkeys(affiliations))


def _extract_openalex_orcid(payload: dict[str, Any]) -> str | None:
    ids_obj = payload.get("ids") if isinstance(payload.get("ids"), dict) else {}
    raw_orcid = ids_obj.get("orcid") or payload.get("orcid")
    if isinstance(raw_orcid, str) and raw_orcid.strip():
        try:
            return normalize_orcid(raw_orcid)
        except ValidationError:
            return None
    return None


def lookup_openalex_author(openalex_id: str) -> tuple[dict[str, Any] | None, str | None]:
    """Fetch public OpenAlex author metadata without modifying the database."""
    mailto = getattr(settings, "OPENALEX_MAILTO", "") or ""
    params = {"mailto": mailto} if mailto else {}
    headers = _openalex_headers()
    url = f"https://api.openalex.org/authors/{openalex_id}"

    try:
        with httpx.Client(timeout=_build_provider_timeout(), headers=headers) as client:
            resp = client.get(url, params=params)
    except httpx.TimeoutException:
        return None, "OpenAlex author lookup timed out."
    except httpx.HTTPError:
        return None, "OpenAlex author lookup failed due to a network error."

    if resp.status_code == 404:
        return None, None
    if resp.status_code == 429:
        return None, "OpenAlex rate limit exceeded (HTTP 429)."
    if resp.status_code >= 400:
        return None, f"OpenAlex returned HTTP {resp.status_code}."

    try:
        payload = resp.json()
    except ValueError:
        return None, "OpenAlex returned malformed JSON."

    if not isinstance(payload, dict) or not payload.get("id"):
        return None, "OpenAlex returned an unexpected response structure."

    return {
        "external_name": payload.get("display_name"),
        "external_affiliations": _extract_openalex_affiliations(payload),
        "external_orcid": _extract_openalex_orcid(payload),
        "external_openalex_id": openalex_id,
        "external_url": payload.get("id"),
    }, None


def lookup_orcid_person(orcid: str) -> tuple[dict[str, Any] | None, str | None]:
    """Fetch public ORCID person/record metadata without requiring private credentials."""
    headers = {
        "User-Agent": "ResearchLens/1.0",
        "Accept": "application/json",
    }
    url = f"https://pub.orcid.org/v3.0/{orcid}/record"

    try:
        with httpx.Client(timeout=_build_provider_timeout(), headers=headers) as client:
            resp = client.get(url)
    except httpx.TimeoutException:
        return None, "ORCID lookup timed out."
    except httpx.HTTPError:
        return None, "ORCID lookup failed due to a network error."

    if resp.status_code == 404:
        return None, None
    if resp.status_code == 429:
        return None, "ORCID rate limit exceeded (HTTP 429)."
    if resp.status_code >= 400:
        return None, f"ORCID returned HTTP {resp.status_code}."

    try:
        payload = resp.json()
    except ValueError:
        return None, "ORCID returned malformed JSON."

    if not isinstance(payload, dict):
        return None, "ORCID returned an unexpected response structure."

    person = payload.get("person") if isinstance(payload.get("person"), dict) else {}
    name_obj = person.get("name") if isinstance(person.get("name"), dict) else {}
    credit_name = (
        (name_obj.get("credit-name") or {}).get("value")
        if isinstance(name_obj.get("credit-name"), dict)
        else None
    )
    given = (
        (name_obj.get("given-names") or {}).get("value")
        if isinstance(name_obj.get("given-names"), dict)
        else None
    )
    family = (
        (name_obj.get("family-name") or {}).get("value")
        if isinstance(name_obj.get("family-name"), dict)
        else None
    )
    external_name = credit_name or " ".join(p for p in (given, family) if p) or None

    affiliations: list[str] = []
    activities = payload.get("activities-summary")
    if isinstance(activities, dict):
        employments = activities.get("employments")
        if isinstance(employments, dict):
            for group in employments.get("affiliation-group") or []:
                if not isinstance(group, dict):
                    continue
                for summary in group.get("summaries") or []:
                    if not isinstance(summary, dict):
                        continue
                    emp = summary.get("employment-summary")
                    if isinstance(emp, dict):
                        org = emp.get("organization")
                        if isinstance(org, dict) and org.get("name"):
                            affiliations.append(str(org["name"]))

    return {
        "external_name": external_name,
        "external_affiliations": list(dict.fromkeys(affiliations)),
        "external_orcid": orcid,
        "external_openalex_id": None,
        "external_url": f"https://orcid.org/{orcid}",
    }, None


def verify_researcher_identifier(
    *,
    faculty_profile,
    provider: str,
    identifier: str,
) -> dict[str, Any]:
    """Compare an external OpenAlex or ORCID profile against a FacultyProfile (read-only)."""
    provider_upper = provider.strip().upper()
    if provider_upper == "OPENALEX":
        norm_id = normalize_openalex_id(identifier)
        external_data, warning = lookup_openalex_author(norm_id)
    elif provider_upper == "ORCID":
        norm_id = normalize_orcid(identifier)
        external_data, warning = lookup_orcid_person(norm_id)
    else:
        raise ValidationError({"provider": "Supported verification providers are OPENALEX and ORCID."})

    if warning:
        return {
            "provider": provider_upper,
            "normalized_identifier": norm_id,
            "status": "LOOKUP_FAILED",
            "warning": warning,
            "comparison": None,
        }

    if external_data is None:
        return {
            "provider": provider_upper,
            "normalized_identifier": norm_id,
            "status": "NOT_FOUND",
            "warning": None,
            "comparison": None,
        }

    match_status, reasons = _evaluate_match(
        faculty_profile=faculty_profile,
        external_name=external_data.get("external_name"),
        external_affiliations=external_data.get("external_affiliations", []),
        external_orcid=external_data.get("external_orcid"),
        external_openalex_id=external_data.get("external_openalex_id"),
    )

    return {
        "provider": provider_upper,
        "normalized_identifier": norm_id,
        "status": match_status,
        "warning": None,
        "comparison": {
            "profile_name": faculty_profile.full_name,
            "profile_department": faculty_profile.department.name,
            "external_name": external_data.get("external_name"),
            "external_affiliations": external_data.get("external_affiliations", []),
            "external_url": external_data.get("external_url"),
            "reasons": reasons,
        },
    }


def _strip_academic_prefixes(name: str | None) -> str:
    """Strip leading honorifics while preserving capitalization for search queries."""
    if not isinstance(name, str):
        return ""
    text = " ".join(name.split()).strip()
    prefix_re = re.compile(r"^(?:dr|prof|mr|mrs|ms|miss|shri|smt|er)\.?(?:\s+|$)", re.IGNORECASE)
    while True:
        m = prefix_re.match(text)
        if not m:
            break
        text = text[m.end() :].strip()
    return text


def search_openalex_authors(
    name: str,
    affiliation_hint: str | None = None,
    *,
    limit: int = 10,
) -> tuple[list[dict[str, Any]], str | None]:
    """Search OpenAlex Authors API by faculty name without modifying the database."""
    query_name = _strip_academic_prefixes(name)
    if not query_name:
        return [], None

    mailto = getattr(settings, "OPENALEX_MAILTO", "") or ""
    per_page = min(max(1, limit), 10)
    params: dict[str, Any] = {
        "search": query_name,
        "per-page": per_page,
    }
    if mailto:
        params["mailto"] = mailto

    try:
        with httpx.Client(timeout=_build_provider_timeout(), headers=_openalex_headers()) as client:
            resp = client.get("https://api.openalex.org/authors", params=params)
    except httpx.TimeoutException:
        return [], "OpenAlex author search timed out."
    except httpx.HTTPError:
        return [], "OpenAlex author search failed due to a network error."

    if resp.status_code == 404:
        return [], None
    if resp.status_code == 429:
        return [], "OpenAlex rate limit exceeded (HTTP 429)."
    if resp.status_code >= 400:
        return [], f"OpenAlex returned HTTP {resp.status_code}."

    try:
        payload = resp.json()
    except ValueError:
        return [], "OpenAlex returned malformed JSON."

    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        return [], "OpenAlex returned an unexpected response structure."

    candidates: list[dict[str, Any]] = []
    for item in payload["results"][:per_page]:
        if not isinstance(item, dict):
            continue
        raw_id = item.get("id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            continue
        try:
            norm_oa = normalize_openalex_id(raw_id)
        except ValidationError:
            continue

        alt_names = [
            str(n).strip()
            for n in (item.get("display_name_alternatives") or [])
            if isinstance(n, str) and n.strip()
        ]
        works_count = item.get("works_count")
        cited_by_count = item.get("cited_by_count")
        candidates.append(
            {
                "openalex_id": norm_oa,
                "display_name": str(item.get("display_name") or "").strip() or None,
                "alternative_names": list(dict.fromkeys(alt_names)),
                "orcid": _extract_openalex_orcid(item),
                "affiliations": _extract_openalex_affiliations(item),
                "works_count": works_count if isinstance(works_count, int) and not isinstance(works_count, bool) else None,
                "cited_by_count": cited_by_count if isinstance(cited_by_count, int) and not isinstance(cited_by_count, bool) else None,
                "profile_url": f"https://openalex.org/{norm_oa}",
            }
        )

    return candidates, None


def search_orcid_authors(
    name: str,
    affiliation_hint: str | None = None,
    *,
    limit: int = 10,
) -> tuple[list[dict[str, Any]], str | None]:
    """Search ORCID Public expanded-search endpoint by faculty name without credentials."""
    query_name = _strip_academic_prefixes(name)
    if not query_name:
        return [], None

    rows = min(max(1, limit), 10)
    headers = {
        "User-Agent": "ResearchLens/1.0",
        "Accept": "application/json",
    }
    params = {"q": query_name, "rows": rows}

    try:
        with httpx.Client(timeout=_build_provider_timeout(), headers=headers) as client:
            resp = client.get("https://pub.orcid.org/v3.0/expanded-search/", params=params)
    except httpx.TimeoutException:
        return [], "ORCID author search timed out."
    except httpx.HTTPError:
        return [], "ORCID author search failed due to a network error."

    if resp.status_code == 404:
        return [], None
    if resp.status_code == 429:
        return [], "ORCID rate limit exceeded (HTTP 429)."
    if resp.status_code >= 400:
        return [], f"ORCID returned HTTP {resp.status_code}."

    try:
        payload = resp.json()
    except ValueError:
        return [], "ORCID returned malformed JSON."

    if not isinstance(payload, dict):
        return [], "ORCID returned an unexpected response structure."

    expanded = payload.get("expanded-result")
    if expanded is None:
        return [], None
    if not isinstance(expanded, list):
        return [], "ORCID returned an unexpected response structure."

    candidates: list[dict[str, Any]] = []
    for item in expanded[:rows]:
        if not isinstance(item, dict):
            continue
        raw_orcid = item.get("orcid-id")
        if not isinstance(raw_orcid, str) or not raw_orcid.strip():
            continue
        try:
            norm_orcid_val = normalize_orcid(raw_orcid)
        except ValidationError:
            continue

        given = str(item.get("given-names") or "").strip() or None
        family = str(item.get("family-names") or "").strip() or None
        credit = str(item.get("credit-name") or "").strip() or None
        display_name = credit or (" ".join(p for p in (given, family) if p) or None)

        raw_other = item.get("other-name") or []
        alt_names = [
            str(n).strip()
            for n in raw_other
            if isinstance(n, str) and n.strip()
        ]
        if given and family:
            combined = f"{given} {family}"
            if display_name and combined != display_name and combined not in alt_names:
                alt_names.append(combined)

        raw_insts = item.get("institution-name") or []
        affiliations = [
            str(inst).strip()
            for inst in raw_insts
            if isinstance(inst, str) and inst.strip()
        ]

        candidates.append(
            {
                "orcid": norm_orcid_val,
                "given_names": given,
                "family_names": family,
                "credit_name": credit,
                "display_name": display_name,
                "alternative_names": list(dict.fromkeys(alt_names)),
                "affiliations": list(dict.fromkeys(affiliations)),
                "profile_url": f"https://orcid.org/{norm_orcid_val}",
            }
        )

    return candidates, None


def _is_initial_name_variant(norm_a: str, norm_b: str) -> bool:
    """Check initial-compatible name match requiring matching surname and first initial."""
    a_tokens = norm_a.split()
    b_tokens = norm_b.split()
    if len(a_tokens) < 2 or len(b_tokens) < 2:
        return False
    if a_tokens[-1] != b_tokens[-1]:
        return False
    a_first, b_first = a_tokens[0], b_tokens[0]
    if a_first == b_first:
        return True
    return (len(a_first) == 1 or len(b_first) == 1) and a_first[0] == b_first[0]


def _is_surname_only_coincidence(norm_a: str, norm_b: str) -> bool:
    """Detect when two multi-token names share only a surname with different full first names."""
    a_tokens = norm_a.split()
    b_tokens = norm_b.split()
    if len(a_tokens) < 2 or len(b_tokens) < 2:
        return False
    if a_tokens[-1] != b_tokens[-1]:
        return False
    a_first, b_first = a_tokens[0], b_tokens[0]
    if a_first == b_first:
        return False
    if (len(a_first) == 1 or len(b_first) == 1) and a_first[0] == b_first[0]:
        return False
    return True


def _get_local_publication_evidence(faculty_profile) -> dict[str, set[str]]:
    """Collect local DOIs, normalized titles, and co-author names for a faculty profile."""
    from publications.author_matching import normalize_person_name
    from publications.models import ApprovalStatus, PublicationAuthor

    own_norm = normalize_person_name(faculty_profile.full_name)
    links = list(
        PublicationAuthor.objects.filter(
            faculty=faculty_profile,
            is_removed=False,
        )
        .exclude(approval_status=ApprovalStatus.REJECTED)
        .select_related("publication")
    )
    pub_ids = [link.publication_id for link in links]
    dois: set[str] = set()
    titles: set[str] = set()
    for link in links:
        pub = link.publication
        if pub.normalized_doi:
            dois.add(pub.normalized_doi.lower())
        if pub.normalized_title:
            titles.add(pub.normalized_title)

    coauthors: set[str] = set()
    if pub_ids:
        for raw_coauthor in PublicationAuthor.objects.filter(publication_id__in=pub_ids).values_list(
            "author_name", flat=True
        ):
            norm_co = normalize_person_name(raw_coauthor)
            if norm_co and norm_co != own_norm:
                coauthors.add(norm_co)

    return {"dois": dois, "titles": titles, "coauthors": coauthors}


def _fetch_openalex_candidate_works_evidence(openalex_id: str) -> dict[str, set[str]]:
    """Bounded read-only fetch of up to 10 recent OpenAlex works for DOI/title/coauthor corroboration."""
    from publications.author_matching import normalize_person_name
    from publications.services import normalize_doi, normalize_title

    mailto = getattr(settings, "OPENALEX_MAILTO", "") or ""
    params: dict[str, Any] = {
        "filter": f"author.id:{quote(openalex_id, safe='')}",
        "per-page": 10,
    }
    if mailto:
        params["mailto"] = mailto

    try:
        with httpx.Client(timeout=_build_provider_timeout(), headers=_openalex_headers()) as client:
            resp = client.get("https://api.openalex.org/works", params=params)
        if resp.status_code != 200:
            return {"dois": set(), "titles": set(), "coauthors": set()}
        payload = resp.json()
    except (httpx.HTTPError, ValueError):
        return {"dois": set(), "titles": set(), "coauthors": set()}

    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, list):
        return {"dois": set(), "titles": set(), "coauthors": set()}

    dois: set[str] = set()
    titles: set[str] = set()
    coauthors: set[str] = set()
    for work in results[:10]:
        if not isinstance(work, dict):
            continue
        norm_d = normalize_doi(work.get("doi"))
        if norm_d:
            dois.add(norm_d.lower())
        norm_t = normalize_title(work.get("title") or work.get("display_name"))
        if norm_t:
            titles.add(norm_t)
        for auth in work.get("authorships") or []:
            if not isinstance(auth, dict):
                continue
            author_obj = auth.get("author")
            if isinstance(author_obj, dict) and author_obj.get("display_name"):
                norm_c = normalize_person_name(str(author_obj["display_name"]))
                if norm_c:
                    coauthors.add(norm_c)
    return {"dois": dois, "titles": titles, "coauthors": coauthors}


def _score_and_classify_candidate(
    *,
    faculty_profile,
    provider: str,
    identifier: str,
    external_name: str | None,
    alternative_names: list[str],
    affiliations: list[str],
    profile_url: str | None,
    publication_count: int | None = None,
    cited_by_count: int | None = None,
    candidate_orcid: str | None = None,
    local_evidence: dict[str, set[str]],
    candidate_work_evidence: dict[str, set[str]] | None = None,
) -> dict[str, Any] | None:
    """Evaluate name, affiliation, ID, and publication signals into STRONG or AMBIGUOUS candidate."""
    from publications.author_matching import normalize_person_name

    profile_norm = normalize_person_name(faculty_profile.full_name)
    if not profile_norm:
        return None

    names_to_compare: list[tuple[str, bool]] = []
    if external_name:
        names_to_compare.append((external_name, False))
    for alt in alternative_names:
        names_to_compare.append((alt, True))

    best_score = 0.0
    used_alt = False
    is_initial_variant = False
    only_surname_coincidence = False

    for raw_cand_name, is_alt in names_to_compare:
        cand_norm = normalize_person_name(raw_cand_name)
        if not cand_norm:
            continue
        if _is_surname_only_coincidence(profile_norm, cand_norm):
            only_surname_coincidence = True
            continue
        ratio = SequenceMatcher(None, profile_norm, cand_norm).ratio()
        initial_match = _is_initial_name_variant(profile_norm, cand_norm)
        if initial_match:
            is_initial_variant = True
        if ratio > best_score:
            best_score = ratio
            used_alt = is_alt
        elif initial_match and best_score < 0.75:
            used_alt = is_alt

    reasons: list[str] = []
    warnings: list[str] = []

    if best_score >= 0.85:
        label = "Alternative name" if used_alt else "Name"
        reasons.append(f"{label} closely matches ({best_score:.2f}).")
    elif best_score >= 0.70 or is_initial_variant:
        label = "Alternative name" if used_alt else "Name"
        reasons.append(f"{label} is a plausible/variant match ({best_score:.2f}).")

    ddu_aff = _has_ddu_affiliation(affiliations)
    dept_name_low = (faculty_profile.department.name or "").strip().lower()
    dept_aff = bool(
        dept_name_low and any(dept_name_low in aff.lower() for aff in affiliations)
    )
    if ddu_aff:
        reasons.append("Institutional affiliation mentions DDU.")
    if dept_aff:
        reasons.append(f"Affiliation mentions department '{faculty_profile.department.name}'.")
    if not affiliations:
        warnings.append("Provider returned no institutional affiliation metadata.")

    id_corroborated = False
    if provider == "OPENALEX":
        if faculty_profile.openalex_id and identifier.upper() == faculty_profile.openalex_id.upper():
            id_corroborated = True
            reasons.append("OpenAlex ID matches existing profile.")
        if candidate_orcid and faculty_profile.orcid and candidate_orcid.upper() == faculty_profile.orcid.upper():
            id_corroborated = True
            reasons.append("Candidate ORCID matches existing profile ORCID.")
    elif provider == "ORCID":
        if faculty_profile.orcid and identifier.upper() == faculty_profile.orcid.upper():
            id_corroborated = True
            reasons.append("ORCID matches existing profile.")

    doi_overlap = set()
    title_overlap = set()
    coauthor_overlap = set()
    if candidate_work_evidence:
        doi_overlap = local_evidence["dois"] & candidate_work_evidence["dois"]
        title_overlap = local_evidence["titles"] & candidate_work_evidence["titles"]
        coauthor_overlap = local_evidence["coauthors"] & candidate_work_evidence["coauthors"]
        if doi_overlap:
            reasons.append(f"Corroborated by {len(doi_overlap)} matching local publication DOI(s).")
        if title_overlap:
            reasons.append(f"Corroborated by {len(title_overlap)} matching local publication title(s).")
        if coauthor_overlap:
            reasons.append(f"Corroborated by {len(coauthor_overlap)} shared co-author(s).")

    has_corroboration = bool(
        ddu_aff or id_corroborated or doi_overlap or title_overlap or coauthor_overlap
    )
    plausible_name = best_score >= 0.70 or is_initial_variant

    if not plausible_name and not (id_corroborated or doi_overlap):
        if only_surname_coincidence:
            return None
        return None

    if best_score >= 0.85 and has_corroboration:
        classification = "STRONG_CANDIDATE"
    else:
        classification = "AMBIGUOUS_CANDIDATE"
        if best_score >= 0.85 and not has_corroboration:
            reasons.append("Name matches, but no DDU affiliation or publication corroboration found.")

    return {
        "provider": provider,
        "identifier": identifier,
        "external_name": external_name,
        "profile_url": profile_url,
        "affiliations": affiliations,
        "alternative_names": alternative_names,
        "publication_count": publication_count,
        "cited_by_count": cited_by_count,
        "orcid": candidate_orcid,
        "classification": classification,
        "reasons": reasons,
        "warnings": warnings,
        "requires_admin_confirmation": True,
        "_sort_score": (
            1 if classification == "STRONG_CANDIDATE" else 0,
            best_score,
            publication_count or 0,
        ),
    }


def discover_researcher_identifiers(
    faculty_profile,
    *,
    providers: tuple[str, ...] | list[str] = ("OPENALEX", "ORCID"),
) -> dict[str, Any]:
    """Discover advisory ORCID/OpenAlex candidates for a FacultyProfile (strictly read-only)."""
    requested_providers = [p.strip().upper() for p in providers if isinstance(p, str) and p.strip()]
    local_evidence = _get_local_publication_evidence(faculty_profile)
    has_local_pubs = bool(
        local_evidence["dois"] or local_evidence["titles"] or local_evidence["coauthors"]
    )
    aff_hint = f"{faculty_profile.department.name} Dharmsinh Desai University"

    provider_results: dict[str, Any] = {}
    all_warnings: list[dict[str, str]] = []

    if "OPENALEX" in requested_providers:
        oa_raw, oa_warn = search_openalex_authors(faculty_profile.full_name, affiliation_hint=aff_hint)
        if oa_warn:
            all_warnings.append({"provider": "OPENALEX", "message": oa_warn})
            provider_results["OPENALEX"] = {"status": "UNAVAILABLE", "candidates": [], "warning": oa_warn}
        else:
            scored_oa: list[dict[str, Any]] = []
            work_lookups_used = 0
            for item in oa_raw:
                # First pass without extra work fetch
                cand = _score_and_classify_candidate(
                    faculty_profile=faculty_profile,
                    provider="OPENALEX",
                    identifier=item["openalex_id"],
                    external_name=item.get("display_name"),
                    alternative_names=item.get("alternative_names", []),
                    affiliations=item.get("affiliations", []),
                    profile_url=item.get("profile_url"),
                    publication_count=item.get("works_count"),
                    cited_by_count=item.get("cited_by_count"),
                    candidate_orcid=item.get("orcid"),
                    local_evidence=local_evidence,
                    candidate_work_evidence=None,
                )
                if cand is None:
                    continue
                # Bounded DOI/title check on top plausible candidates if local pubs exist & not yet strong
                if (
                    has_local_pubs
                    and cand["classification"] != "STRONG_CANDIDATE"
                    and work_lookups_used < 2
                ):
                    work_lookups_used += 1
                    work_ev = _fetch_openalex_candidate_works_evidence(item["openalex_id"])
                    cand = _score_and_classify_candidate(
                        faculty_profile=faculty_profile,
                        provider="OPENALEX",
                        identifier=item["openalex_id"],
                        external_name=item.get("display_name"),
                        alternative_names=item.get("alternative_names", []),
                        affiliations=item.get("affiliations", []),
                        profile_url=item.get("profile_url"),
                        publication_count=item.get("works_count"),
                        cited_by_count=item.get("cited_by_count"),
                        candidate_orcid=item.get("orcid"),
                        local_evidence=local_evidence,
                        candidate_work_evidence=work_ev,
                    )
                if cand is not None:
                    scored_oa.append(cand)

            # Multiple strong candidates in the same provider remain ambiguous until admin review
            strong_oa = [c for c in scored_oa if c["classification"] == "STRONG_CANDIDATE"]
            if len(strong_oa) > 1:
                for c in strong_oa:
                    c["classification"] = "AMBIGUOUS_CANDIDATE"
                    c["reasons"].append(
                        "Multiple strong OpenAlex candidates found; manual admin disambiguation required."
                    )
                    c["_sort_score"] = (0, c["_sort_score"][1], c["_sort_score"][2])

            scored_oa.sort(key=lambda c: c["_sort_score"], reverse=True)
            for c in scored_oa:
                c.pop("_sort_score", None)
            provider_results["OPENALEX"] = {
                "status": "OK" if scored_oa else "EMPTY",
                "candidates": scored_oa,
                "warning": None,
            }

    if "ORCID" in requested_providers:
        orcid_raw, orcid_warn = search_orcid_authors(faculty_profile.full_name, affiliation_hint=aff_hint)
        if orcid_warn:
            all_warnings.append({"provider": "ORCID", "message": orcid_warn})
            provider_results["ORCID"] = {"status": "UNAVAILABLE", "candidates": [], "warning": orcid_warn}
        else:
            scored_orcid: list[dict[str, Any]] = []
            for item in orcid_raw:
                cand = _score_and_classify_candidate(
                    faculty_profile=faculty_profile,
                    provider="ORCID",
                    identifier=item["orcid"],
                    external_name=item.get("display_name"),
                    alternative_names=item.get("alternative_names", []),
                    affiliations=item.get("affiliations", []),
                    profile_url=item.get("profile_url"),
                    publication_count=None,
                    cited_by_count=None,
                    candidate_orcid=item["orcid"],
                    local_evidence=local_evidence,
                    candidate_work_evidence=None,
                )
                if cand is not None:
                    scored_orcid.append(cand)

            strong_orcid = [c for c in scored_orcid if c["classification"] == "STRONG_CANDIDATE"]
            if len(strong_orcid) > 1:
                for c in strong_orcid:
                    c["classification"] = "AMBIGUOUS_CANDIDATE"
                    c["reasons"].append(
                        "Multiple strong ORCID candidates found; manual admin disambiguation required."
                    )
                    c["_sort_score"] = (0, c["_sort_score"][1], c["_sort_score"][2])

            scored_orcid.sort(key=lambda c: c["_sort_score"], reverse=True)
            for c in scored_orcid:
                c.pop("_sort_score", None)
            provider_results["ORCID"] = {
                "status": "OK" if scored_orcid else "EMPTY",
                "candidates": scored_orcid,
                "warning": None,
            }

    return {
        "faculty_profile_id": str(faculty_profile.id),
        "full_name": faculty_profile.full_name,
        "department_code": faculty_profile.department.code,
        "existing_identifiers": {
            "orcid": faculty_profile.orcid,
            "openalex_id": faculty_profile.openalex_id,
            "scholar_id": faculty_profile.scholar_id,
            "scholar_profile_url": faculty_profile.scholar_profile_url,
        },
        "providers": provider_results,
        "warnings": all_warnings,
        "requires_admin_confirmation": True,
    }
