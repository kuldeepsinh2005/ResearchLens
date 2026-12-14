from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint():
    res = client.get("/health/")
    assert res.status_code == 200
    assert res.json() == {"service": "nlp", "status": "ok"}


def test_author_match_exact_and_variant():
    payload = {
        "author_name": "Dr. B. S. Bhatt",
        "affiliation": "Department of CE, DDU",
        "candidates": [
            {
                "faculty_profile_id": "fac-1",
                "full_name": "Brijesh S. Bhatt",
                "department_code": "CE",
                "research_interests": "Distributed Systems",
            },
            {
                "faculty_profile_id": "fac-2",
                "full_name": "Anil Patel",
                "department_code": "IT",
                "research_interests": "Machine Learning",
            },
        ],
    }
    res = client.post("/nlp/author-match/", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["advisory_only"] is True
    assert len(data["ranked_candidates"]) == 1
    assert data["ranked_candidates"][0]["faculty_profile_id"] == "fac-1"
    assert data["ranked_candidates"][0]["similarity_score"] >= 0.78
    assert "initial_and_surname_match" in data["ranked_candidates"][0]["supporting_signals"]


def test_author_match_rejects_surname_only_and_interest_only_matches():
    payload = {
        "author_name": "Carol Smith",
        "candidates": [
            {
                "faculty_profile_id": "fac-1",
                "full_name": "Alice Smith",
                "department_code": "CE",
                "research_interests": "Machine Learning, Deep Learning",
            },
            {
                "faculty_profile_id": "fac-2",
                "full_name": "Bob Jones",
                "department_code": "CE",
                "research_interests": "Machine Learning",
            },
        ],
    }
    res = client.post("/nlp/author-match/", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["ambiguous"] is True
    assert data["ranked_candidates"] == []


def test_author_match_empty_candidates():
    res = client.post(
        "/nlp/author-match/",
        json={"author_name": "Alice Sharma", "candidates": []},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["ranked_candidates"] == []
    assert data["ambiguous"] is True
    assert data["advisory_only"] is True


def test_author_match_ambiguous_close_candidates():
    res = client.post(
        "/nlp/author-match/",
        json={
            "author_name": "A. Sharma",
            "candidates": [
                {"faculty_profile_id": "fac-1", "full_name": "Alice Sharma", "department_code": "CE"},
                {"faculty_profile_id": "fac-2", "full_name": "Anil Sharma", "department_code": "CE"},
            ],
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["ambiguous"] is True
    assert len(data["ranked_candidates"]) == 2


def test_extract_topics_deterministic_and_deduplicated():
    payload = {
        "title": "Machine Learning for Distributed Systems",
        "abstract": "We propose a machine learning framework for distributed systems and cloud security.",
    }
    res1 = client.post("/nlp/extract-topics/", json=payload)
    res2 = client.post("/nlp/extract-topics/", json=payload)
    assert res1.status_code == 200
    assert res2.status_code == 200
    data = res1.json()
    assert data == res2.json()
    assert "machine learning" in data["topics"]
    assert "distributed systems" in data["topics"]
    assert len(data["topics"]) == len(set(data["topics"]))
    assert "for" not in data["topics"]
    assert "the" not in data["topics"]
