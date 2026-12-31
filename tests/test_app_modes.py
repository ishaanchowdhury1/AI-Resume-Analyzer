"""Pytest tests converted from the original test_app_modes.py script.

Covers:
1. Mode 1: No API Key (built-in offline keyword ATS engine)
2. Mode 2: Configured / invalid API Key (safe fallback without key leaks)
3. Text extraction for plain text input
"""

import json
from unittest.mock import patch

from resume_analyzer import analyze_resume, extract_text_from_file

SAMPLE_RESUME = """
JOHN DOE
Software Engineer | john@example.com | (555) 123-4567 | linkedin.com/in/johndoe
Experience:
Senior Developer at Tech Corp (2020-Present)
- Developed REST APIs in Python, React, PostgreSQL, reducing query latency by 40%.
- Engineered microservices with AWS and Docker.
Skills: Python, React, SQL, AWS, Docker, Kubernetes
Education: B.S. Computer Science
"""

SAMPLE_JD = """
Senior Full Stack Developer
Looking for a Senior Developer with expertise in Python, React, SQL, and AWS.
Must have experience building microservices and optimizing database performance.
"""


def test_no_api_key_mode():
    res = analyze_resume(SAMPLE_RESUME, SAMPLE_JD, api_key="", provider="Auto-detect")

    assert isinstance(res, dict)
    assert "match_score" in res
    assert "verdict" in res
    assert "strengths" in res
    assert "missing_skills" in res
    assert "matched_skills" in res
    assert "bullet_rewrites" in res
    assert 0 <= res["match_score"] <= 100

    res_str = json.dumps(res)
    assert "gsk_" not in res_str and "sk-" not in res_str


def test_configured_api_key_fallback_mode():
    dummy_key = "gsk_test_dummy_key_123456789"
    with patch(
        "resume_analyzer._analyze_with_groq",
        side_effect=RuntimeError(f"Authentication failed for {dummy_key}"),
    ):
        res = analyze_resume(SAMPLE_RESUME, SAMPLE_JD, api_key=dummy_key, provider="Groq")

    assert isinstance(res, dict)
    assert "match_score" in res
    assert "warning" in res

    res_str = json.dumps(res)
    assert dummy_key not in res_str


def test_text_extraction():
    sample_bytes = SAMPLE_RESUME.encode("utf-8")
    extracted = extract_text_from_file(sample_bytes, "resume.txt")
    assert "JOHN DOE" in extracted
