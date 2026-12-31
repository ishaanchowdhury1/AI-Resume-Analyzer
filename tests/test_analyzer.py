"""Offline unit tests for resume_analyzer."""

import io
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import docx
import pytest

import resume_analyzer
from resume_analyzer import (
    KNOWN_SKILLS,
    MAX_JD_CHARS,
    MAX_RESUME_CHARS,
    SKILL_CATALOG,
    _parse_json_response,
    analyze_resume,
    extract_text_from_file,
    fallback_heuristic_analyzer,
)

FULL_RESUME = """
ALEX RIVERA
alex@example.com | (555) 234-5678 | linkedin.com/in/alexrivera
Experience:
- Built scalable backend services in Python and SQL, reducing latency by 40%.
- Led cloud deployments on AWS and Docker handling 2M+ daily requests.
Skills: Python, SQL, AWS, Docker
Projects:
- Open source CLI tool with 500+ stars.
Education:
B.S. Computer Science
"""

FULL_JD = """
Seeking a backend engineer with strong Python, SQL, AWS, and Docker experience.
"""


def _build_minimal_pdf(text: str) -> bytes:
    """Build a small valid single-page PDF 1.4 containing `text`."""
    safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({safe_text}) Tj ET".encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream\nendobj\n"
        ),
    ]

    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return bytes(buf)


def _build_minimal_docx(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    """Build a small valid DOCX document in memory."""
    doc = docx.Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, cell_text in enumerate(row):
                table.rows[r_idx].cells[c_idx].text = cell_text
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


def test_scoring_is_deterministic():
    first = fallback_heuristic_analyzer(FULL_RESUME, FULL_JD)
    second = fallback_heuristic_analyzer(FULL_RESUME, FULL_JD)
    assert first == second


def test_whole_word_match_java_not_javascript():
    resume = "Built interactive frontend apps using JavaScript and React."
    jd = "Looking for a senior Java backend developer."
    res = fallback_heuristic_analyzer(resume, jd)
    assert "Java" in res["missing_skills"]
    assert "Java" not in res["matched_skills"]


def test_whole_word_match_go_not_good_or_mongodb():
    resume = "Good communicator who worked with MongoDB and wrote algorithms."
    jd = "Required skill: Go."
    res = fallback_heuristic_analyzer(resume, jd)
    assert "Go" in res["missing_skills"]
    assert "Go" not in res["matched_skills"]


def test_whole_word_match_sql_not_mysql_or_postgresql():
    resume = "Managed MySQL and PostgreSQL databases in production."
    jd = "Required skill: SQL."
    res = fallback_heuristic_analyzer(resume, jd)
    assert "SQL" in res["missing_skills"]
    assert "SQL" not in res["matched_skills"]


def test_skill_catalog_has_no_duplicate_aliases():
    seen: dict[str, str] = {}
    for canonical, aliases in SKILL_CATALOG.items():
        assert len(aliases) >= 1, f"{canonical} must have at least one alias"
        for alias in aliases:
            normalized = alias.lower()
            assert normalized not in seen, (
                f"Alias '{alias}' duplicated between '{seen[normalized]}' and '{canonical}'"
            )
            seen[normalized] = canonical


@pytest.mark.parametrize(
    "alias,canonical",
    [
        ("js", "JavaScript"),
        ("es6", "JavaScript"),
        ("ts", "TypeScript"),
        ("py", "Python"),
        ("cpp", "C++"),
        ("csharp", "C#"),
        ("golang", "Go"),
        ("k8s", "Kubernetes"),
        ("postgres", "PostgreSQL"),
        ("psql", "PostgreSQL"),
        ("mongo", "MongoDB"),
        ("gcp", "Google Cloud"),
        ("amazon web services", "AWS"),
        ("cicd", "CI/CD"),
        ("sklearn", "scikit-learn"),
        ("ml", "Machine Learning"),
        ("dl", "Deep Learning"),
        ("natural language processing", "NLP"),
        ("genai", "Generative AI"),
        ("powerbi", "Power BI"),
    ],
)
def test_skill_aliases_match_canonical_name(alias, canonical):
    resume = f"Experience with {alias} in production."
    jd = f"Looking for {canonical} skills."
    res = fallback_heuristic_analyzer(resume, jd)
    assert canonical in res["matched_skills"]
    assert canonical not in res["missing_skills"]

    # Reverse direction: alias in JD matches canonical name in resume.
    reverse_res = fallback_heuristic_analyzer(
        f"Experience with {canonical} in production.",
        f"Looking for {alias} skills.",
    )
    assert canonical in reverse_res["matched_skills"]
    assert canonical not in reverse_res["missing_skills"]


@pytest.mark.parametrize(
    "false_context,canonical",
    [
        ("Worked with JSON, JSX, RxJS, and Node.js configs.", "JavaScript"),
        ("Analyzed stats, assets, and wrote unit tests.", "TypeScript"),
        ("Edited happy copy and app.py scripts.", "Python"),
        ("Managed HTML, XML, YAML, and TOML files.", "Machine Learning"),
        ("Configured DDL scripts and DLT pipelines.", "Deep Learning"),
        ("Built drag-and-drop storage with average latency.", "RAG"),
        ("Maintained SCSS stylesheets for the marketing site.", "CSS"),
        ("Updated Mongolian translation tables.", "MongoDB"),
        ("Built reactive systems and reactivity demos.", "React"),
        ("Reviewed the next node in the linked list.", "Next.js"),
        ("Configured a worker node in the cluster.", "Node.js"),
        ("Trained an email model on main domain details.", "Generative AI"),
    ],
)
def test_skill_aliases_do_not_create_false_matches(false_context, canonical):
    res = fallback_heuristic_analyzer(false_context, f"Required: {canonical}")
    assert canonical in res["missing_skills"], (
        f"False match for '{canonical}' in: {false_context}"
    )
    assert canonical not in res["matched_skills"]


def test_every_skill_in_keyword_list_is_detected():
    assert len(KNOWN_SKILLS) > 0
    for skill in KNOWN_SKILLS:
        text = f"Experience with {skill} in production systems."
        res = fallback_heuristic_analyzer(text, text)
        matched_lower = {s.lower() for s in res["matched_skills"]}
        assert skill.lower() in matched_lower, f"Skill '{skill}' was not detected"


@pytest.mark.parametrize(
    "resume,jd",
    [
        ("", ""),
        ("", FULL_JD),
        (FULL_RESUME, ""),
        ("   \n\t  ", "   \n  "),
    ],
)
def test_empty_resume_and_jd_handled_without_crash(resume, jd):
    res = fallback_heuristic_analyzer(resume, jd)
    assert isinstance(res, dict)
    assert isinstance(res["match_score"], int)
    assert 0 <= res["match_score"] <= 100


def test_score_always_between_0_and_100_and_clamped():
    empty_res = fallback_heuristic_analyzer("", "")
    assert 0 <= empty_res["match_score"] <= 100
    assert empty_res["match_score"] == 25

    perfect_res = fallback_heuristic_analyzer(FULL_RESUME, FULL_JD)
    assert 0 <= perfect_res["match_score"] <= 100
    assert perfect_res["match_score"] == 98

    partial_res = fallback_heuristic_analyzer(
        "Skills: Python",
        "Python, React, Docker, Kubernetes, Terraform",
    )
    assert 25 <= partial_res["match_score"] <= 98


@pytest.mark.parametrize(
    "provider,fake_key,target_fn",
    [
        ("Groq", "gsk_fake_secret_key_999", "resume_analyzer._analyze_with_groq"),
        ("Gemini", "AIza_fake_secret_key_888", "resume_analyzer._analyze_with_gemini"),
        ("OpenAI", "sk-fake_secret_key_777", "resume_analyzer._analyze_with_openai"),
    ],
)
def test_bad_api_key_fallback_never_leaks_key(provider, fake_key, target_fn):
    with patch(target_fn, side_effect=RuntimeError(f"Invalid API key: {fake_key}")):
        res = analyze_resume(FULL_RESUME, FULL_JD, api_key=fake_key, provider=provider)

    assert "warning" in res
    assert 0 <= res["match_score"] <= 100
    assert fake_key not in json.dumps(res)


def test_whitespace_api_key_uses_offline_mode():
    with patch("resume_analyzer._analyze_with_groq") as mock_groq:
        res = analyze_resume(FULL_RESUME, FULL_JD, api_key="   ", provider="Auto-detect")
    mock_groq.assert_not_called()
    assert "warning" not in res
    assert 0 <= res["match_score"] <= 100


@pytest.mark.parametrize(
    "fake_key,expected_fn",
    [
        ("gsk_test_auto_groq", "_analyze_with_groq"),
        ("AIza_test_auto_gemini", "_analyze_with_gemini"),
        ("sk-test_auto_openai", "_analyze_with_openai"),
    ],
)
def test_auto_detect_provider_routing(fake_key, expected_fn):
    sentinel = {"match_score": 77, "verdict": "ok"}
    with patch(f"resume_analyzer.{expected_fn}", return_value=sentinel) as mock_fn:
        res = analyze_resume(FULL_RESUME, FULL_JD, api_key=fake_key, provider="Auto-detect")
    mock_fn.assert_called_once()
    assert res == sentinel


def test_docx_extraction():
    docx_bytes = _build_minimal_docx(
        ["Jordan Taylor", "Software Engineer with Python and AWS"],
        table_rows=[["Skill", "Years"], ["Docker", "4"]],
    )
    extracted = extract_text_from_file(docx_bytes, "sample.docx")
    assert "Jordan Taylor" in extracted
    assert "Python and AWS" in extracted
    assert "Docker | 4" in extracted


def test_txt_and_md_extraction():
    raw = "# Morgan Lee\nExperience: FastAPI and PostgreSQL\n".encode("utf-8")
    assert "Morgan Lee" in extract_text_from_file(raw, "resume.txt")
    assert "FastAPI" in extract_text_from_file(raw, "resume.md")


def test_pdf_extraction():
    pdf_bytes = _build_minimal_pdf("Casey Rivera Python Developer")
    extracted = extract_text_from_file(pdf_bytes, "resume.pdf")
    assert "Casey Rivera" in extracted
    assert "Python Developer" in extracted


def test_pdf_extraction_falls_back_to_pypdf():
    pdf_bytes = _build_minimal_pdf("Fallback PDF User")
    with patch("pdfplumber.open", side_effect=RuntimeError("pdfplumber failed")):
        extracted = extract_text_from_file(pdf_bytes, "resume.pdf")
    assert "Fallback PDF User" in extracted


def test_invalid_pdf_and_docx_raise_value_error():
    with pytest.raises(ValueError, match="PDF"):
        extract_text_from_file(b"not a valid pdf", "broken.pdf")
    with pytest.raises(ValueError, match="Word"):
        extract_text_from_file(b"not a valid docx", "broken.docx")


def test_oversized_input_truncated_for_groq():
    long_resume = "R" * (MAX_RESUME_CHARS + 5000)
    long_jd = "J" * (MAX_JD_CHARS + 3000)

    captured = {}
    fake_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"match_score": 50}'))]
    )
    fake_client = MagicMock()

    def _create(**kwargs):
        captured["content"] = kwargs["messages"][1]["content"]
        return fake_response

    fake_client.chat.completions.create.side_effect = _create

    with patch("groq.Groq", return_value=fake_client):
        res = resume_analyzer._analyze_with_groq(long_resume, long_jd, "gsk_dummy")

    assert res == {"match_score": 50}
    expected = f"RESUME:\n{long_resume[:MAX_RESUME_CHARS]}\n\nJOB DESCRIPTION:\n{long_jd[:MAX_JD_CHARS]}"
    assert captured["content"] == expected
    assert "R" * (MAX_RESUME_CHARS + 1) not in captured["content"]
    assert "J" * (MAX_JD_CHARS + 1) not in captured["content"]


def test_oversized_input_truncated_for_gemini():
    long_resume = "R" * (MAX_RESUME_CHARS + 5000)
    long_jd = "J" * (MAX_JD_CHARS + 3000)

    captured = {}
    fake_client = MagicMock()

    def _generate_content(**kwargs):
        captured["contents"] = kwargs["contents"]
        return SimpleNamespace(text='{"match_score": 60}')

    fake_client.models.generate_content.side_effect = _generate_content

    with patch("google.genai.Client", return_value=fake_client):
        res = resume_analyzer._analyze_with_gemini(long_resume, long_jd, "AIza_dummy")

    assert res == {"match_score": 60}
    assert f"RESUME:\n{long_resume[:MAX_RESUME_CHARS]}\n\n" in captured["contents"]
    assert captured["contents"].endswith(f"JOB DESCRIPTION:\n{long_jd[:MAX_JD_CHARS]}")


def test_oversized_input_truncated_for_openai():
    long_resume = "R" * (MAX_RESUME_CHARS + 5000)
    long_jd = "J" * (MAX_JD_CHARS + 3000)

    captured = {}
    fake_http_response = MagicMock()
    fake_http_response.json.return_value = {
        "choices": [{"message": {"content": '{"match_score": 70}'}}]
    }

    def _post(url, headers=None, json=None, timeout=None):
        captured["content"] = json["messages"][1]["content"]
        return fake_http_response

    with patch("requests.post", side_effect=_post):
        res = resume_analyzer._analyze_with_openai(long_resume, long_jd, "sk-dummy")

    assert res == {"match_score": 70}
    expected = f"RESUME:\n{long_resume[:MAX_RESUME_CHARS]}\n\nJOB DESCRIPTION:\n{long_jd[:MAX_JD_CHARS]}"
    assert captured["content"] == expected


def test_bullet_rewrites_flag_weak_bullets_without_inventing_numbers():
    resume = "Experience:\n- Developed internal dashboards and reporting workflows for stakeholders."
    res = fallback_heuristic_analyzer(resume, "Python")
    assert len(res["bullet_rewrites"]) == 1
    assert "Developed internal dashboards" in res["bullet_rewrites"][0]["original"]
    assert "No AI rewrite in offline mode" in res["bullet_rewrites"][0]["improved"]


def test_parse_json_response_strips_code_fences():
    raw = '```json\n{"match_score": 82, "verdict": "Strong fit"}\n```'
    assert _parse_json_response(raw) == {"match_score": 82, "verdict": "Strong fit"}
