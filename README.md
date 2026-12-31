# AI Resume Analyzer & ATS Optimizer

[![Tests](https://github.com/ishaanchowdhury1/AI-Resume-Analyzer/actions/workflows/tests.yml/badge.svg)](https://github.com/ishaanchowdhury1/AI-Resume-Analyzer/actions/workflows/tests.yml)

A Streamlit app that compares a resume with a job description and shows a keyword match score, missing skills, basic ATS format checks and bullet-point suggestions.

It works in two modes:

| Mode | Needs a key? | What it is |
|---|---|---|
| **Offline (default)** | No | A rule-based keyword engine. It is **not** an AI model. |
| **LLM mode (optional)** | Yes | Sends the resume and job description to Groq (`llama-3.3-70b-versatile`), Gemini (`gemini-2.5-flash`) or OpenAI (`gpt-4o-mini`) and shows the structured result. |

**Live demo:** [ai-resume-analyzer-ic.streamlit.app](https://ai-resume-analyzer-ic.streamlit.app/)

## What it does

- Reads PDF, DOCX, TXT and MD resumes (PDF text via pdfplumber, with pypdf as a fallback).
- Includes a **Try a sample** button that fills in a fictional resume and job description so you can test the app without uploading a file.
- **Offline mode:** checks the job description and resume against 153 canonical skills (254 terms including aliases such as `js` → JavaScript, `k8s` → Kubernetes, `postgres` → PostgreSQL, `golang` → Go, `sklearn` → scikit-learn) using whole-word matching that ignores partial words and dotted suffixes (so `Java` does not match `JavaScript`, and `js` does not match `Node.js` or `JSON`). It then checks contact details, section headings (Experience, Education, Skills, Projects) and the presence of numbers. The score is 65% keyword match and 35% format checks. Results are the same every run.
- **LLM mode:** asks the model for a JSON result (score, strengths, missing skills, improvements, bullet rewrites). If the call fails or the key is wrong, the app falls back to offline mode and says so.
- Lets you download the result as Markdown or JSON.

### What offline mode knows (and still does not)

- **Knows:** 153 technical skills across languages, frontend/mobile, backend/APIs, databases, cloud/DevOps, data engineering/analytics, ML/AI, and testing/security/practices, plus common unambiguous aliases (254 total phrases).
- **Still does not know:** single-letter languages (such as `C` or `R`), ambiguous short abbreviations (such as `cv`, `tf`, `bi`, `api`, `db`), soft skills, domain-specific certifications, years of experience, context, or phrasing outside the fixed alias list.

## Limits

- The score is an **estimate**. It is not a real employer ATS score and does not predict interviews.
- Offline mode only matches a fixed catalog of 153 skills and their aliases. It does not understand context, seniority, or unmapped synonyms.
- Ambiguous abbreviations (for example `cv` or `tf`) and single-letter languages (`C`, `R`) are intentionally excluded to avoid false positives.
- Offline mode does **not** rewrite bullets. It only lists bullets that have no numbers and tells you to add real ones.
- LLM answers can be wrong or invented. Check them, and only use numbers that are true for you.
- Only the first 12,000 characters of the resume and 6,000 of the job description are sent to a model.
- Tests only cover offline mode and error handling. The Groq, Gemini and OpenAI calls need a real key and are not covered by automated tests.

## Privacy

- Offline mode runs inside the app. Nothing is sent to an AI provider.
- In LLM mode your resume text and job description are sent to the provider you choose, under that provider's terms.
- The API key is typed into the sidebar, used for that session, and never saved or added to the downloads.

## Run locally

```bash
git clone https://github.com/ishaanchowdhury1/AI-Resume-Analyzer.git
cd AI-Resume-Analyzer
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run resume_app.py
```

Open http://localhost:8501. For LLM mode, paste a Groq, Gemini or OpenAI key under **Advanced AI Settings** in the sidebar.

## Tests

```bash
pip install -r requirements.txt pytest
pytest -q
```

63 offline tests check deterministic scoring, whole-word matching, skill and alias detection (without duplicate aliases or false matches), empty-input handling, score clamping, safe fallback without leaking API keys, DOCX/TXT/MD/PDF extraction (with pypdf fallback) and LLM input truncation (12,000 resume / 6,000 job description characters). No API keys are required.

## Project structure

```text
resume_app.py              Streamlit interface
resume_analyzer.py         Text extraction, offline engine, LLM calls
tests/conftest.py          Test import setup
tests/test_app_modes.py    Offline-mode, key-safety, and text-extraction tests
tests/test_analyzer.py     Unit tests for scoring, matching, extraction, and truncation
.github/workflows/tests.yml GitHub Actions CI (Python 3.11 and 3.12)
requirements.txt           Dependencies
```

## Author

Ishaan Chowdhury — [@ishaanchowdhury1](https://github.com/ishaanchowdhury1)

## License

MIT
