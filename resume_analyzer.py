"""
Resume Analyzer — Core Logic & Multi-Format Processor
Extracts text from PDF, DOCX, TXT and MD files.
Analysis runs with Groq, Gemini or OpenAI when the user supplies an API key,
and otherwise with a built-in rule-based (keyword) ATS engine that needs no key.
"""

import os
import io
import re
import json
from typing import Dict, Any, List, Optional, Tuple


MAX_RESUME_CHARS = 12000
MAX_JD_CHARS = 6000

SKILL_CATALOG: Dict[str, List[str]] = {
    # Languages
    "Python": ["python", "py"],
    "Java": ["java"],
    "JavaScript": ["javascript", "js", "ecmascript", "es6"],
    "TypeScript": ["typescript", "ts"],
    "C++": ["c++", "cpp"],
    "C#": ["c#", "csharp", "c sharp"],
    "Go": ["go", "golang"],
    "Rust": ["rust"],
    "Ruby": ["ruby"],
    "PHP": ["php"],
    "Swift": ["swift"],
    "Kotlin": ["kotlin"],
    "Scala": ["scala"],
    "Dart": ["dart"],
    "SQL": ["sql"],
    "Bash": ["bash", "shell scripting"],
    "PowerShell": ["powershell"],
    "MATLAB": ["matlab"],
    "Solidity": ["solidity"],
    "Perl": ["perl"],
    # Frontend & Mobile
    "React": ["react", "react.js", "reactjs"],
    "Next.js": ["next.js", "nextjs"],
    "Vue.js": ["vue", "vue.js", "vuejs"],
    "Nuxt.js": ["nuxt", "nuxt.js", "nuxtjs"],
    "Angular": ["angular", "angularjs"],
    "Svelte": ["svelte", "sveltekit"],
    "HTML": ["html", "html5"],
    "CSS": ["css", "css3"],
    "Sass": ["sass", "scss"],
    "Tailwind CSS": ["tailwind", "tailwind css", "tailwindcss"],
    "Bootstrap": ["bootstrap"],
    "Redux": ["redux"],
    "Material UI": ["material ui", "mui"],
    "Webpack": ["webpack"],
    "Vite": ["vite"],
    "Flutter": ["flutter"],
    "React Native": ["react native"],
    "iOS": ["ios"],
    "Android": ["android"],
    "UI/UX": ["ui/ux", "ux/ui", "user experience"],
    # Backend & APIs
    "Node.js": ["node.js", "nodejs"],
    "Express.js": ["express", "express.js", "expressjs"],
    "NestJS": ["nestjs", "nest.js"],
    "Django": ["django"],
    "Flask": ["flask"],
    "FastAPI": ["fastapi", "fast api"],
    "Spring Boot": ["spring boot", "springboot"],
    ".NET": [".net", "dotnet", "asp.net"],
    "Laravel": ["laravel"],
    "Ruby on Rails": ["ruby on rails", "rails"],
    "GraphQL": ["graphql", "graph ql"],
    "REST API": ["rest api", "rest apis", "restful", "restful api", "restful apis"],
    "gRPC": ["grpc"],
    "WebSockets": ["websockets", "websocket"],
    "Microservices": ["microservices", "microservice"],
    "Celery": ["celery"],
    # Databases & Storage
    "PostgreSQL": ["postgresql", "postgres", "psql"],
    "MySQL": ["mysql"],
    "SQLite": ["sqlite"],
    "SQL Server": ["sql server", "mssql", "t-sql"],
    "Oracle": ["oracle db", "oracle database", "pl/sql"],
    "MongoDB": ["mongodb", "mongo"],
    "Redis": ["redis"],
    "Elasticsearch": ["elasticsearch", "elastic search", "elk"],
    "Cassandra": ["cassandra"],
    "DynamoDB": ["dynamodb", "dynamo db"],
    "Firebase": ["firebase", "firestore"],
    "Supabase": ["supabase"],
    "Neo4j": ["neo4j"],
    "Snowflake": ["snowflake"],
    "BigQuery": ["bigquery", "big query"],
    # Cloud & DevOps
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure", "microsoft azure"],
    "Google Cloud": ["gcp", "google cloud", "google cloud platform"],
    "Docker": ["docker", "dockerfile"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Helm": ["helm"],
    "Terraform": ["terraform"],
    "Ansible": ["ansible"],
    "Jenkins": ["jenkins"],
    "GitHub Actions": ["github actions"],
    "GitLab CI": ["gitlab ci", "gitlab ci/cd"],
    "CircleCI": ["circleci", "circle ci"],
    "CI/CD": ["ci/cd", "cicd", "ci cd", "continuous integration"],
    "Linux": ["linux"],
    "Nginx": ["nginx"],
    "Apache": ["apache"],
    "Prometheus": ["prometheus"],
    "Grafana": ["grafana"],
    "Datadog": ["datadog"],
    "Sentry": ["sentry"],
    "Serverless": ["serverless"],
    "AWS Lambda": ["aws lambda"],
    "OpenTelemetry": ["opentelemetry", "otel"],
    "CloudFormation": ["cloudformation"],
    # Data Engineering & Analytics
    "Apache Spark": ["spark", "apache spark", "pyspark"],
    "Hadoop": ["hadoop"],
    "Kafka": ["kafka", "apache kafka"],
    "Airflow": ["airflow", "apache airflow"],
    "dbt": ["dbt"],
    "ETL": ["etl", "extract transform load"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "SciPy": ["scipy"],
    "Matplotlib": ["matplotlib"],
    "Seaborn": ["seaborn"],
    "Plotly": ["plotly"],
    "Tableau": ["tableau"],
    "Power BI": ["power bi", "powerbi"],
    "Looker": ["looker"],
    "Excel": ["excel", "microsoft excel"],
    "Databricks": ["databricks"],
    "Redshift": ["redshift", "amazon redshift"],
    # Machine Learning & AI
    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning": ["deep learning", "dl"],
    "NLP": ["nlp", "natural language processing"],
    "LLM": ["llm", "llms", "large language model", "large language models"],
    "Generative AI": ["generative ai", "genai", "gen ai"],
    "RAG": ["rag", "retrieval augmented generation", "retrieval-augmented generation"],
    "Computer Vision": ["computer vision", "opencv"],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"],
    "Keras": ["keras"],
    "scikit-learn": ["scikit-learn", "scikit learn", "sklearn"],
    "XGBoost": ["xgboost"],
    "LightGBM": ["lightgbm"],
    "LangChain": ["langchain"],
    "LlamaIndex": ["llamaindex", "llama index"],
    "Hugging Face": ["hugging face", "huggingface"],
    "OpenAI API": ["openai api", "openai"],
    "Prompt Engineering": ["prompt engineering"],
    "MLOps": ["mlops"],
    "Vector Database": ["vector database", "vector db", "vectordb"],
    "Pinecone": ["pinecone"],
    "ChromaDB": ["chromadb", "chroma db"],
    # Testing, Security & Practices
    "pytest": ["pytest"],
    "Jest": ["jest"],
    "Cypress": ["cypress"],
    "Playwright": ["playwright"],
    "Selenium": ["selenium"],
    "JUnit": ["junit"],
    "Unit Testing": ["unit testing", "unit tests"],
    "Integration Testing": ["integration testing", "integration tests"],
    "TDD": ["tdd", "test-driven development", "test driven development"],
    "Git": ["git"],
    "GitHub": ["github"],
    "GitLab": ["gitlab"],
    "Agile": ["agile"],
    "Scrum": ["scrum"],
    "Kanban": ["kanban"],
    "Jira": ["jira"],
    "OAuth": ["oauth", "oauth2", "oauth 2.0"],
    "JWT": ["jwt", "json web token"],
}

KNOWN_SKILLS: List[str] = [name.lower() for name in SKILL_CATALOG]


SYSTEM_PROMPT = """You are an elite ATS (Applicant Tracking System) Specialist and Senior Technical Recruiter with 15 years of experience.
Analyze the provided candidate resume against the given Job Description.

Return ONLY a valid JSON object matching this exact schema (no markdown, no backticks, no extra text):
{
  "match_score": <integer 0-100>,
  "verdict": "<2-3 sentence overall fit assessment>",
  "strengths": ["<strength 1>", "<strength 2>", "<strength 3>", "<strength 4>"],
  "missing_skills": ["<missing skill 1>", "<missing skill 2>", "<missing skill 3>"],
  "matched_skills": ["<matched skill 1>", "<matched skill 2>", "<matched skill 3>"],
  "improvements": ["<actionable advice 1>", "<actionable advice 2>", "<actionable advice 3>"],
  "ats_tips": ["<ATS formatting tip 1>", "<ATS tip 2>"],
  "bullet_rewrites": [
    {
      "original": "<original weak line or generic bullet>",
      "improved": "<quantified, impact-driven rewritten bullet point tailored to JD>"
    }
  ],
  "hire_recommendation": "<Strong Yes | Yes | Maybe | No>"
}"""


def extract_text_from_file(file_bytes: bytes, file_name: str) -> str:
    """Extract text from PDF, DOCX, TXT, or MD files."""
    ext = file_name.split(".")[-1].lower() if "." in file_name else ""
    
    if ext == "pdf":
        return _extract_from_pdf(file_bytes)
    elif ext in ["docx", "doc"]:
        return _extract_from_docx(file_bytes)
    else:
        # Fallback to plain text / MD / UTF-8
        try:
            return file_bytes.decode("utf-8", errors="ignore").strip()
        except Exception:
            return file_bytes.decode("latin-1", errors="ignore").strip()


def _extract_from_pdf(pdf_bytes: bytes) -> str:
    """Extract text from PDF using pdfplumber with fallback to pypdf."""
    text = ""
    try:
        import pdfplumber
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            pages_text = []
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    pages_text.append(t)
            text = "\n".join(pages_text)
    except Exception:
        text = ""

    if not text.strip():
        try:
            import pypdf
            reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
            pages_text = []
            for page in reader.pages:
                t = page.extract_text()
                if t:
                    pages_text.append(t)
            text = "\n".join(pages_text)
        except Exception as e:
            raise ValueError("Failed to extract text from PDF file.")

    return text.strip()


def _extract_from_docx(docx_bytes: bytes) -> str:
    """Extract text from Word (.docx) files."""
    try:
        import docx
        doc = docx.Document(io.BytesIO(docx_bytes))
        full_text = []
        for para in doc.paragraphs:
            if para.text.strip():
                full_text.append(para.text.strip())
        for table in doc.tables:
            for row in table.rows:
                row_data = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_data:
                    full_text.append(" | ".join(row_data))
        return "\n".join(full_text).strip()
    except Exception:
        raise ValueError("Failed to extract text from Word document.")


def analyze_resume(
    resume_text: str,
    job_description: str,
    api_key: Optional[str] = None,
    provider: str = "Auto-detect"
) -> Dict[str, Any]:
    """
    Analyzes resume against job description.
    Uses LLM analysis if a valid API key is provided.
    Defaults to the built-in Zero-Key ATS Engine if no API key is provided.
    Guarantees API keys are never exposed in outputs, errors, or logs.
    """
    resolved_key = api_key.strip() if api_key else ""
    provider_clean = provider.lower().replace("auto-detect", "auto")

    # If an API key is explicitly supplied, attempt LLM-powered analysis
    if resolved_key:
        try:
            if provider_clean == "groq" or resolved_key.startswith("gsk_"):
                return _analyze_with_groq(resume_text, job_description, resolved_key)
            elif provider_clean == "gemini" or resolved_key.startswith("AIza"):
                return _analyze_with_gemini(resume_text, job_description, resolved_key)
            elif provider_clean == "openai" or resolved_key.startswith("sk-"):
                return _analyze_with_openai(resume_text, job_description, resolved_key)
            else:
                return _analyze_with_groq(resume_text, job_description, resolved_key)
        except Exception:
            # Fall back safely to built-in ATS engine without exposing error traces or API keys
            result = fallback_heuristic_analyzer(resume_text, job_description)
            result["warning"] = "External AI service unavailable or key invalid. Used Built-in Offline ATS Engine instead."
            return result
    else:
        # Zero API Key Mode: Built-in Intelligent ATS Engine
        return fallback_heuristic_analyzer(resume_text, job_description)


def _analyze_with_groq(resume_text: str, job_description: str, api_key: str) -> Dict[str, Any]:
    """Call Groq API."""
    from groq import Groq
    client = Groq(api_key=api_key)
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"RESUME:\n{resume_text[:MAX_RESUME_CHARS]}\n\nJOB DESCRIPTION:\n{job_description[:MAX_JD_CHARS]}"
            }
        ],
        temperature=0.2,
        max_tokens=2000,
    )
    
    raw = response.choices[0].message.content.strip()
    return _parse_json_response(raw)


def _analyze_with_gemini(resume_text: str, job_description: str, api_key: str) -> Dict[str, Any]:
    """Call Gemini API."""
    from google import genai
    client = genai.Client(api_key=api_key)
    
    prompt = f"{SYSTEM_PROMPT}\n\nRESUME:\n{resume_text[:MAX_RESUME_CHARS]}\n\nJOB DESCRIPTION:\n{job_description[:MAX_JD_CHARS]}"
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return _parse_json_response(response.text)


def _analyze_with_openai(resume_text: str, job_description: str, api_key: str) -> Dict[str, Any]:
    """Call OpenAI API."""
    import requests
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"RESUME:\n{resume_text[:MAX_RESUME_CHARS]}\n\nJOB DESCRIPTION:\n{job_description[:MAX_JD_CHARS]}"}
        ],
        "temperature": 0.2
    }
    res = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload, timeout=30)
    res.raise_for_status()
    raw = res.json()["choices"][0]["message"]["content"]
    return _parse_json_response(raw)


def _parse_json_response(raw_text: str) -> Dict[str, Any]:
    """Clean markdown formatting and parse JSON safely."""
    cleaned = raw_text.replace("```json", "").replace("```", "").strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(0)
    return json.loads(cleaned)


def _has_term(text: str, term: str) -> bool:
    """True if `term` appears in `text` as a whole word/phrase (so 'go' does not match 'good' and 'js' does not match 'node.js')."""
    pattern = r"(?<![a-z0-9+#.])" + re.escape(term) + r"(?![a-z0-9+#])"
    return re.search(pattern, text) is not None


def _has_skill(text: str, aliases: List[str]) -> bool:
    """True if any alias for a skill appears in `text` as a whole word/phrase."""
    return any(_has_term(text, alias) for alias in aliases)


def fallback_heuristic_analyzer(resume_text: str, job_description: str) -> Dict[str, Any]:
    """
    Built-in rule-based ATS check. Runs locally, no API key, no network.

    It is NOT an AI model. It looks for known skill keywords from the job
    description in the resume, checks for contact details, standard section
    headings and numbers (metrics), and combines them into a rough score
    (65% keyword match, 35% format checks). Results are deterministic.
    """
    r_lower = resume_text.lower()
    j_lower = job_description.lower()

    words_jd = re.findall(r"\b[a-zA-Z0-9\+#\.-]{3,25}\b", j_lower)
    common_stop_words = {
        "and", "the", "for", "with", "that", "this", "from", "have", "you", "will",
        "are", "your", "our", "work", "team", "years", "experience", "looking",
        "role", "ability", "skills", "must", "plus", "working", "strong",
        "about", "what", "where", "when", "more", "other", "their", "them", "been"
    }
    # Keep first-seen order and drop duplicates so results are the same on every run.
    keywords_jd = []
    for w in words_jd:
        if w not in common_stop_words and not w.isdigit() and w not in keywords_jd:
            keywords_jd.append(w)

    jd_skills = [
        (name, aliases)
        for name, aliases in SKILL_CATALOG.items()
        if _has_skill(j_lower, aliases)
    ]

    if jd_skills:
        matched_skills = [name for name, aliases in jd_skills if _has_skill(r_lower, aliases)]
        missing_skills = [name for name, aliases in jd_skills if not _has_skill(r_lower, aliases)]
    else:
        fallback_keywords = keywords_jd[:15]
        matched_skills = [kw.title() for kw in fallback_keywords if _has_term(r_lower, kw)]
        missing_skills = [kw.title() for kw in fallback_keywords if not _has_term(r_lower, kw)]

    total_target_skills = len(matched_skills) + len(missing_skills)
    match_ratio = len(matched_skills) / max(total_target_skills, 1)
    keyword_score = min(int(match_ratio * 100), 100)

    format_score = 0
    ats_tips = []

    has_email = bool(re.search(r"[\w\.-]+@[\w\.-]+\.\w+", resume_text))
    has_phone = bool(re.search(r"(\+\d{1,3}[\s-]?)?\(?\d{3}\)?[\s-]?\d{3}[\s-]?\d{4}", resume_text))
    has_linkedin = "linkedin.com" in r_lower or "github.com" in r_lower

    if has_email and (has_phone or has_linkedin):
        format_score += 25
    else:
        ats_tips.append("Include full contact details (email, phone number, LinkedIn/GitHub URL) at the top.")

    sections = ["experience", "education", "skills", "projects"]
    found_sections = [s for s in sections if _has_term(r_lower, s)]
    format_score += len(found_sections) * 15
    if len(found_sections) < 4:
        missing_sec = [s.title() for s in sections if s not in found_sections]
        ats_tips.append(f"Add standard ATS section headers: {', '.join(missing_sec)}.")

    metrics = re.findall(r"\b\d+%|\$\d+|\b\d+\+|\b\d+x\b", resume_text)
    if len(metrics) >= 2:
        format_score += 15
    else:
        ats_tips.append("Quantify achievements using metrics (e.g., 'increased speed by 40%', 'managed $50k budget').")

    final_score = int(0.65 * keyword_score + 0.35 * format_score)
    final_score = max(min(final_score, 98), 25)

    if final_score >= 80:
        hire_rec = "Strong Yes"
        verdict = f"Strong keyword alignment. Matched {len(matched_skills)} of {total_target_skills} skills found in the job description."
    elif final_score >= 65:
        hire_rec = "Yes"
        verdict = f"Good keyword match (score {final_score}/100). Adding the missing skills, where true, could raise it."
    elif final_score >= 45:
        hire_rec = "Maybe"
        verdict = f"Moderate match (score {final_score}/100). Keywords such as {', '.join(missing_skills[:3]) or 'several from the job description'} are missing or need clearer emphasis."
    else:
        hire_rec = "No"
        verdict = f"Low keyword match (score {final_score}/100). Many keywords from the job description do not appear in the resume."

    strengths = []
    if matched_skills:
        strengths.append(f"Resume mentions these skills from the job description: {', '.join(matched_skills[:4])}.")
    if metrics:
        strengths.append("Includes numbers/metrics.")
    if "experience" in found_sections:
        strengths.append("Has an Experience section.")
    if not strengths:
        strengths.append("Readable text was extracted from the resume.")

    improvements = []
    if missing_skills:
        improvements.append(f"If you really have them, add these keywords to your skills and experience sections: {', '.join(missing_skills[:5])}.")
    if len(metrics) < 2:
        improvements.append("Add measurable results (%, $, scale, team size) to your bullet points.")
    improvements.append("Tailor your summary to the job title and the main requirements in the job description.")

    # Offline mode cannot rewrite bullets with AI. Point at real weak bullets in the resume
    # and tell the user how to improve them, without inventing numbers.
    bullet_rewrites = []
    for line in resume_text.splitlines():
        stripped = line.strip()
        if stripped[:1] in "-*\u2022" and len(stripped) > 25 and not re.search(r"\d", stripped):
            bullet_rewrites.append({
                "original": stripped.lstrip("-*\u2022 ").strip(),
                "improved": "No AI rewrite in offline mode. Add a real measurable result to this bullet, "
                            "e.g. 'Built X using Y, which reduced Z by N%' (use your own numbers).",
            })
        if len(bullet_rewrites) == 3:
            break
    if not bullet_rewrites:
        bullet_rewrites.append({
            "original": "(no bullet without numbers found)",
            "improved": "Add your Groq/Gemini/OpenAI key in Advanced AI Settings for AI-written bullet rewrites.",
        })

    return {
        "match_score": final_score,
        "verdict": verdict,
        "strengths": strengths,
        "missing_skills": missing_skills,
        "matched_skills": matched_skills,
        "improvements": improvements,
        "ats_tips": ats_tips or ["Use standard fonts and avoid tables/images that confuse ATS scanners."],
        "bullet_rewrites": bullet_rewrites,
        "hire_recommendation": hire_rec
    }
