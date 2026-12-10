"""
Resume upload validation, text extraction, PII sanitization, and structured
skill/project analysis for AI Interviewer – Jordan.

Supports PDF and DOCX resumes using standard Streamlit Cloud libraries (pypdf /
python-docx) with pure-Python stdlib fallbacks so local offline execution
remains reliable without requiring heavyweight binary dependencies.
"""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile
import zlib
from typing import Any


MAX_RESUME_SIZE_BYTES = 5 * 1024 * 1024
ALLOWED_RESUME_EXTENSIONS = ("pdf", "docx")


class ResumeServiceError(Exception):
    """Base error for resume validation, extraction, or parsing failures."""


class ResumeValidationError(ResumeServiceError):
    """Raised when an uploaded resume fails type or size validation."""


class ResumeExtractionError(ResumeServiceError):
    """Raised when no readable text can be extracted from a resume file."""


PROGRAMMING_LANGUAGES: tuple[str, ...] = (
    "Python", "Java", "JavaScript", "TypeScript", "C++", "C#", "C",
    "Go", "Rust", "SQL", "HTML", "CSS", "PHP", "Ruby", "Kotlin",
    "Swift", "R", "Scala", "Dart", "MATLAB", "Bash", "Shell",
    "PowerShell",
)

TECHNICAL_SKILLS: tuple[str, ...] = (
    "React", "Next.js", "Angular", "Vue", "Node.js", "Express",
    "Django", "Flask", "FastAPI", "Spring Boot", "Spring",
    "Hibernate", "ASP.NET", "Streamlit", "Tailwind CSS", "Bootstrap",
    "GraphQL", "REST API", "Microservices", "PostgreSQL", "MySQL",
    "SQLite", "MongoDB", "Redis", "Oracle", "Pandas", "NumPy",
    "Scikit-learn", "PyTorch", "TensorFlow", "Keras", "LangChain",
    "OpenAI", "Gemini", "Hugging Face", "NLP", "Computer Vision",
    "Machine Learning", "Deep Learning", "RAG", "LLM", "Power BI",
    "Tableau", "Excel", "Apache Spark", "Hadoop", "Airflow", "ETL",
    "A/B Testing", "Statistics", "Data Visualization", "Docker",
    "Kubernetes", "AWS", "Azure", "GCP", "Terraform", "Git",
    "GitHub", "CI/CD", "Linux", "Pytest", "JUnit", "Selenium",
)

SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "skills": (
        "skills", "technical skills", "core competencies",
        "technologies", "tech stack", "tools & technologies",
        "programming languages",
    ),
    "projects": (
        "projects", "academic projects", "personal projects",
        "key projects", "selected projects", "project experience",
    ),
    "education": (
        "education", "academic background",
        "academic qualifications", "qualifications",
    ),
    "certifications": (
        "certifications", "certificates",
        "licenses & certifications", "licenses and certifications",
        "courses & certifications",
    ),
    "experience": (
        "experience", "work experience", "professional experience",
        "employment history", "internships", "internship experience",
    ),
}

OTHER_SECTION_HEADERS: tuple[str, ...] = (
    "summary", "professional summary", "objective", "career objective",
    "profile", "about me", "achievements", "awards", "honors",
    "publications", "extracurricular", "activities", "interests",
    "hobbies", "languages", "references", "declaration",
)

_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_PHONE_RE = re.compile(
    r"(?:(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]?"
    r"\d{3,4}[\s.-]?\d{3,4})"
)
_CONTACT_LABEL_RE = re.compile(
    r"^\s*(?:address|home address|permanent address|current address|location|city|"
    r"phone|mobile|tel|telephone|contact|email|e-mail|dob|date of birth|gender|"
    r"marital status|nationality|linkedin|github)\s*[:\-]",
    re.IGNORECASE,
)
_STREET_ADDRESS_RE = re.compile(
    r"\b\d{1,5}\s+[A-Za-z0-9.,\s]{2,40}\b(?:street|st\.?|avenue|ave\.?|road|rd\.?|"
    r"lane|ln\.?|drive|dr\.?|boulevard|blvd\.?|nagar|colony|sector|apt|apartment|suite)\b",
    re.IGNORECASE,
)


def validate_resume_file(filename: str, file_bytes: bytes) -> str:
    """Validate uploaded resume filename extension and size."""
    clean_name = str(filename or "").strip()

    if "." not in clean_name:
        raise ResumeValidationError(
            "Invalid file name. Please upload a PDF (.pdf) or Word (.docx) resume."
        )

    ext = clean_name.rsplit(".", 1)[-1].lower()

    if ext not in ALLOWED_RESUME_EXTENSIONS:
        raise ResumeValidationError(
            f"Unsupported file format '.{ext}'. "
            "Only PDF (.pdf) and DOCX (.docx) files are supported."
        )

    if not file_bytes:
        raise ResumeValidationError(
            "The uploaded resume file is empty. Please choose a valid PDF or DOCX file."
        )

    if len(file_bytes) > MAX_RESUME_SIZE_BYTES:
        size_mb = len(file_bytes) / (1024 * 1024)
        raise ResumeValidationError(
            f"Resume file is too large ({size_mb:.1f} MB). "
            "Maximum allowed size is 5 MB."
        )

    return ext


def _decode_pdf_literal_string(raw: bytes) -> str:
    """Decode a PDF literal string (...) handling basic escapes."""
    out = bytearray()
    i = 0
    n = len(raw)

    while i < n:
        ch = raw[i]

        if ch == 92 and i + 1 < n:
            nxt = raw[i + 1]

            escape_map = {
                ord("n"): 10,
                ord("r"): 13,
                ord("t"): 9,
                ord("b"): 8,
                ord("f"): 12,
                ord("("): 40,
                ord(")"): 41,
                ord("\\"): 92,
            }

            if nxt in escape_map:
                out.append(escape_map[nxt])
                i += 2
                continue

            if 48 <= nxt <= 55:
                oct_digits = raw[i + 1:i + 4]
                oct_str = "".join(
                    chr(b) for b in oct_digits if 48 <= b <= 55
                )

                if oct_str:
                    out.append(int(oct_str, 8) & 0xFF)
                    i += 1 + len(oct_str)
                    continue

        out.append(ch)
        i += 1

    return out.decode("latin-1", errors="ignore")


def _extract_pdf_text_fallback(file_bytes: bytes) -> str:
    """Pure-Python fallback for text-based PDFs."""
    chunks: list[bytes] = [file_bytes]

    for match in re.finditer(
        rb"stream\r?\n(.*?)\r?\nendstream",
        file_bytes,
        re.DOTALL,
    ):
        stream_data = match.group(1)

        try:
            chunks.append(zlib.decompress(stream_data))
        except zlib.error:
            chunks.append(stream_data)

    extracted_lines: list[str] = []
    literal_re = re.compile(rb"\((?:\\.|[^\\()])*\)")

    for chunk in chunks:
        for tj_array in re.finditer(
            rb"\[(.*?)\]\s*TJ",
            chunk,
            re.DOTALL,
        ):
            parts = [
                _decode_pdf_literal_string(m.group(0)[1:-1])
                for m in literal_re.finditer(tj_array.group(1))
            ]

            line = "".join(parts).strip()

            if line:
                extracted_lines.append(line)

        for tj_single in re.finditer(
            rb"(\((?:\\.|[^\\()])*\))\s*(?:Tj|'|\" )",
            chunk,
        ):
            text_val = _decode_pdf_literal_string(
                tj_single.group(1)[1:-1]
            ).strip()

            if text_val:
                extracted_lines.append(text_val)

    return "\n".join(extracted_lines)


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract readable text from PDF.

    Tries pypdf first, then PyPDF2, then the pure-Python fallback.
    """
    if not file_bytes.lstrip().startswith(b"%PDF"):
        raise ResumeExtractionError(
            "This file does not appear to be a valid PDF document."
        )

    text_parts: list[str] = []
    extraction_errors: list[str] = []

    # Method 1: Try pypdf.
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(file_bytes))

        if reader.is_encrypted:
            result = reader.decrypt("")

            if not result:
                raise ResumeExtractionError(
                    "This PDF is password-protected. "
                    "Please upload an unlocked PDF."
                )

        for page in reader.pages:
            page_text = page.extract_text() or ""

            if page_text.strip():
                text_parts.append(page_text)

    except ImportError:
        pass
    except ResumeExtractionError:
        raise
    except Exception as exc:
        extraction_errors.append(str(exc))

    # Method 2: Try PyPDF2 if pypdf returned no readable text.
    if not any(part.strip() for part in text_parts):
        try:
            from PyPDF2 import PdfReader

            reader = PdfReader(io.BytesIO(file_bytes))

            if reader.is_encrypted:
                reader.decrypt("")

            for page in reader.pages:
                page_text = page.extract_text() or ""

                if page_text.strip():
                    text_parts.append(page_text)

        except ImportError:
            pass
        except Exception as exc:
            extraction_errors.append(str(exc))

    # Method 3: Try the pure-Python fallback.
    if not any(part.strip() for part in text_parts):
        fallback_text = _extract_pdf_text_fallback(file_bytes)

        if fallback_text.strip():
            text_parts.append(fallback_text)

    combined = "\n".join(text_parts).strip()
    alnum_count = sum(1 for ch in combined if ch.isalnum())

    if alnum_count < 25:
        detail = (
            f" Extraction details: {'; '.join(extraction_errors[:2])}"
            if extraction_errors else ""
        )

        raise ResumeExtractionError(
            "Unable to extract readable text from this PDF. "
            "Please try saving it again as a PDF or upload a DOCX file."
            + detail
        )

    return combined


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract readable text from a DOCX archive (paragraphs and tables)."""
    paragraphs: list[str] = []

    try:
        import docx

        document = docx.Document(io.BytesIO(file_bytes))

        for para in document.paragraphs:
            if para.text and para.text.strip():
                paragraphs.append(para.text.strip())

        for table in document.tables:
            for row in table.rows:
                row_cells = [
                    cell.text.strip()
                    for cell in row.cells
                    if cell.text and cell.text.strip()
                ]

                if row_cells:
                    paragraphs.append(" | ".join(row_cells))

    except ImportError:
        try:
            with zipfile.ZipFile(io.BytesIO(file_bytes)) as archive:
                if "word/document.xml" not in archive.namelist():
                    raise ResumeExtractionError(
                        "Invalid DOCX structure: word/document.xml is missing."
                    )

                xml_bytes = archive.read("word/document.xml")

        except zipfile.BadZipFile as exc:
            raise ResumeExtractionError(
                "This DOCX file appears corrupted or invalid."
            ) from exc

        try:
            root = ET.fromstring(xml_bytes)

        except ET.ParseError as exc:
            raise ResumeExtractionError(
                "Unable to parse the XML content of this DOCX file."
            ) from exc

        ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

        for p_elem in root.iter(f"{ns}p"):
            texts = [
                t.text for t in p_elem.iter(f"{ns}t") if t.text
            ]

            line = "".join(texts).strip()

            if line:
                paragraphs.append(line)

    except ResumeExtractionError:
        raise
    except Exception as exc:
        raise ResumeExtractionError(
            f"Unable to read this DOCX file: {exc}"
        ) from exc

    combined = "\n".join(paragraphs).strip()
    alnum_count = sum(1 for ch in combined if ch.isalnum())

    if alnum_count < 25:
        raise ResumeExtractionError(
            "No readable text was found in this DOCX file. "
            "Please upload another resume or continue without a resume."
        )

    return combined


def extract_resume_text(filename: str, file_bytes: bytes) -> str:
    """Validate and extract readable text from an uploaded PDF or DOCX resume."""
    ext = validate_resume_file(filename, file_bytes)

    if ext == "pdf":
        return extract_text_from_pdf(file_bytes)

    return extract_text_from_docx(file_bytes)


def sanitize_resume_text(raw_text: str) -> str:
    """Remove unnecessary personal contact information."""
    cleaned_lines: list[str] = []

    for raw_line in (raw_text or "").splitlines():
        line = raw_line.strip()

        if not line:
            continue

        if _CONTACT_LABEL_RE.match(line):
            continue

        line = _EMAIL_RE.sub("", line)
        line = _URL_RE.sub("", line)
        line = _STREET_ADDRESS_RE.sub("", line)

        def _strip_phone(match: re.Match[str]) -> str:
            digits = sum(
                1 for c in match.group(0) if c.isdigit()
            )

            return "" if digits >= 9 else match.group(0)

        line = _PHONE_RE.sub(_strip_phone, line)
        line = re.sub(r"[|,•·]+\s*$", "", line)
        line = re.sub(r"^\s*[|,•·]+", "", line)
        line = re.sub(r"\s{2,}", " ", line).strip()

        if line and sum(1 for c in line if c.isalnum()) >= 2:
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def _match_keywords(
    text: str,
    candidates: tuple[str, ...],
) -> list[str]:
    """Match technical keywords accurately against resume text."""
    found: list[str] = []
    lowered = text.lower()

    for term in candidates:
        escaped = re.escape(term.lower())

        pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9+#])"

        if re.search(pattern, lowered):
            found.append(term)

    return found


def _classify_header(line: str) -> str | None:
    """Return canonical section name if line looks like a resume heading."""
    normalized = re.sub(
        r"[:\-–—•|]+$",
        "",
        line.strip(),
    ).strip().lower()

    if not normalized or len(normalized) > 45:
        return None

    for section, aliases in SECTION_ALIASES.items():
        if normalized in aliases:
            return section

    if normalized in OTHER_SECTION_HEADERS:
        return "other"

    return None


def _split_sections(sanitized_text: str) -> dict[str, list[str]]:
    """Group resume lines under detected section headings."""
    sections: dict[str, list[str]] = {
        key: [] for key in SECTION_ALIASES
    }

    current_section: str | None = None

    for line in sanitized_text.splitlines():
        stripped = line.strip()

        if not stripped:
            continue

        header = _classify_header(stripped)

        if header is not None:
            current_section = (
                None if header == "other" else header
            )
            continue

        inline_match = re.match(
            r"^([A-Za-z &/]{3,30}):\s+(.+)$",
            stripped,
        )

        if inline_match:
            inline_header = _classify_header(
                inline_match.group(1)
            )

            if inline_header and inline_header != "other":
                sections[inline_header].append(
                    inline_match.group(2).strip()
                )

                current_section = inline_header
                continue

        if current_section in sections:
            sections[current_section].append(stripped)

    return sections


def _clean_section_items(
    lines: list[str],
    max_items: int = 5,
    max_chars: int = 180,
) -> list[str]:
    """Compact section lines into concise, non-empty highlights."""
    items: list[str] = []

    for raw in lines:
        cleaned = re.sub(
            r"^[\-\*•▪◦]+\s*",
            "",
            raw,
        ).strip()

        if not cleaned or len(cleaned) < 3:
            continue

        if len(cleaned) > max_chars:
            cleaned = cleaned[:max_chars - 3].rstrip() + "..."

        if cleaned not in items:
            items.append(cleaned)

        if len(items) >= max_items:
            break

    return items


def analyze_resume_text(
    raw_text: str,
    filename: str = "",
) -> dict[str, Any]:
    """
    Analyze extracted resume text into PII-sanitized structured categories.

    Identifies programming languages, technical skills, projects, education,
    certifications, and work/internship experience without inventing details.
    """
    sanitized = sanitize_resume_text(raw_text)

    if not sanitized.strip():
        raise ResumeExtractionError(
            "No usable career or technical information remained "
            "after reading this resume."
        )

    sections = _split_sections(sanitized)

    programming_languages = _match_keywords(
        sanitized,
        PROGRAMMING_LANGUAGES,
    )

    technical_skills = _match_keywords(
        sanitized,
        TECHNICAL_SKILLS,
    )

    # Supplement technical skills with explicit items under Skills.
    for skill_line in sections["skills"]:
        for token in re.split(r"[,;|/]+", skill_line):
            item = token.strip(" .:-•*")

            if (
                2 <= len(item) <= 35
                and item not in programming_languages
                and item not in technical_skills
                and not any(
                    item.lower() == existing.lower()
                    for existing in (
                        programming_languages + technical_skills
                    )
                )
            ):
                technical_skills.append(item)

            if len(technical_skills) >= 18:
                break

    projects = _clean_section_items(
        sections["projects"],
        max_items=5,
    )

    education = _clean_section_items(
        sections["education"],
        max_items=4,
    )

    certifications = _clean_section_items(
        sections["certifications"],
        max_items=4,
    )

    experience = _clean_section_items(
        sections["experience"],
        max_items=5,
    )

    excerpt_lines = _clean_section_items(
        sanitized.splitlines(),
        max_items=8,
        max_chars=160,
    )

    has_structured = any(
        (
            programming_languages,
            technical_skills,
            projects,
            education,
            certifications,
            experience,
        )
    )

    return {
        "filename": filename,
        "programming_languages": programming_languages,
        "technical_skills": technical_skills,
        "projects": projects,
        "education": education,
        "certifications": certifications,
        "experience": experience,
        "sanitized_excerpt": (
            "" if has_structured else "\n".join(excerpt_lines)
        ),
    }


def process_resume_upload(
    filename: str,
    file_bytes: bytes,
) -> dict[str, Any]:
    """Validate, extract, sanitize, and structure an uploaded resume."""
    raw_text = extract_resume_text(filename, file_bytes)

    return analyze_resume_text(
        raw_text,
        filename=filename,
    )


def format_resume_context(
    resume_profile: dict[str, Any] | None,
) -> str:
    """Format a structured, PII-free resume profile for AI prompts."""
    if not isinstance(resume_profile, dict) or not resume_profile:
        return ""

    parts: list[str] = []

    if resume_profile.get("programming_languages"):
        parts.append(
            "Programming Languages: "
            + ", ".join(resume_profile["programming_languages"])
        )

    if resume_profile.get("technical_skills"):
        parts.append(
            "Technical Skills & Tools: "
            + ", ".join(resume_profile["technical_skills"])
        )

    if resume_profile.get("projects"):
        parts.append(
            "Projects:\n- "
            + "\n- ".join(resume_profile["projects"])
        )

    if resume_profile.get("experience"):
        parts.append(
            "Work / Internship Experience:\n- "
            + "\n- ".join(resume_profile["experience"])
        )

    if resume_profile.get("education"):
        parts.append(
            "Education:\n- "
            + "\n- ".join(resume_profile["education"])
        )

    if resume_profile.get("certifications"):
        parts.append(
            "Certifications:\n- "
            + "\n- ".join(resume_profile["certifications"])
        )

    if not parts and resume_profile.get("sanitized_excerpt"):
        parts.append(
            "Resume Highlights:\n"
            + str(resume_profile["sanitized_excerpt"])
        )

    return "\n".join(parts).strip()