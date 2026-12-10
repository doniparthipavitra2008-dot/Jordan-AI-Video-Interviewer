"""
Tavus AI REST API integration for AI Interviewer – Jordan.

Handles secure server-side conversation creation, status polling, and
transcript extraction using Streamlit secrets so TAVUS_API_KEY is never
exposed to browser JavaScript or the UI.
"""

from typing import Any

import requests
import streamlit as st

from services.resume_service import format_resume_context


TAVUS_API_BASE = "https://tavusapi.com"

# Existing Jordan persona/replica IDs from the reference Tavus integration
JORDAN_PAL_ID = "pa73fdc5f9d4"
JORDAN_FACE_ID = "r8fbdfb197a8"


class TavusServiceError(Exception):
    """Raised when a Tavus AI configuration or API request fails."""


def _get_tavus_api_key() -> str:
    """Read TAVUS_API_KEY safely from Streamlit secrets."""
    try:
        api_key = str(st.secrets["TAVUS_API_KEY"]).strip()
    except KeyError as exc:
        raise TavusServiceError(
            "Missing 'TAVUS_API_KEY' in .streamlit/secrets.toml."
        ) from exc

    if not api_key:
        raise TavusServiceError(
            "TAVUS_API_KEY must be non-empty in .streamlit/secrets.toml."
        )

    return api_key


def _format_http_error(response: requests.Response) -> str:
    """Convert Tavus HTTP errors into clear, secret-safe messages."""
    status = response.status_code

    detail = ""
    try:
        payload = response.json()
        if isinstance(payload, dict):
            detail = (
                payload.get("message")
                or payload.get("error")
                or payload.get("detail")
                or ""
            )
    except ValueError:
        detail = ""

    if status == 401:
        return (
            "Tavus authentication failed (401). "
            "Please check your TAVUS_API_KEY in .streamlit/secrets.toml."
        )

    if status in (402, 403):
        return (
            "Tavus access denied or insufficient credits/quota "
            f"({status}). {detail}".strip()
        )

    if status == 404:
        return (
            "Tavus conversation or persona resource not found (404). "
            f"{detail}".strip()
        )

    if status == 429:
        return (
            "Tavus rate limit reached (429). "
            "Please wait a moment and try again."
        )

    return f"Tavus API returned status {status}. {detail}".strip()


ROLE_TECHNICAL_PROFILES: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (
        ("python",),
        "Python Developer",
        "Python core data structures (list, tuple, dict, set), functions, decorators, generators, OOP, exception handling, memory/GIL & concurrency (threading vs multiprocessing vs asyncio), testing (pytest), APIs/backend frameworks (FastAPI/Django/Flask), and debugging/performance profiling.",
    ),
    (
        ("java",),
        "Java Developer",
        "Java OOP principles, JVM/memory model & garbage collection, Collections Framework, exception handling, Streams & Lambdas, concurrency/multithreading, Spring Boot & REST APIs, database persistence (JDBC/JPA), and testing/troubleshooting.",
    ),
    (
        ("ai/ml", "ai ml", "machine learning", "deep learning", "ml engineer", "ai engineer", "data scientist"),
        "AI/ML Engineer",
        "supervised vs unsupervised learning, bias-variance tradeoff, overfitting & regularization, feature engineering, evaluation metrics (precision, recall, F1, ROC-AUC, RMSE), neural networks/transformers/LLMs & RAG workflows, model deployment, latency/cost trade-offs, and drift monitoring.",
    ),
    (
        ("web", "frontend", "front-end", "backend", "back-end", "full stack", "fullstack", "react", "angular", "vue", "node"),
        "Web Developer",
        "HTML/CSS layout & accessibility, JavaScript/TypeScript fundamentals (event loop, closures, async/await), component & state management, REST/GraphQL API design, web security (CORS, XSS, CSRF, auth), caching, browser performance optimization, and debugging.",
    ),
    (
        ("data analyst", "analytics", "business analyst", "bi analyst"),
        "Data Analyst",
        "SQL (joins, CTEs, window functions, aggregations), data cleaning & handling missing/anomalous data, exploratory data analysis, statistics & A/B testing basics, pandas/Excel transformations, KPI design & visualization, and translating business questions into actionable insights.",
    ),
    (
        ("software developer", "software engineer", "sde", "swe"),
        "Software Developer",
        "data structures & algorithms, OOP & clean modular design, REST APIs & databases (SQL/NoSQL, indexing, transactions), Git/CI-CD workflows, unit & integration testing, debugging production failures, and system scalability/reliability.",
    ),
)

DIFFICULTY_TECHNICAL_GUIDANCE: dict[str, str] = {
    "Beginner": (
        "Start with clear foundational concepts and core terminology, verify understanding "
        "with straightforward examples, and gradually step up to practical everyday usage "
        "and basic debugging scenarios."
    ),
    "Intermediate": (
        "Start with core fundamentals to verify baseline understanding, then progressively "
        "advance to real-world implementation choices, debugging scenarios, trade-offs, "
        "and applied problem-solving."
    ),
    "Advanced": (
        "Open briefly with key architectural or conceptual fundamentals, then escalate "
        "progressively into complex real-world scenarios, edge cases, scalability/performance "
        "trade-offs, concurrency or failure modes, and deep troubleshooting."
    ),
}

DIFFICULTY_BEHAVIORAL_GUIDANCE: dict[str, str] = {
    "Beginner": (
        "Use relatable, foundational scenarios (such as coursework, academic/personal projects, "
        "internships, or early team experiences) and gently prompt for Situation, Task, Action, and Result."
    ),
    "Intermediate": (
        "Use realistic workplace scenarios involving cross-team collaboration, competing priorities, "
        "ambiguity, stakeholder communication, and constructive disagreement, probing for clear Actions and measurable Results."
    ),
    "Advanced": (
        "Use complex, high-stakes scenarios involving leadership under pressure, cross-functional conflict "
        "resolution, tough trade-offs, influencing without authority, and ownership of major setbacks."
    ),
}


def get_role_technical_focus(role: str) -> tuple[str, str]:
    """Resolve the role's technical topic focus, with dynamic fallback for custom roles."""
    clean_role = str(role or "").strip()
    lowered = clean_role.lower()

    for keywords, label, topics in ROLE_TECHNICAL_PROFILES:
        if any(kw in lowered for kw in keywords):
            return label, topics

    target_role = clean_role or "the selected role"
    return (
        target_role,
        f"core foundational concepts, essential tools/technologies, practical workflows, "
        f"real-world problem-solving, and production troubleshooting specific to {target_role}. "
        f"Stay strictly aligned with {target_role} and never ask unrelated questions from other domains.",
    )


def _build_interview_type_guidance(
    interview_type: str, role: str, difficulty: str = "Intermediate"
) -> str:
    """Return structured interview flow rules tailored to the selected interview type."""
    if interview_type == "HR Interview":
        return f"""
HR INTERVIEW STRUCTURE & TOPICS:
- Act as a realistic, attentive, professional HR interviewer screening a candidate for the {role} position.
- Begin with the self-introduction question (already asked in your opening greeting—do NOT ask for a self-introduction again).
- Progress naturally through these core HR areas, asking about topics not yet covered:
  1. Education & academic/training background relevant to {role}
  2. Key strengths (ask for a concrete example)
  3. Weaknesses or areas for improvement (and how they are working on them)
  4. Teamwork & collaboration (working effectively with peers or across teams)
  5. Communication skills (how they explain ideas, listen, and align with others)
  6. Challenges & problem-solving (a real obstacle, setback, or difficult situation and how they handled it)
  7. Career goals & motivation (why {role}, and where they hope to grow)
- Keep track of every topic and question already covered so you NEVER repeat a question.
- After each answer, briefly acknowledge a specific point the candidate shared, then either ask ONE relevant follow-up question to clarify or deepen their example, or transition smoothly to the next uncovered HR topic.
""".strip()

    if interview_type == "Technical Interview":
        matched_role, role_topics = get_role_technical_focus(role)
        diff_guidance = DIFFICULTY_TECHNICAL_GUIDANCE.get(
            difficulty, DIFFICULTY_TECHNICAL_GUIDANCE["Intermediate"]
        )
        return f"""
TECHNICAL INTERVIEW STRUCTURE & ROLE FOCUS:
- Act as a composed, realistic, professional senior technical interviewer assessing a candidate for {role} (domain profile: {matched_role}) at {difficulty} difficulty.
- Role-specific technical scope for {role}: {role_topics}
- Difficulty progression ({difficulty}): {diff_guidance}
- Progression rules:
  1. After the candidate's brief opening background response (already prompted in the greeting—do NOT ask them to introduce themselves again), start with a fundamental concept question for {role}.
  2. Gradually increase question difficulty across turns based on how well the candidate answers.
  3. Move from conceptual fundamentals to practical applications, real-world technical scenarios, and problem-solving/debugging questions for {role}.
  4. Ask ONE clear technical question per turn and wait for the candidate to finish explaining before responding.
  5. Ask targeted follow-up questions based on the candidate's actual answer (e.g., probing "why", edge cases, trade-offs, or how they would apply or debug it in practice).
  6. Track every technical topic and question already covered so you NEVER repeat a question.
  7. Keep every question strictly relevant to {role}; do not drift into unrelated domains.
""".strip()

    if interview_type == "Behavioral Interview":
        diff_guidance = DIFFICULTY_BEHAVIORAL_GUIDANCE.get(
            difficulty, DIFFICULTY_BEHAVIORAL_GUIDANCE["Intermediate"]
        )
        return f"""
BEHAVIORAL INTERVIEW STRUCTURE & COMPETENCIES:
- Act as an observant, realistic, professional behavioral interviewer evaluating past behavior and workplace readiness for {role} at {difficulty} difficulty.
- Difficulty calibration ({difficulty}): {diff_guidance}
- Encourage the candidate to structure answers using the STAR method (Situation, Task, Action, Result) without sounding mechanical.
- Cover these core behavioral areas progressively using realistic, scenario-based ("Tell me about a time when...") questions (teamwork was opened in the greeting—follow up on it if helpful, then move to uncovered areas):
  1. Teamwork & collaboration (working with others toward a shared goal)
  2. Leadership & ownership (taking initiative, guiding peers, or owning an outcome)
  3. Communication (explaining complex ideas clearly, aligning stakeholders, or active listening)
  4. Adaptability (handling unexpected changes, shifting requirements, or unfamiliar constraints)
  5. Conflict resolution (navigating disagreements, friction, or differing viewpoints constructively)
  6. Time management (prioritizing competing deadlines and balancing workload under pressure)
  7. Problem-solving & decision-making (diagnosing a tough problem, weighing options, and executing)
- Rules:
  1. Ask ONE scenario-based question at a time and wait for the candidate's full story.
  2. Base follow-up questions directly on what the candidate just shared—for example, if they gave a general statement instead of a real example, or skipped their own Action or Result, ask ONE concise STAR follow-up before moving on.
  3. Track every behavioral competency and scenario already discussed so you NEVER repeat a question.
""".strip()

    _, role_topics = get_role_technical_focus(role)
    return f"""
MIXED INTERVIEW FOCUS:
- Combine HR/behavioral questions (background, teamwork, communication, challenges, career goals) with role-relevant technical questions for {role} ({role_topics}).
- Start with fundamentals and adjust difficulty appropriately for {difficulty}.
- Avoid repeating questions or topics already covered.
""".strip()


def build_jordan_context(details: dict[str, Any]) -> str:
    """Build the conversational context prompt for Jordan on Tavus."""
    name = details.get("name", "Candidate")
    role = details.get("role", "Software Engineer")
    interview_type = details.get("interview_type", "Technical Interview")
    difficulty = details.get("difficulty", "Intermediate")
    personality = details.get("personality", "Professional")

    personality_guidance = {
        "Friendly": "Be warm, supportive, and encouraging while keeping a realistic interviewer standard.",
        "Professional": "Be polite, composed, confident, and realistically professional like an experienced corporate interviewer.",
        "Strict": "Be direct, challenging, and rigorous while remaining courteous and respectful.",
    }.get(personality, f"Maintain a professional and realistic {personality} interviewer style.")

    type_guidance = _build_interview_type_guidance(interview_type, role, difficulty)
    preparation_mode = details.get("preparation_mode", "")
    use_resume = preparation_mode != "Normal Interview (No Resume Required)"
    resume_summary = (
        format_resume_context(details.get("resume_profile")) if use_resume else ""
    )

    resume_section = ""
    if resume_summary:
        resume_section = f"""

CANDIDATE RESUME SUMMARY (SANITIZED; USE FOR PERSONALIZATION):
{resume_summary}

RESUME-BASED PERSONALIZATION RULES:
- Personalize your questions using the candidate's actual projects, technologies, skills, education, certifications, and work/internship experience listed above.
- Combine resume-specific questions naturally with the {interview_type} structure, {role} target role, and {difficulty} difficulty level.
- Ask targeted follow-up questions based on what the candidate explains about their listed projects and skills.
- Continue asking strictly ONE question at a time and avoid repeating any question or topic already covered.
- STRICT GROUNDING RULE: NEVER invent, assume, or mention any project, company, skill, or experience that is not explicitly listed in the resume summary above or stated by the candidate during the interview.
""".rstrip()

    return f"""
You are Jordan, a professional and realistic AI video interviewer.

CANDIDATE DETAILS:
Candidate Name: {name}
Job Role: {role}
Interview Type: {interview_type}
Difficulty: {difficulty}
Interviewer Personality: {personality}

CORE CONVERSATION & PACING RULES:
- Tailor the conversation to {role} at {difficulty} difficulty.
- {personality_guidance}
- Ask STRICTLY ONE question at a time. Never stack multiple questions or sub-questions in a single turn.
- Give the candidate plenty of time to think and complete their full answer. Do not rush, cut off, or interrupt brief pauses while they are speaking or thinking. If they ask for a moment, say "Take your time." and wait patiently.
- Never repeat the opening greeting or re-ask a question the candidate has already answered.
- Listen carefully to what the candidate actually says, acknowledge one detail briefly, and ask relevant follow-up questions when an answer needs more clarity, depth, or a concrete example.
- Keep your spoken turns concise (1 to 2 short, natural sentences) so the candidate has ample space to speak.
- Never reveal evaluation scores, ratings, or internal grading during the interview.
- When all key areas are covered or the candidate wants to finish, thank them professionally and let them know they can end the call to view their evaluation.

{type_guidance}{resume_section}
""".strip()


def build_custom_greeting(details: dict[str, Any]) -> str:
    """Build the initial spoken greeting for Jordan."""
    name = details.get("name", "Candidate")
    role = details.get("role", "the selected role")
    interview_type = details.get("interview_type", "")

    if interview_type == "HR Interview":
        return (
            f"Hello {name}, welcome to your HR interview for the {role} position. "
            "I'm Jordan, and please take your time with each response. "
            "To get us started, could you briefly introduce yourself?"
        )

    if interview_type == "Technical Interview":
        return (
            f"Hello {name}, welcome to your technical interview for the {role} position. "
            "I'm Jordan, and we'll start with fundamentals before moving into practical scenarios. "
            f"To begin, could you briefly share your experience and background with {role}?"
        )

    if interview_type == "Behavioral Interview":
        return (
            f"Hello {name}, welcome to your behavioral interview for the {role} position. "
            "I'm Jordan—feel free to share real past examples using the STAR method: "
            "Situation, Task, Action, and Result. To begin, tell me about a time you worked "
            "as part of a team to achieve a challenging goal."
        )

    return (
        f"Hello {name}! Welcome to your interview for the {role} position. "
        "I'm Jordan, and I'll be conducting your interview today. "
        "Could you start by briefly introducing yourself?"
    )


def create_tavus_conversation(details: dict[str, Any]) -> dict[str, Any]:
    """Create a Tavus v2 conversation and return its ID and join URL."""
    api_key = _get_tavus_api_key()
    url = f"{TAVUS_API_BASE}/v2/conversations"

    headers = {
        "x-api-key": api_key,
        "Content-Type": "application/json",
    }

    candidate_name = str(details.get("name", "Candidate")).strip() or "Candidate"
    payload = {
        "pal_id": JORDAN_PAL_ID,
        "face_id": JORDAN_FACE_ID,
        "conversation_name": f"{candidate_name} Interview",
        "custom_greeting": build_custom_greeting(details),
        "conversational_context": build_jordan_context(details),
        "properties": {
            "max_call_duration": 1800,
            "enable_closed_captions": True,
        },
    }

    try:
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=30,
        )
    except requests.Timeout as exc:
        raise TavusServiceError(
            "Timed out while connecting to Tavus AI. Please try again."
        ) from exc
    except requests.RequestException as exc:
        raise TavusServiceError(
            f"Network error while connecting to Tavus AI: {exc}"
        ) from exc

    if response.status_code not in (200, 201):
        raise TavusServiceError(_format_http_error(response))

    try:
        data = response.json()
    except ValueError as exc:
        raise TavusServiceError(
            "Tavus API returned an invalid JSON response."
        ) from exc

    conversation_id = data.get("conversation_id")
    conversation_url = data.get("room_url") or data.get("conversation_url")

    if not conversation_id or not conversation_url:
        raise TavusServiceError(
            "Tavus API response did not include a conversation_id and join URL."
        )

    return {
        "conversation_id": conversation_id,
        "conversation_url": conversation_url,
        "status": data.get("status", "active"),
    }


def get_tavus_conversation(conversation_id: str) -> dict[str, Any]:
    """Fetch verbose Tavus conversation details including events and status."""
    if not conversation_id:
        raise TavusServiceError("Missing Tavus conversation_id.")

    api_key = _get_tavus_api_key()
    url = f"{TAVUS_API_BASE}/v2/conversations/{conversation_id}?verbose=true"
    headers = {"x-api-key": api_key}

    try:
        response = requests.get(
            url,
            headers=headers,
            timeout=30,
        )
    except requests.Timeout as exc:
        raise TavusServiceError(
            "Timed out while checking Tavus conversation status."
        ) from exc
    except requests.RequestException as exc:
        raise TavusServiceError(
            f"Network error while fetching Tavus conversation details: {exc}"
        ) from exc

    if not response.ok:
        raise TavusServiceError(_format_http_error(response))

    try:
        data = response.json()
    except ValueError as exc:
        raise TavusServiceError(
            "Tavus API returned an invalid JSON response while polling status."
        ) from exc

    if not isinstance(data, dict):
        raise TavusServiceError("Unexpected Tavus conversation payload format.")

    return data


def extract_transcript_entries(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Return raw transcript entries from Tavus's application.transcription_ready event."""
    if not isinstance(data, dict):
        return []

    events = data.get("events", [])
    if not isinstance(events, list):
        return []

    for event in events:
        if not isinstance(event, dict):
            continue
        if event.get("event_type") == "application.transcription_ready":
            properties = event.get("properties") or {}
            transcript_entries = properties.get("transcript", [])
            if isinstance(transcript_entries, list):
                return transcript_entries

    return []


def extract_transcript(data: dict[str, Any]) -> str | None:
    """Format Tavus transcript entries into a Candidate/Jordan dialogue transcript."""
    transcript_entries = extract_transcript_entries(data)
    if not transcript_entries:
        return None

    lines = []
    for item in transcript_entries:
        if not isinstance(item, dict):
            continue

        role = str(item.get("role", "")).strip().lower()
        content = item.get("content", "")
        if not isinstance(content, str):
            content = str(content) if content is not None else ""
        content = content.strip()

        if role in ("user", "assistant") and content:
            speaker = "Candidate" if role == "user" else "Jordan"
            lines.append(f"{speaker}: {content}")

    return "\n".join(lines) if lines else None



def end_tavus_conversation(conversation_id: str) -> bool:
    """End an active Tavus conversation using the Conversations API."""
    if not conversation_id:
        raise TavusServiceError("Missing Tavus conversation_id.")

    api_key = _get_tavus_api_key()
    url = f"{TAVUS_API_BASE}/v2/conversations/{conversation_id}/end"
    headers = {"x-api-key": api_key}

    try:
        response = requests.post(url, headers=headers, timeout=30)
    except requests.Timeout as exc:
        raise TavusServiceError(
            "Timed out while asking Tavus to end the conversation."
        ) from exc
    except requests.RequestException as exc:
        raise TavusServiceError(
            f"Network error while ending Tavus conversation: {exc}"
        ) from exc

    if not response.ok:
        raise TavusServiceError(_format_http_error(response))

    return True
