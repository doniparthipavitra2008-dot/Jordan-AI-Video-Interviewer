"""
AI Interviewer – Jordan
Streamlit application entry point with Tavus live video interviews
and Gemini-powered evaluation of the captured interview transcript.
"""

from datetime import datetime
import html
import json
import re
import time

import streamlit as st
import streamlit.components.v1 as components
from google import genai

from services.resume_service import (
    ResumeServiceError,
    format_resume_context,
    process_resume_upload,
)
from services.tavus_service import (
    TavusServiceError,
    create_tavus_conversation,
    end_tavus_conversation,
    extract_transcript,
    extract_transcript_entries,
    get_tavus_conversation,
)
from ui.styles import (
    ICONS,
    apply_custom_theme,
    render_brand_bar,
    render_candidate_strip,
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Interviewer – Jordan",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

apply_custom_theme()


# ==========================================
# GEMINI EVALUATION
# ==========================================

def _parse_gemini_json(response_text):
    """Parse JSON returned by Gemini, including responses wrapped in fences."""
    if not response_text:
        raise ValueError("Gemini returned an empty response.")

    result = response_text.strip()
    result = re.sub(r"^```(?:json)?\s*", "", result, flags=re.IGNORECASE)
    result = re.sub(r"\s*```$", "", result)

    try:
        parsed = json.loads(result)
    except json.JSONDecodeError:
        # Recover a JSON object if the model added a short sentence around it.
        start = result.find("{")
        end = result.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Gemini did not return valid JSON.")
        parsed = json.loads(result[start:end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("Gemini evaluation must be a JSON object.")

    return parsed


def evaluate_interview(transcript, details):
    """Evaluate only the supplied real interview transcript using Gemini."""
    if not transcript or not transcript.strip():
        raise ValueError("The interview transcript is empty. There is nothing to evaluate.")

    if "GEMINI_API_KEY" not in st.secrets:
        raise RuntimeError(
            "GEMINI_API_KEY is missing from Streamlit secrets. "
            "Add it to your .streamlit/secrets.toml file."
        )

    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

    interview_type = details.get("interview_type", "Not provided")
    role = details.get("role", "Not provided")

    if interview_type == "HR Interview":
        scoring_guidance = f"""
Evaluation focus for this HR Interview:
- Assess communication, answer relevance, clarity, problem-solving (how the candidate handles challenges and obstacles), and professional attitude (self-awareness, teamwork mindset, accountability, and career motivation).
- Map your evaluation to these four 0-100 integer scores:
  1. overall_score (Overall Performance): holistic HR readiness for {role}
  2. communication_score (Communication Skills): fluency, clarity of expression, structure, and active listening/responsiveness
  3. technical_score (Role & Problem-Solving Readiness): role understanding, education/background fit for {role}, and practical problem-solving approach when discussing challenges (do NOT penalize for lack of coding/deep-tech questions in an HR round)
  4. answer_quality_score (Answer Quality): answer relevance to each question asked, specificity of examples, depth, and professional attitude
- Ensure strengths, weaknesses, mistakes, suggestions, and summary explicitly address communication, answer relevance, clarity, problem-solving, and professional attitude based strictly on the transcript.
""".strip()
    elif interview_type == "Technical Interview":
        scoring_guidance = f"""
Evaluation focus for this Technical Interview ({role}):
- Assess technical knowledge, conceptual understanding, problem-solving ability, accuracy of answers, and practical application to real-world scenarios for {role}.
- Map your evaluation to these four 0-100 integer scores:
  1. overall_score (Overall Performance): overall technical readiness for {role} at the selected difficulty
  2. communication_score (Communication Skills): clarity, structure, and precision when explaining technical concepts and trade-offs
  3. technical_score (Technical Knowledge): technical knowledge, conceptual understanding, and factual accuracy of answers for {role}
  4. answer_quality_score (Answer Quality): problem-solving ability, practical application in real-world scenarios, depth, and handling of follow-up questions
- Ensure strengths, weaknesses, mistakes, suggestions, and summary explicitly address technical knowledge, conceptual understanding, problem-solving ability, accuracy of answers, and practical application based strictly on the transcript.
- List any technical inaccuracies, flawed reasoning, or misconceptions under mistakes; do not reward wrong technical answers.
""".strip()
    elif interview_type == "Behavioral Interview":
        scoring_guidance = f"""
Evaluation focus for this Behavioral Interview ({role}):
- Assess communication, self-awareness, teamwork, decision-making, and problem-solving based on real behavioral examples (including how clearly the candidate explains Situation, Task, Action, and Result).
- Map your evaluation to these four 0-100 integer scores:
  1. overall_score (Overall Performance): holistic behavioral readiness for {role} at the selected difficulty
  2. communication_score (Communication Skills): clarity, STAR storytelling structure, articulation, and self-awareness
  3. technical_score (Decision-Making & Problem-Solving): sound judgment, ownership, decision-making rationale, and practical problem-solving in real situations (do NOT penalize for absence of coding/technical trivia in a behavioral round)
  4. answer_quality_score (Answer Quality): teamwork effectiveness, concrete past actions/outcomes, accountability, and depth of reflection
- Ensure strengths, weaknesses, mistakes, suggestions, and summary explicitly address communication, self-awareness, teamwork, decision-making, and problem-solving based strictly on the transcript.
""".strip()
    else:
        scoring_guidance = """
Give integer scores from 0 to 100 for:
1. Overall Performance (overall_score)
2. Communication Skills (communication_score): communication, clarity, and articulation
3. Technical Knowledge (technical_score): role-relevant knowledge and problem-solving
4. Answer Quality (answer_quality_score): answer relevance, depth, specificity, and professional attitude
""".strip()

    preparation_mode = details.get("preparation_mode", "")
    use_resume = preparation_mode != MODE_NORMAL
    resume_summary = (
        format_resume_context(details.get("resume_profile")) if use_resume else ""
    )
    resume_eval_section = ""
    if resume_summary:
        resume_eval_section = f"""

CANDIDATE RESUME SUMMARY (SANITIZED):
{resume_summary}

RESUME-BASED EVALUATION RULES:
- Assess technical knowledge, depth of understanding of the candidate's listed projects, and consistency between resume claims and actual interview answers.
- Note in strengths, weaknesses, mistakes, suggestions, or summary where the candidate demonstrated clear ownership of their resume projects/skills or where discrepancies appeared.
- Do NOT automatically penalize the candidate for not knowing something outside their resume or not discussed in the interview.
""".rstrip()

    prompt = f"""
You are an expert professional interview evaluator.

Evaluate the candidate using ONLY the actual interview transcript below.
Do not invent answers, experience, skills, questions, or facts that are not present.

Candidate Name: {details.get('name', 'Not provided')}
Job Role: {role}
Interview Type: {interview_type}
Difficulty: {details.get('difficulty', 'Not provided')}

{scoring_guidance}{resume_eval_section}

Also evaluate and provide:
- strengths: a list of specific strengths supported by the transcript (covering communication, answer relevance, clarity, problem-solving, or professional attitude where evidenced)
- weaknesses: a list of specific weaknesses supported by the transcript
- mistakes: a list of important factual, technical, communication, or reasoning mistakes; use an empty list if none are evident
- suggestions: a list of practical personalized improvement suggestions
- summary: a concise final evaluation covering communication, answer relevance, clarity, problem-solving, and professional attitude
- score_explanations: an object with keys overall_score, communication_score, technical_score, answer_quality_score; each value briefly explains the score using transcript evidence
- question_analysis: a list of objects, one for each clearly identifiable Jordan question and the candidate's corresponding answer, with keys: question, answer, score (0-100 integer), feedback, improved_answer, score_reason
- learning_roadmap: a list of 3 to 5 practical learning actions prioritized from the candidate's demonstrated gaps

Question analysis rules:
- Pair only actual Jordan questions with the candidate's actual subsequent answer from the transcript.
- Do not invent, paraphrase into a different question, or create an answer if the transcript does not contain one.
- Skip unanswered questions and incomplete exchanges.
- improved_answer must be a sample stronger response based only on facts already stated by the candidate. If the candidate gave too little information to improve safely, say what information is missing instead of inventing personal experience.
- score_reason must briefly explain the question score with evidence from that answer.
- If no reliable question-answer pairs can be identified, return an empty question_analysis list.

Rules:
- Evaluate according to the selected job role and interview type.
- Consider the selected difficulty.
- Do not assume confidence, body language, or visual behaviour from text alone.
- If the transcript contains too little evidence for a category, say so in the summary
  and use a cautious score rather than inventing evidence.
- Do not reward incorrect technical answers or off-topic/evasive answers.
- Return ONLY one valid JSON object, without Markdown fences.

Required JSON keys:
{{
  "overall_score": 0,
  "communication_score": 0,
  "technical_score": 0,
  "answer_quality_score": 0,
  "strengths": [],
  "weaknesses": [],
  "mistakes": [],
  "suggestions": [],
  "summary": "",
  "score_explanations": {{
    "overall_score": "",
    "communication_score": "",
    "technical_score": "",
    "answer_quality_score": ""
  }},
  "question_analysis": [
    {{
      "question": "",
      "answer": "",
      "score": 0,
      "feedback": "",
      "improved_answer": "",
      "score_reason": ""
    }}
  ],
  "learning_roadmap": []
}}

ACTUAL INTERVIEW TRANSCRIPT:
{transcript}
"""

    response = client.models.generate_content(
        model="gemini-3.1-flash-lite",
        contents=prompt,
    )

    report = _parse_gemini_json(getattr(response, "text", None))

    score_keys = (
        "overall_score",
        "communication_score",
        "technical_score",
        "answer_quality_score",
    )

    for key in score_keys:
        try:
            score = int(float(report.get(key, 0)))
        except (TypeError, ValueError):
            score = 0
        report[key] = max(0, min(100, score))

    for key in ("strengths", "weaknesses", "mistakes", "suggestions"):
        value = report.get(key, [])
        if isinstance(value, str):
            value = [value] if value.strip() else []
        if not isinstance(value, list):
            value = [str(value)]
        report[key] = [str(item) for item in value if str(item).strip()]

    report["summary"] = str(report.get("summary", "No summary was returned."))

    # Normalize optional detailed feedback so older or partial Gemini responses
    # cannot break the Results Dashboard.
    explanations = report.get("score_explanations", {})
    if not isinstance(explanations, dict):
        explanations = {}
    report["score_explanations"] = {
        key: str(explanations.get(key, "Not enough transcript evidence to explain this score."))
        for key in score_keys
    }

    question_analysis = report.get("question_analysis", [])
    if not isinstance(question_analysis, list):
        question_analysis = []
    normalized_questions = []
    for item in question_analysis:
        if not isinstance(item, dict):
            continue
        try:
            question_score = max(0, min(100, int(float(item.get("score", 0)))))
        except (TypeError, ValueError):
            question_score = 0
        normalized_questions.append({
            "question": str(item.get("question", "")),
            "answer": str(item.get("answer", "")),
            "score": question_score,
            "feedback": str(item.get("feedback", "")),
            "improved_answer": str(item.get("improved_answer", "")),
            "score_reason": str(item.get("score_reason", "")),
        })
    report["question_analysis"] = normalized_questions

    roadmap = report.get("learning_roadmap", [])
    if isinstance(roadmap, str):
        roadmap = [roadmap] if roadmap.strip() else []
    if not isinstance(roadmap, list):
        roadmap = [str(roadmap)]
    report["learning_roadmap"] = [str(item) for item in roadmap if str(item).strip()]
    return report


# ==========================================
# SESSION STATE MANAGEMENT
# ==========================================

MODE_RESUME = "Resume-Based Interview"
MODE_NORMAL = "Normal Interview (No Resume Required)"

SESSION_DEFAULTS = {
    "current_page": "home",
    "candidate_details": {},
    "preparation_mode": MODE_NORMAL,
    "resume_profile": None,
    "resume_error": None,
    "resume_last_file_sig": None,
    "resume_uploader_version": 0,
    "tavus_conversation_id": None,
    "tavus_conversation_url": None,
    "tavus_error": None,
    "session_id": None,
    "interview_started_at": None,
    "interview_date": None,
    "interview_ended": False,
    "interview_duration_seconds": 0,
    "raw_messages": [],
    "interview_transcript": None,
    "evaluation_started": False,
    "transcript_wait_attempts": 0,
    "end_interview_requested": False,
    "interview_report": None,
    "evaluation_error": None,
}


def init_session_state() -> None:
    for key, default_val in SESSION_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = list(default_val) if isinstance(default_val, list) else default_val


def reset_interview_session() -> None:
    for key, default_val in SESSION_DEFAULTS.items():
        st.session_state[key] = list(default_val) if isinstance(default_val, list) else default_val


def go_to(page: str) -> None:
    st.session_state.current_page = page
    st.rerun()


def finalize_tavus_interview(entries, transcript, missing_reason=None) -> None:
    """Save Tavus transcript data and open Results for Gemini evaluation."""
    st.session_state.raw_messages = entries if isinstance(entries, list) else []

    if st.session_state.interview_started_at:
        st.session_state.interview_duration_seconds = max(
            0, int(time.time() - st.session_state.interview_started_at)
        )

    st.session_state.interview_ended = True
    st.session_state.interview_date = datetime.now().strftime("%Y-%m-%d %H:%M")
    st.session_state.interview_transcript = transcript or ""

    # Keep the completed session even if transcript extraction or Gemini fails.
    st.session_state.interview_report = None
    st.session_state.evaluation_error = None
    st.session_state.evaluation_started = False

    if not transcript or not transcript.strip():
        st.session_state.evaluation_error = missing_reason or (
            "Tavus reported that the interview ended, but no readable transcript "
            "was found. If the call ended before conversation occurred or "
            "transcription is still finalizing, you can retry fetching the transcript."
        )

    st.session_state.current_page = "results"


def _retry_gemini_evaluation(redirect_to_results: bool = False) -> None:
    """Re-run Gemini evaluation on the stored transcript."""
    transcript = st.session_state.interview_transcript or ""
    if not transcript.strip():
        st.error("No readable transcript is available to evaluate.")
        return

    try:
        with st.spinner("Gemini is evaluating your interview..."):
            st.session_state.interview_report = evaluate_interview(
                transcript, st.session_state.candidate_details
            )
        st.session_state.evaluation_error = None
        if redirect_to_results:
            go_to("results")
        else:
            st.rerun()
    except Exception as exc:
        st.session_state.evaluation_error = str(exc)
        st.error(str(exc))


def _retry_fetch_tavus_transcript() -> None:
    """Poll Tavus once for a finalized transcript and trigger evaluation."""
    conversation_id = st.session_state.tavus_conversation_id
    if not conversation_id:
        st.error("No Tavus conversation ID is available.")
        return

    try:
        with st.spinner("Checking Tavus for finalized transcript..."):
            data = get_tavus_conversation(conversation_id)
        entries = extract_transcript_entries(data)
        transcript = extract_transcript(data)
        finalize_tavus_interview(entries, transcript)
        st.rerun()
    except Exception as exc:
        st.session_state.evaluation_error = str(exc)
        st.error(str(exc))


init_session_state()


# ==========================================
# TOP NAVIGATION BAR
# ==========================================

PAGE_LABELS = {
    "home": "Home",
    "register": "Candidate Registration",
    "interview": "Live Interview Room",
    "results": "Results Dashboard",
}

render_brand_bar(PAGE_LABELS.get(st.session_state.current_page, "Home"))

nav_col1, nav_col2, nav_col3, nav_col4 = st.columns(4)

with nav_col1:
    if st.button(
        "🏠 Home",
        use_container_width=True,
        type="primary" if st.session_state.current_page == "home" else "secondary",
    ):
        go_to("home")

with nav_col2:
    if st.button(
        "📝 Registration",
        use_container_width=True,
        type="primary" if st.session_state.current_page == "register" else "secondary",
    ):
        go_to("register")

with nav_col3:
    has_candidate = bool(st.session_state.candidate_details)
    if st.button(
        "🎥 Interview Room",
        use_container_width=True,
        type="primary" if st.session_state.current_page == "interview" else "secondary",
    ):
        if has_candidate:
            go_to("interview")
        else:
            go_to("register")

with nav_col4:
    if st.button(
        "📊 Results",
        use_container_width=True,
        type="primary" if st.session_state.current_page == "results" else "secondary",
    ):
        go_to("results")

st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)


# ==========================================
# PAGE 1: HOME PAGE
# ==========================================

def render_home_page() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">AI-Powered Mock Interview Platform</div>
            <h1 class="hero-title">AI VIDEO INTERVIEWER</h1>
            <div class="hero-subtitle">Practice smarter. Interview better. Get hired.</div>
            <p class="hero-desc">
                Prepare for real-world HR, technical, and behavioral rounds through realistic
                face-to-face video conversations with Jordan, your adaptive AI interviewer,
                followed by structured, transcript-grounded feedback powered by Google Gemini.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta_col1, cta_col2, _ = st.columns([1.2, 1.2, 2.6])
    with cta_col1:
        if st.button("🚀 Start Interview", type="primary", use_container_width=True):
            go_to("register")
    with cta_col2:
        if st.button("👤 Configure Session", use_container_width=True):
            go_to("register")

    st.markdown(
        """
        <div class="section-header">
            <div class="section-kicker">Simple 3-Step Workflow</div>
            <h2 class="section-title">How It Works</h2>
        </div>
        <div class="card-grid-3">
            <div class="glass-card">
                <div class="step-badge">01</div>
                <div class="card-title">Set Your Target Role</div>
                <p class="card-text">Enter your name, job role, interview type, difficulty level, and preferred interviewer personality.</p>
            </div>
            <div class="glass-card">
                <div class="step-badge">02</div>
                <div class="card-title">Attend Live Video Interview</div>
                <p class="card-text">Speak naturally with Jordan via live camera and microphone. Jordan asks one question at a time.</p>
            </div>
            <div class="glass-card">
                <div class="step-badge">03</div>
                <div class="card-title">Review AI Performance Report</div>
                <p class="card-text">Your captured transcript is evaluated by Google Gemini after the session ends.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="section-header">
            <div class="section-kicker">Platform Capabilities</div>
            <h2 class="section-title">Features</h2>
        </div>
        <div class="card-grid-3">
            <div class="glass-card"><div class="icon-box">{ICONS["video"]}</div><div class="card-title">Realistic AI Video Avatar</div><p class="card-text">Live video conversation powered by Tavus AI.</p></div>
            <div class="glass-card"><div class="icon-box">{ICONS["sliders"]}</div><div class="card-title">Role &amp; Difficulty Adaptation</div><p class="card-text">Questions tailored to the selected interview type and difficulty.</p></div>
            <div class="glass-card"><div class="icon-box">{ICONS["file"]}</div><div class="card-title">Automatic Transcript Capture</div><p class="card-text">Conversation transcript is retrieved automatically from Tavus AI.</p></div>
            <div class="glass-card"><div class="icon-box">{ICONS["brain"]}</div><div class="card-title">Gemini Transcript Evaluation</div><p class="card-text">Transcript-grounded feedback and scoring from Google Gemini.</p></div>
            <div class="glass-card"><div class="icon-box">{ICONS["chart"]}</div><div class="card-title">Visual Results Dashboard</div><p class="card-text">Scores, strengths, mistakes, and actionable recommendations.</p></div>
            <div class="glass-card"><div class="icon-box">{ICONS["shield"]}</div><div class="card-title">Secure Backend Architecture</div><p class="card-text">API credentials remain on the server using Streamlit secrets.</p></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="section-header">
            <div class="section-kicker">Your Virtual Interviewer</div>
            <h2 class="section-title">About the AI Interviewer</h2>
        </div>
        <div class="jordan-card">
            <div class="jordan-avatar-ring">{ICONS["user"]}</div>
            <div style="flex: 1; min-width: 260px;">
                <h3 style="margin: 0 0 0.4rem 0; font-size: 1.3rem;">Meet Jordan</h3>
                <p class="card-text">
                    Jordan is your Tavus AI-powered virtual interviewer designed to mirror real
                    hiring conversations. Choose Friendly, Professional, or Strict interviewer
                    style and practise HR, technical, behavioural, or mixed interviews.
                </p>
                <div class="jordan-tags">
                    <span class="jordan-tag">HR Rounds</span>
                    <span class="jordan-tag">Technical Screening</span>
                    <span class="jordan-tag">Behavioral STAR Probes</span>
                    <span class="jordan-tag">Mixed Interviews</span>
                    <span class="jordan-tag">Adaptive Follow-Ups</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==========================================
# PAGE 2: CANDIDATE REGISTRATION
# ==========================================

def validate_registration(name: str, role: str) -> list[str]:
    errors = []
    clean_name = name.strip()
    clean_role = role.strip()

    if not clean_name:
        errors.append("Candidate Name is required.")
    elif len(clean_name) < 2:
        errors.append("Candidate Name must be at least 2 characters long.")
    elif clean_name.isdigit():
        errors.append("Candidate Name cannot consist only of numbers.")

    if not clean_role:
        errors.append("Job Role is required.")
    elif len(clean_role) < 2:
        errors.append("Job Role must be at least 2 characters long.")
    elif clean_role.isdigit():
        errors.append("Job Role cannot consist only of numbers.")

    return errors


def _clear_uploaded_resume() -> None:
    """Remove any uploaded resume from session state and reset the uploader widget."""
    st.session_state.resume_profile = None
    st.session_state.resume_error = None
    st.session_state.resume_last_file_sig = None
    st.session_state.resume_uploader_version += 1


def _render_resume_upload_section() -> None:
    """Render the PDF/DOCX resume upload and analysis panel for Resume-Based Interview."""
    st.markdown('<div class="form-panel">', unsafe_allow_html=True)
    st.markdown("#### 📄 Upload Your Resume (Required for Resume-Based Interview)")
    st.caption(
        "Upload a PDF or DOCX resume (max 5 MB). Jordan analyzes your skills, programming "
        "languages, projects, education, certifications, and experience while ignoring "
        "personal contact information such as email, phone, and home address."
    )

    uploaded_file = st.file_uploader(
        "Upload Resume (PDF or DOCX)",
        type=["pdf", "docx"],
        key=f"resume_uploader_{st.session_state.resume_uploader_version}",
        help="Supported formats: .pdf, .docx (up to 5 MB).",
    )

    if uploaded_file is not None:
        file_sig = (uploaded_file.name, uploaded_file.size)
        if file_sig != st.session_state.resume_last_file_sig:
            try:
                profile = process_resume_upload(
                    uploaded_file.name, uploaded_file.getvalue()
                )
                st.session_state.resume_profile = profile
                st.session_state.resume_error = None
                st.session_state.resume_last_file_sig = file_sig
            except ResumeServiceError as exc:
                st.session_state.resume_profile = None
                st.session_state.resume_error = str(exc)
                st.session_state.resume_last_file_sig = file_sig
            except Exception as exc:
                st.session_state.resume_profile = None
                st.session_state.resume_error = f"Unable to process resume: {exc}"
                st.session_state.resume_last_file_sig = file_sig

    if st.session_state.resume_error:
        st.error(st.session_state.resume_error)
        st.warning(
            "Unable to use this file for Resume-Based Interview. Upload another PDF/DOCX, "
            "remove it, or switch to Normal Interview (No Resume Required)."
        )
        if st.button("🗑️ Remove Invalid File", key="remove_invalid_resume_btn"):
            _clear_uploaded_resume()
            st.rerun()
    elif isinstance(st.session_state.resume_profile, dict) and st.session_state.resume_profile:
        profile = st.session_state.resume_profile
        safe_filename = str(profile.get("filename") or "Uploaded resume")
        st.success(f"Resume Analyzed & Ready — File: {safe_filename}")

        langs = profile.get("programming_languages") or []
        skills = profile.get("technical_skills") or []
        projects = profile.get("projects") or []
        experience = profile.get("experience") or []

        summary_col, action_col = st.columns([3.4, 1.6])
        with summary_col:
            st.caption(
                f"Detected: {len(langs)} language(s), {len(skills)} skill(s), "
                f"{len(projects)} project item(s), {len(experience)} experience item(s). "
                "Upload another file above to replace."
            )
        with action_col:
            if st.button("🗑️ Remove Resume", key="remove_resume_btn", use_container_width=True):
                _clear_uploaded_resume()
                st.rerun()

        preview_text = format_resume_context(profile)
        if preview_text:
            with st.expander("Preview sanitized resume information used for interview"):
                st.text(preview_text)
    else:
        st.info(
            "Please upload your PDF or DOCX resume above before starting a Resume-Based Interview."
        )

    st.markdown("</div>", unsafe_allow_html=True)


def render_registration_page() -> None:
    st.markdown(
        """
        <div class="section-header" style="margin-top: 0.25rem;">
            <div class="section-kicker">Step 1 of 3</div>
            <h2 class="section-title">Candidate Registration</h2>
            <p class="card-text" style="margin-top: 0.35rem;">
                Choose your preparation mode and customize your session so Jordan tailors questions to you.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    existing = st.session_state.candidate_details

    st.markdown("### Choose Your Interview Preparation Mode")

    mode_options = [MODE_RESUME, MODE_NORMAL]
    current_mode = st.session_state.preparation_mode
    if current_mode not in mode_options:
        current_mode = (
            existing.get("preparation_mode")
            if existing.get("preparation_mode") in mode_options
            else MODE_NORMAL
        )

    selected_mode = st.radio(
        "Choose Your Interview Preparation Mode",
        options=mode_options,
        index=mode_options.index(current_mode),
        horizontal=True,
        label_visibility="collapsed",
        key="preparation_mode_radio",
    )
    st.session_state.preparation_mode = selected_mode

    mode_col1, mode_col2 = st.columns(2)
    with mode_col1:
        resume_card_cls = "mode-card active" if selected_mode == MODE_RESUME else "mode-card"
        st.markdown(
            f"""
            <div class="{resume_card_cls}">
                <div class="mode-badge">Option A</div>
                <div class="card-title">Resume-Based Interview</div>
                <p class="card-text">
                    Upload a PDF or DOCX resume. Jordan analyzes your skills, education,
                    projects, certifications, and experience to ask personalized questions.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with mode_col2:
        normal_card_cls = "mode-card active" if selected_mode == MODE_NORMAL else "mode-card"
        st.markdown(
            f"""
            <div class="{normal_card_cls}">
                <div class="mode-badge">Option B</div>
                <div class="card-title">Normal Interview (No Resume Required)</div>
                <p class="card-text">
                    Start immediately without uploading a resume. Jordan generates questions
                    from your selected job role, interview type, and difficulty level.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    if selected_mode == MODE_RESUME:
        st.caption(f"Selected Mode: **{MODE_RESUME}** — Resume upload is required for this mode.")
        _render_resume_upload_section()
    else:
        st.info(
            f"Selected Mode: **{MODE_NORMAL}** — No resume upload required. "
            "Jordan will tailor questions using your job role, interview type, and difficulty."
        )

    interview_types = [
        "HR Interview",
        "Technical Interview",
        "Behavioral Interview",
        "Mixed Interview",
    ]
    difficulties = ["Beginner", "Intermediate", "Advanced"]
    personalities = ["Friendly", "Professional", "Strict"]

    default_type_idx = (
        interview_types.index(existing["interview_type"])
        if existing.get("interview_type") in interview_types else 0
    )
    default_diff_idx = (
        difficulties.index(existing["difficulty"])
        if existing.get("difficulty") in difficulties else 0
    )
    default_pers_idx = (
        personalities.index(existing["personality"])
        if existing.get("personality") in personalities else 1
    )

    with st.form("candidate_registration_form", clear_on_submit=False):
        st.markdown('<div class="form-panel">', unsafe_allow_html=True)

        col_a, col_b = st.columns(2)
        with col_a:
            candidate_name = st.text_input(
                "Candidate Name *",
                value=existing.get("name", ""),
                placeholder="e.g., Aarav Sharma",
                max_chars=80,
            )
        with col_b:
            job_role = st.text_input(
                "Target Job Role *",
                value=existing.get("role", ""),
                placeholder="e.g., Python Developer, AI/ML Intern",
                max_chars=100,
            )

        col_c, col_d, col_e = st.columns(3)
        with col_c:
            interview_type = st.selectbox(
                "Interview Type *", options=interview_types, index=default_type_idx
            )
        with col_d:
            difficulty = st.selectbox(
                "Difficulty Level *", options=difficulties, index=default_diff_idx
            )
        with col_e:
            personality = st.selectbox(
                "Interviewer Personality *", options=personalities, index=default_pers_idx
            )

        st.markdown("</div>", unsafe_allow_html=True)

        btn_col1, btn_col2, _ = st.columns([1.2, 1.5, 2.3])
        with btn_col1:
            back_clicked = st.form_submit_button("← Back to Home", use_container_width=True)
        with btn_col2:
            submit_clicked = st.form_submit_button(
                "Continue to Interview Room →",
                type="primary",
                use_container_width=True,
            )

    if back_clicked:
        go_to("home")

    if submit_clicked:
        errors = validate_registration(candidate_name, job_role)
        if selected_mode == MODE_RESUME and not st.session_state.resume_profile:
            errors.append(
                "Please upload a valid PDF or DOCX resume for Resume-Based Interview, "
                "or switch to 'Normal Interview (No Resume Required)'."
            )

        if errors:
            for err in errors:
                st.error(err)
        else:
            effective_resume = (
                st.session_state.resume_profile if selected_mode == MODE_RESUME else None
            )
            new_details = {
                "name": candidate_name.strip(),
                "role": job_role.strip(),
                "interview_type": interview_type,
                "difficulty": difficulty,
                "personality": personality,
                "preparation_mode": selected_mode,
                "resume_profile": effective_resume,
            }

            if new_details != st.session_state.candidate_details:
                st.session_state.tavus_conversation_id = None
                st.session_state.tavus_conversation_url = None
                st.session_state.tavus_error = None
                st.session_state.session_id = None
                st.session_state.interview_started_at = None
                st.session_state.interview_ended = False
                st.session_state.interview_duration_seconds = 0
                st.session_state.raw_messages = []
                st.session_state.interview_transcript = None
                st.session_state.evaluation_started = False
                st.session_state.transcript_wait_attempts = 0
                st.session_state.interview_report = None
                st.session_state.evaluation_error = None

            st.session_state.candidate_details = new_details
            go_to("interview")


# ==========================================
# PAGE 3: LIVE TAVUS VIDEO INTERVIEW ROOM
# ==========================================

def _reset_tavus_connection_state() -> None:
    """Clear active Tavus conversation state while preserving candidate details."""
    st.session_state.tavus_conversation_id = None
    st.session_state.tavus_conversation_url = None
    st.session_state.tavus_error = None
    st.session_state.session_id = None
    st.session_state.interview_started_at = None
    st.session_state.transcript_wait_attempts = 0
    st.session_state.end_interview_requested = False


def render_interview_page() -> None:
    details = st.session_state.candidate_details

    if not details:
        st.warning("No candidate profile found. Please register first.")
        if st.button("Go to Registration", type="primary"):
            go_to("register")
        return

    render_candidate_strip(details)

    if st.session_state.interview_ended:
        turns = len(st.session_state.raw_messages or [])
        mins, secs = divmod(st.session_state.interview_duration_seconds, 60)
        duration_label = f"{mins:02d}:{secs:02d}"
        session_info = html.escape(str(st.session_state.session_id or "Unavailable"))

        st.markdown(
            f"""
            <div class="glass-card" style="margin-bottom: 1.25rem;">
                <div class="section-kicker">Session Completed</div>
                <h3 style="margin: 0.25rem 0 0.6rem 0;">Interview with Jordan Ended</h3>
                <p class="card-text">
                    Duration: <strong>{duration_label}</strong> &nbsp;|&nbsp;
                    Turns Captured: <strong>{turns}</strong> &nbsp;|&nbsp;
                    Tavus Conversation ID: <code>{session_info}</code>
                </p>
                <p class="card-text" style="margin-top: 0.6rem;">
                    Your interview transcript has been processed for Gemini evaluation.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.session_state.interview_report:
            st.success("Your Gemini evaluation is ready.")
            if st.button("📊 View Results Dashboard", type="primary", use_container_width=True):
                go_to("results")
        elif st.session_state.evaluation_error:
            st.warning("The interview ended, but evaluation could not be completed.")
            st.error(st.session_state.evaluation_error)
            if st.session_state.interview_transcript:
                if st.button("🔁 Retry Gemini Evaluation", type="primary"):
                    _retry_gemini_evaluation(redirect_to_results=True)
            elif st.session_state.tavus_conversation_id:
                if st.button("🔍 Fetch Transcript from Tavus", type="primary"):
                    _retry_fetch_tavus_transcript()

        col1, col2, _ = st.columns([1.4, 1.4, 2.2])
        with col1:
            if st.button("🔄 Start a New Interview", type="primary", use_container_width=True):
                reset_interview_session()
                go_to("register")
        with col2:
            if st.button("🏠 Back to Home", use_container_width=True):
                go_to("home")
        return

    if not st.session_state.tavus_conversation_id and not st.session_state.tavus_error:
        with st.spinner("Preparing your live Tavus AI interview room with Jordan..."):
            try:
                conversation = create_tavus_conversation(details)
                st.session_state.tavus_conversation_id = conversation["conversation_id"]
                st.session_state.tavus_conversation_url = conversation["conversation_url"]
                st.session_state.session_id = conversation["conversation_id"]
                st.session_state.interview_started_at = time.time()
                st.session_state.transcript_wait_attempts = 0
            except TavusServiceError as exc:
                st.session_state.tavus_error = str(exc)
            except Exception as exc:
                st.session_state.tavus_error = f"Unexpected error: {exc}"

    if st.session_state.tavus_error:
        st.error(f"Unable to initialize Tavus AI session: {st.session_state.tavus_error}")
        err_col1, err_col2, _ = st.columns([1.3, 1.3, 2.4])
        with err_col1:
            if st.button("🔁 Retry Connection", type="primary", use_container_width=True):
                _reset_tavus_connection_state()
                st.rerun()
        with err_col2:
            if st.button("✏️ Edit Candidate Details", use_container_width=True):
                go_to("register")
        return

    safe_url = html.escape(st.session_state.tavus_conversation_url or "", quote=True)
    tavus_embed_html = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
      <meta charset="UTF-8" />
      <style>
        html, body {{
          margin: 0;
          padding: 0;
          background: transparent;
          font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }}
        .tavus-frame-shell {{
          background: linear-gradient(145deg, rgba(12, 24, 48, 0.94), rgba(7, 15, 32, 0.98));
          border: 1px solid rgba(59, 130, 246, 0.28);
          border-radius: 20px;
          padding: 12px;
          box-shadow: 0 22px 50px rgba(2, 6, 23, 0.55);
        }}
        .tavus-iframe {{
          width: 100%;
          height: 620px;
          border: none;
          border-radius: 14px;
          background: #050b18;
          display: block;
        }}
      </style>
    </head>
    <body>
      <div class="tavus-frame-shell">
        <iframe
          class="tavus-iframe"
          src="{safe_url}"
          allow="camera; microphone; fullscreen; autoplay; display-capture"
        ></iframe>
      </div>
    </body>
    </html>
    """

    components.html(tavus_embed_html, height=655, scrolling=False)

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    @st.fragment(run_every="5s")
    def poll_tavus_interview_status() -> None:
        if st.session_state.interview_ended or st.session_state.evaluation_started:
            return

        conversation_id = st.session_state.tavus_conversation_id
        if not conversation_id:
            return

        try:
            data = get_tavus_conversation(conversation_id)
        except TavusServiceError as exc:
            st.warning(f"Unable to check Tavus conversation status right now: {exc}")
            return
        except Exception as exc:
            st.warning(f"Temporary error checking Tavus status: {exc}")
            return

        status = str(data.get("status", "")).strip().lower()

        if status == "ended":
            entries = extract_transcript_entries(data)
            transcript = extract_transcript(data)

            if transcript:
                finalize_tavus_interview(entries, transcript)
                st.rerun(scope="app")
            else:
                st.session_state.transcript_wait_attempts += 1
                attempts = st.session_state.transcript_wait_attempts

                if attempts >= 12:
                    finalize_tavus_interview(
                        entries,
                        "",
                        missing_reason=(
                            "Tavus reported that the interview ended, but no readable "
                            "transcript became available after waiting. If the call ended "
                            "before any dialogue occurred, please start a new interview."
                        ),
                    )
                    st.rerun(scope="app")

                st.info(
                    f"Interview ended. Waiting for Tavus to prepare the final transcript... "
                    f"(Check {attempts}/12)"
                )
                wait_col1, wait_col2, _ = st.columns([1.4, 1.6, 2.0])
                with wait_col1:
                    if st.button(
                        "🔄 Check Status Now",
                        key="check_transcript_status_now",
                        use_container_width=True,
                    ):
                        # Clicking inside @st.fragment already triggers an immediate fragment rerun.
                        pass
                with wait_col2:
                    if st.button(
                        "⏭️ Proceed to Results Now",
                        key="skip_transcript_wait",
                        use_container_width=True,
                    ):
                        finalize_tavus_interview(entries, "")
                        st.rerun(scope="app")
        else:
            if st.session_state.end_interview_requested:
                st.info(
                    "⏳ End request sent to Tavus. Waiting for the conversation to close "
                    "and the final transcript to become available..."
                )
            else:
                st.info(
                    "🎥 Your interview with Jordan is in progress. When you are ready, "
                    "click **End Interview & Get Results** below. The app will ask Tavus "
                    "to end the call, then retrieve your transcript and start Gemini evaluation."
                )

            status_col, check_col, end_col = st.columns([2.5, 1.2, 2.0])
            with status_col:
                st.caption(
                    f"Tavus conversation status: {status or 'active'} • Auto-checking every 5s"
                )
            with check_col:
                if st.button(
                    "🔄 Check Status Now",
                    key="check_tavus_status_active",
                    use_container_width=True,
                ):
                    # The fragment reruns immediately and checks the status again.
                    pass
            with end_col:
                if not st.session_state.end_interview_requested:
                    if st.button(
                        "⏹ End Interview & Get Results",
                        key="end_interview_and_get_results",
                        type="primary",
                        use_container_width=True,
                    ):
                        try:
                            with st.spinner("Sending end request to Tavus..."):
                                end_tavus_conversation(conversation_id)
                            st.session_state.end_interview_requested = True
                            st.success("End request sent. Preparing your interview results...")
                            st.rerun(scope="app")
                        except TavusServiceError as exc:
                            st.error(f"Could not end the Tavus interview: {exc}")
                        except Exception as exc:
                            st.error(f"Unexpected error ending the interview: {exc}")

    poll_tavus_interview_status()

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
    col1, col2, col3, _ = st.columns([1.3, 1.3, 1.4, 1.0])

    with col1:
        if st.button("✏️ Edit Details", use_container_width=True):
            go_to("register")
    with col2:
        if st.button("🔁 New Conversation", use_container_width=True):
            _reset_tavus_connection_state()
            st.rerun()
    with col3:
        if st.button("🔄 Start a New Interview", use_container_width=True):
            reset_interview_session()
            go_to("register")


# ==========================================
# PAGE 4: RESULTS DASHBOARD
# ==========================================

def _get_performance_level(score: int) -> tuple[str, str]:
    """Map an overall 0-100 score to a readable performance level and CSS badge class."""
    if score >= 85:
        return "Excellent", "perf-excellent"
    if score >= 70:
        return "Good", "perf-good"
    if score >= 50:
        return "Average", "perf-average"
    return "Needs Improvement", "perf-needs"


def _derive_improvement_areas(report: dict) -> list[str]:
    """Identify assessment areas needing improvement from scores and feedback."""
    areas: list[str] = []
    checks = [
        ("Communication", int(report.get("communication_score", 0)), "structure answers clearly and concisely"),
        ("Technical Knowledge", int(report.get("technical_score", 0)), "strengthen core role concepts and accuracy"),
        ("Answer Quality", int(report.get("answer_quality_score", 0)), "give direct, specific examples with clear outcomes"),
        ("Overall Performance", int(report.get("overall_score", 0)), "build consistency across depth and clarity"),
    ]
    for label, score, tip in checks:
        if score < 75:
            areas.append(f"{label} ({score}/100): Focus on {tip}.")

    if not areas:
        areas.append(
            "All four assessment categories scored 75 or above — focus on deeper edge cases and concise storytelling."
        )
    return areas


def _build_score_radar_svg(report: dict) -> str:
    """Build a responsive dark-themed SVG radar chart comparing the four score areas."""
    overall = max(0, min(100, int(report.get("overall_score", 0))))
    comm = max(0, min(100, int(report.get("communication_score", 0))))
    tech = max(0, min(100, int(report.get("technical_score", 0))))
    quality = max(0, min(100, int(report.get("answer_quality_score", 0))))

    cx, cy, max_r = 190.0, 150.0, 88.0

    def _pt(pct: float, dx: float, dy: float) -> tuple[float, float]:
        r = max_r * (pct / 100.0)
        return cx + dx * r, cy + dy * r

    # Axis directions: Top (Overall), Right (Communication), Bottom (Technical), Left (Answer Quality)
    dirs = [(0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)]
    values = [overall, comm, tech, quality]

    grid_polygons = []
    for ring in (25, 50, 75, 100):
        pts = " ".join(f"{_pt(ring, dx, dy)[0]:.1f},{_pt(ring, dx, dy)[1]:.1f}" for dx, dy in dirs)
        grid_polygons.append(
            f'<polygon points="{pts}" fill="none" stroke="rgba(148,163,184,0.24)" stroke-width="1" />'
        )

    axis_lines = []
    for dx, dy in dirs:
        x2, y2 = _pt(100, dx, dy)
        axis_lines.append(
            f'<line x1="{cx}" y1="{cy}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="rgba(148,163,184,0.28)" stroke-width="1" />'
        )

    data_coords = [_pt(val, dx, dy) for val, (dx, dy) in zip(values, dirs)]
    data_poly_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in data_coords)
    dots = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#38bdf8" stroke="#ffffff" stroke-width="1.5" />'
        for x, y in data_coords
    )

    return f"""
    <svg viewBox="0 0 380 300" style="width:100%; max-width:380px; height:auto; display:block; margin:0 auto;" role="img" aria-label="Assessment score radar comparison">
      {"".join(grid_polygons)}
      {"".join(axis_lines)}
      <polygon points="{data_poly_pts}" fill="rgba(56,189,248,0.24)" stroke="#38bdf8" stroke-width="2.5" />
      {dots}
      <text x="190" y="26" text-anchor="middle" fill="#e2e8f0" font-size="12" font-weight="600">Overall</text>
      <text x="190" y="42" text-anchor="middle" fill="#7dd3fc" font-size="12" font-weight="700">{overall}/100</text>
      <text x="292" y="146" text-anchor="start" fill="#e2e8f0" font-size="12" font-weight="600">Communication</text>
      <text x="292" y="162" text-anchor="start" fill="#7dd3fc" font-size="12" font-weight="700">{comm}/100</text>
      <text x="190" y="264" text-anchor="middle" fill="#e2e8f0" font-size="12" font-weight="600">Technical</text>
      <text x="190" y="280" text-anchor="middle" fill="#7dd3fc" font-size="12" font-weight="700">{tech}/100</text>
      <text x="88" y="146" text-anchor="end" fill="#e2e8f0" font-size="12" font-weight="600">Answer Quality</text>
      <text x="88" y="162" text-anchor="end" fill="#7dd3fc" font-size="12" font-weight="700">{quality}/100</text>
    </svg>
    """.strip()


def _parse_transcript_turns(transcript: str) -> list[tuple[str, str]]:
    """Split a transcript string into organized (speaker, text) conversation turns."""
    turns: list[tuple[str, str]] = []
    current_speaker = ""
    current_lines: list[str] = []

    for raw_line in (transcript or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue

        match = re.match(r"^(Jordan|Candidate)\s*:\s*(.*)$", line, re.IGNORECASE)
        if match:
            if current_speaker and current_lines:
                turns.append((current_speaker, " ".join(current_lines).strip()))
            current_speaker = "Jordan" if match.group(1).lower() == "jordan" else "Candidate"
            first_text = match.group(2).strip()
            current_lines = [first_text] if first_text else []
        else:
            if current_speaker:
                current_lines.append(line)
            else:
                turns.append(("Transcript", line))

    if current_speaker and current_lines:
        turns.append((current_speaker, " ".join(current_lines).strip()))

    return turns


def _render_feedback_list(title: str, items: list[str], empty_message: str) -> None:
    """Render a dark-themed feedback card with escaped bullet items."""
    if items:
        list_html = "".join(
            f"<li style='margin-bottom:0.45rem; color:#e2e8f0;'>{html.escape(str(item))}</li>"
            for item in items
        )
        body_html = f"<ul style='margin:0.5rem 0 0 1.1rem; padding:0;'>{list_html}</ul>"
    else:
        body_html = f"<p class='card-text' style='margin-top:0.45rem;'>{html.escape(empty_message)}</p>"

    st.markdown(
        f"""
        <div class="glass-card" style="margin-bottom: 1rem;">
            <div class="card-title">{html.escape(title)}</div>
            {body_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_resume_evaluation_section(details: dict, report: dict) -> None:
    """Display resume-specific insights exclusively for Resume-Based interviews."""
    profile = details.get("resume_profile")
    if not isinstance(profile, dict) or not profile:
        return

    filename = html.escape(str(profile.get("filename") or "Uploaded resume"))
    skills = list(profile.get("programming_languages") or []) + list(
        profile.get("technical_skills") or []
    )
    projects = list(profile.get("projects") or [])

    skills_label = html.escape(", ".join(skills[:12])) if skills else "None explicitly extracted"
    if projects:
        proj_html = "".join(
            f"<li style='margin-bottom:0.35rem; color:#e2e8f0;'>{html.escape(str(p))}</li>"
            for p in projects[:4]
        )
        projects_block = f"<ul style='margin:0.35rem 0 0 1.1rem; padding:0;'>{proj_html}</ul>"
    else:
        projects_block = "<p class='card-text'>No separate project entries extracted from resume.</p>"

    # Surface resume/project-relevant feedback items if present, otherwise show summary guidance
    keywords = ("resume", "project", "claim", "skill", "experience", "consistent", "discrepanc")
    combined_notes = (
        list(report.get("strengths") or [])
        + list(report.get("weaknesses") or [])
        + list(report.get("mistakes") or [])
    )
    resume_notes = [
        item for item in combined_notes if any(kw in str(item).lower() for kw in keywords)
    ][:4]
    if resume_notes:
        notes_html = "".join(
            f"<li style='margin-bottom:0.35rem; color:#e2e8f0;'>{html.escape(str(n))}</li>"
            for n in resume_notes
        )
        consistency_block = f"<ul style='margin:0.35rem 0 0 1.1rem; padding:0;'>{notes_html}</ul>"
    else:
        consistency_block = (
            f"<p class='card-text'>{html.escape(str(report.get('summary', '')))}</p>"
        )

    st.markdown(
        """
        <div class="section-header">
            <div class="section-kicker">Resume Alignment</div>
            <h3 class="section-title">Resume-Based Evaluation</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="glass-card" style="margin-bottom: 1.25rem;">
            <p class="card-text" style="margin-bottom:0.75rem;">
                <strong>Evaluated Resume:</strong> <code>{filename}</code> &nbsp;|&nbsp;
                <strong>Technical Knowledge:</strong> {int(report.get('technical_score', 0))}/100 &nbsp;|&nbsp;
                <strong>Answer Quality:</strong> {int(report.get('answer_quality_score', 0))}/100
            </p>
            <p class="card-text" style="margin-bottom:0.65rem;">
                <strong>Claimed Skills &amp; Technologies:</strong> {skills_label}
            </p>
            <div class="card-text" style="margin-bottom:0.65rem;">
                <strong>Projects Referenced from Resume:</strong>
                {projects_block}
            </div>
            <div class="card-text">
                <strong>Project Understanding &amp; Resume Consistency Assessment:</strong>
                {consistency_block}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _build_interview_report_pdf(details, report, transcript, interview_date, duration_secs):
    """Create a downloadable PDF report. Requires the reportlab package."""
    from io import BytesIO
    from xml.sax.saxutils import escape
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4, rightMargin=17 * mm, leftMargin=17 * mm,
        topMargin=16 * mm, bottomMargin=16 * mm,
        title="Jordan AI Interview Evaluation Report",
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], alignment=TA_CENTER, textColor=colors.HexColor("#173B70"), spaceAfter=8))
    styles.add(ParagraphStyle(name="SectionHeading", parent=styles["Heading2"], textColor=colors.HexColor("#173B70"), spaceBefore=12, spaceAfter=6))
    styles.add(ParagraphStyle(name="SmallBody", parent=styles["BodyText"], fontSize=8.5, leading=12, spaceAfter=4))

    def para(value, style="SmallBody"):
        return Paragraph(escape(str(value or "—")).replace("\n", "<br/>"), styles[style])

    story = [para("Jordan – AI Interview Evaluation Report", "ReportTitle")]
    meta = [
        [para("Candidate", "Heading4"), para(details.get("name", "Not provided"))],
        [para("Role", "Heading4"), para(details.get("role", "Not provided"))],
        [para("Interview", "Heading4"), para(details.get("interview_type", "Not provided"))],
        [para("Difficulty", "Heading4"), para(details.get("difficulty", "Not provided"))],
        [para("Date", "Heading4"), para(interview_date or "Not recorded")],
        [para("Duration", "Heading4"), para(f"{duration_secs // 60:02d}:{duration_secs % 60:02d}" if duration_secs else "Not recorded")],
    ]
    table = Table(meta, colWidths=[35 * mm, 130 * mm])
    table.setStyle(TableStyle([("BACKGROUND", (0,0), (0,-1), colors.HexColor("#EAF1FB")), ("GRID", (0,0), (-1,-1), 0.35, colors.HexColor("#CBD5E1")), ("VALIGN", (0,0), (-1,-1), "TOP"), ("PADDING", (0,0), (-1,-1), 6)]))
    story.extend([table, Spacer(1, 8), para("Performance Scores", "SectionHeading")])
    score_rows = [["Assessment", "Score / 100"]]
    for label, key in [("Overall", "overall_score"), ("Communication", "communication_score"), ("Technical", "technical_score"), ("Answer Quality", "answer_quality_score")]:
        score_rows.append([label, str(report.get(key, 0))])
    score_table = Table(score_rows, colWidths=[120 * mm, 45 * mm])
    score_table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#173B70")), ("TEXTCOLOR", (0,0), (-1,0), colors.white), ("GRID", (0,0), (-1,-1), 0.35, colors.HexColor("#CBD5E1")), ("PADDING", (0,0), (-1,-1), 6)]))
    story.extend([score_table, para("Evaluation Summary", "SectionHeading"), para(report.get("summary", ""))])

    for title, key in [("Score Explanations", "score_explanations"), ("Strengths", "strengths"), ("Areas to Improve", "weaknesses"), ("Mistakes", "mistakes"), ("Suggestions", "suggestions"), ("Personalized Learning Roadmap", "learning_roadmap")]:
        story.append(para(title, "SectionHeading"))
        value = report.get(key, {})
        if isinstance(value, dict):
            for label, explanation in value.items():
                story.append(para(f"{label.replace('_', ' ').title()}: {explanation}"))
        elif isinstance(value, list) and value:
            for entry in value:
                story.append(para("• " + str(entry)))
        else:
            story.append(para("No items available."))

    questions = report.get("question_analysis", [])
    if questions:
        story.append(para("Question-by-Question Analysis", "SectionHeading"))
        for index, item in enumerate(questions, 1):
            block = [para(f"Question {index} – {item.get('score', 0)}/100", "Heading3"), para("Question: " + item.get("question", "")), para("Your answer: " + item.get("answer", "")), para("Feedback: " + item.get("feedback", "")), para("Score explanation: " + item.get("score_reason", "")), para("Suggested stronger answer: " + item.get("improved_answer", ""))]
            story.append(KeepTogether(block))

    if transcript:
        story.extend([para("Interview Transcript", "SectionHeading"), para(transcript)])
    doc.build(story)
    return buffer.getvalue()


def render_results_page() -> None:
    details = st.session_state.candidate_details

    if details:
        render_candidate_strip(details)

    report = st.session_state.interview_report

    st.markdown(
        """
        <div class="section-header">
            <div class="section-kicker">Results &amp; Evaluation</div>
            <h2 class="section-title">Performance Dashboard</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.interview_ended:
        st.info("No completed interview is available yet. Complete a live interview with Jordan first.")
        if st.button("📝 Go to Registration", type="primary"):
            go_to("register")
        return

    transcript_text = (st.session_state.interview_transcript or "").strip()
    if (
        transcript_text
        and st.session_state.interview_report is None
        and st.session_state.evaluation_error is None
        and not st.session_state.evaluation_started
    ):
        st.session_state.evaluation_started = True
        try:
            with st.spinner("Interview completed. Gemini is evaluating your actual answers..."):
                st.session_state.interview_report = evaluate_interview(
                    st.session_state.interview_transcript,
                    st.session_state.candidate_details,
                )
        except Exception as exc:
            st.session_state.evaluation_error = str(exc)
        finally:
            st.session_state.evaluation_started = False
        report = st.session_state.interview_report

    if st.session_state.evaluation_error:
        st.warning("Your interview ended, but Gemini evaluation is not ready.")
        st.error(st.session_state.evaluation_error)

        if st.session_state.raw_messages:
            with st.expander("View captured Tavus transcript data"):
                st.json(st.session_state.raw_messages)

        btn_col1, btn_col2, _ = st.columns([1.5, 1.5, 2.0])
        with btn_col1:
            if st.button("🔁 Retry Evaluation", type="primary", use_container_width=True):
                _retry_gemini_evaluation(redirect_to_results=False)
        with btn_col2:
            if (
                not st.session_state.interview_transcript
                and st.session_state.tavus_conversation_id
            ):
                if st.button("🔍 Fetch Transcript from Tavus", use_container_width=True):
                    _retry_fetch_tavus_transcript()
        return

    if not report:
        st.info("The interview is complete, but no evaluation report is available.")
        return

    # 1. Performance Overview
    overall_score = int(report.get("overall_score", 0))
    comm_score = int(report.get("communication_score", 0))
    tech_score = int(report.get("technical_score", 0))
    quality_score = int(report.get("answer_quality_score", 0))
    perf_level, perf_cls = _get_performance_level(overall_score)

    st.markdown(
        f"""
        <div class="perf-banner">
            <div>
                <div class="section-kicker" style="margin-bottom:0.2rem;">Performance Overview</div>
                <div style="font-size:1.15rem; font-weight:700; color:#f8fafc;">
                    Overall Interview Score: {overall_score}/100
                </div>
            </div>
            <div class="perf-badge {perf_cls}">Performance Level: {perf_level}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    score_items = [
        ("Overall Score", overall_score),
        ("Communication", comm_score),
        ("Technical Knowledge", tech_score),
        ("Answer Quality", quality_score),
    ]
    score_cols = st.columns(4)
    for column, (label, val) in zip(score_cols, score_items):
        with column:
            column.metric(label, f"{val}/100")

    # 2. Visual Analytics
    st.markdown(
        """
        <div class="section-header">
            <div class="section-kicker">Score Breakdown</div>
            <h3 class="section-title">Visual Analytics</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_radar, col_bars = st.columns([1.05, 1.25])
    with col_radar:
        radar_svg = _build_score_radar_svg(report)
        st.markdown(
            f"""
            <div class="glass-card">
                <div class="card-title" style="text-align:center; margin-bottom:0.35rem;">
                    Assessment Score Comparison
                </div>
                {radar_svg}
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_bars:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">Assessment Areas</div>', unsafe_allow_html=True)
        for label, val in score_items:
            area_level, _ = _get_performance_level(val)
            st.markdown(
                f"<div style='display:flex; justify-content:space-between; font-size:0.88rem; "
                f"color:#e2e8f0; margin-top:0.55rem; margin-bottom:0.2rem;'>"
                f"<span><strong>{html.escape(label)}</strong></span>"
                f"<span style='color:#7dd3fc;'>{val}/100 ({area_level})</span></div>",
                unsafe_allow_html=True,
            )
            st.progress(max(0.0, min(1.0, val / 100)))
        st.markdown("</div>", unsafe_allow_html=True)

    # 3. Interview Summary
    prep_mode = details.get("preparation_mode", MODE_NORMAL)
    mode_label = "Resume-Based" if prep_mode == MODE_RESUME else "Normal"
    interview_date = st.session_state.get("interview_date")
    duration_secs = int(st.session_state.get("interview_duration_seconds") or 0)

    summary_items = [
        ("Candidate Name", details.get("name", "Not provided")),
        ("Selected Job Role", details.get("role", "Not provided")),
        ("Interview Type", details.get("interview_type", "Not provided")),
        ("Difficulty Level", details.get("difficulty", "Not provided")),
        ("Preparation Mode", mode_label),
    ]
    if interview_date:
        summary_items.append(("Interview Date", str(interview_date)))
    if duration_secs > 0:
        mins, secs = divmod(duration_secs, 60)
        summary_items.append(("Duration", f"{mins:02d}:{secs:02d}"))

    kv_html = "".join(
        f'<div class="summary-kv"><div class="summary-kv-label">{html.escape(k)}</div>'
        f'<div class="summary-kv-val">{html.escape(str(v))}</div></div>'
        for k, v in summary_items
    )

    st.markdown(
        """
        <div class="section-header">
            <div class="section-kicker">Session Overview</div>
            <h3 class="section-title">Interview Summary</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="glass-card" style="margin-bottom: 1.1rem;">
            <div class="summary-grid">{kv_html}</div>
            <div style="margin-top: 1rem; padding-top: 0.9rem; border-top: 1px solid rgba(59,130,246,0.2);">
                <div class="card-title">📝 Final Summary</div>
                <p class="card-text">{html.escape(str(report.get("summary", "No summary was returned.")))}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 4. Resume-Based Evaluation (shown ONLY for Resume-Based interviews)
    is_resume_interview = prep_mode == MODE_RESUME or (
        prep_mode != MODE_NORMAL
        and isinstance(details.get("resume_profile"), dict)
        and bool(details.get("resume_profile"))
    )
    if is_resume_interview:
        _render_resume_evaluation_section(details, report)

    # 5. Personalized Feedback
    st.markdown(
        """
        <div class="section-header">
            <div class="section-kicker">Actionable Insights</div>
            <h3 class="section-title">Personalized Feedback</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )

    row1_left, row1_right = st.columns(2)
    with row1_left:
        _render_feedback_list(
            "💪 Strengths",
            report.get("strengths", []),
            "No specific strengths were identified in the transcript.",
        )
    with row1_right:
        _render_feedback_list(
            "⚠️ Weaknesses",
            report.get("weaknesses", []),
            "No specific weaknesses were identified in the transcript.",
        )

    row2_left, row2_right = st.columns(2)
    with row2_left:
        _render_feedback_list(
            "❗ Mistakes Made",
            report.get("mistakes", []),
            "No major mistakes were identified in the transcript.",
        )
    with row2_right:
        _render_feedback_list(
            "🎯 Areas Requiring Improvement",
            _derive_improvement_areas(report),
            "No specific improvement areas were flagged.",
        )

    _render_feedback_list(
        "🚀 Personalized Suggestions for Future Interviews",
        report.get("suggestions", []),
        "No additional suggestions were returned.",
    )

    # 6. Explain the scores
    explanations = report.get("score_explanations", {})
    if explanations:
        st.markdown('<div class="section-header"><div class="section-kicker">Transparent Evaluation</div><h3 class="section-title">Why You Received These Scores</h3></div>', unsafe_allow_html=True)
        explanation_labels = [
            ("Overall Performance", "overall_score"),
            ("Communication", "communication_score"),
            ("Technical Knowledge", "technical_score"),
            ("Answer Quality", "answer_quality_score"),
        ]
        for label, key in explanation_labels:
            with st.expander(label):
                st.write(explanations.get(key, "Not enough transcript evidence to explain this score."))

    # 7. Question-by-question analysis
    question_items = report.get("question_analysis", [])
    st.markdown('<div class="section-header"><div class="section-kicker">Answer Review</div><h3 class="section-title">Question-by-Question Analysis</h3></div>', unsafe_allow_html=True)
    if question_items:
        for index, item in enumerate(question_items, 1):
            with st.expander(f"Question {index} · Score {item.get('score', 0)}/100", expanded=(index == 1)):
                st.markdown("**Jordan's question**")
                st.write(item.get("question") or "Not available")
                st.markdown("**Your answer**")
                st.write(item.get("answer") or "Not available")
                st.markdown("**Feedback**")
                st.write(item.get("feedback") or "No feedback returned.")
                st.markdown("**Why this score?**")
                st.write(item.get("score_reason") or "No score explanation returned.")
                st.markdown("**Suggested stronger answer**")
                st.info(item.get("improved_answer") or "No alternative answer was generated.")
    else:
        st.info("Question-wise feedback was not available for this transcript. The overall evaluation below is still available.")

    # 8. Personalized learning roadmap
    st.markdown('<div class="section-header"><div class="section-kicker">Next Steps</div><h3 class="section-title">Your Learning Roadmap</h3></div>', unsafe_allow_html=True)
    roadmap_items = report.get("learning_roadmap", [])
    if roadmap_items:
        for index, item in enumerate(roadmap_items, 1):
            st.markdown(f"**{index}.** {item}")
    else:
        st.info("No learning roadmap was returned. Use the personalized suggestions above as your next steps.")

    # 9. Downloadable PDF evaluation report
    st.markdown('<div class="section-header"><div class="section-kicker">Take It With You</div><h3 class="section-title">Download Interview Report</h3></div>', unsafe_allow_html=True)
    try:
        pdf_bytes = _build_interview_report_pdf(
            details, report, st.session_state.interview_transcript or "",
            interview_date, duration_secs,
        )
        safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(details.get("name", "Candidate"))).strip("_") or "Candidate"
        st.download_button(
            "⬇️ Download Evaluation as PDF", data=pdf_bytes,
            file_name=f"Jordan_Interview_Report_{safe_name}.pdf",
            mime="application/pdf", use_container_width=True,
        )
    except ImportError:
        st.warning("PDF export needs the reportlab package. Add 'reportlab' to requirements.txt and redeploy the app.")
    except Exception as exc:
        st.warning(f"The PDF report could not be generated: {exc}")

    # 10. Organized Interview Transcript
    if st.session_state.interview_transcript:
        with st.expander("💬 View Organized Interview Transcript", expanded=False):
            turns = _parse_transcript_turns(st.session_state.interview_transcript)
            if turns and any(speaker in ("Jordan", "Candidate") for speaker, _ in turns):
                for speaker, text in turns:
                    role_cls = "jordan" if speaker == "Jordan" else "candidate"
                    speaker_label = (
                        "Jordan (AI Interviewer)" if speaker == "Jordan" else "Candidate (You)"
                    )
                    st.markdown(
                        f"""
                        <div class="transcript-turn {role_cls}">
                            <div class="transcript-speaker">{html.escape(speaker_label)}</div>
                            <p class="transcript-text">{html.escape(text)}</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.text(st.session_state.interview_transcript)

    if st.session_state.session_id:
        st.caption(f"Tavus Conversation ID: {st.session_state.session_id}")

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("🔄 Start Another Interview", type="primary", use_container_width=True):
            reset_interview_session()
            go_to("register")
    with col_b:
        if st.button("🏠 Back to Home", use_container_width=True):
            go_to("home")


# ==========================================
# PAGE ROUTER & FOOTER
# ==========================================

page = st.session_state.current_page

if page == "home":
    render_home_page()
elif page == "register":
    render_registration_page()
elif page == "interview":
    render_interview_page()
elif page == "results":
    render_results_page()
else:
    render_home_page()

st.markdown(
    """
    <div class="app-footer">
        AI Interviewer – Jordan &nbsp;|&nbsp; Powered by Tavus AI &amp; Google Gemini
    </div>
    """,
    unsafe_allow_html=True,
)
