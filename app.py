import os
import re
import tempfile

import streamlit as st
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from openai import OpenAI


st.set_page_config(page_title="AI Lecture Tutor", layout="wide")

load_dotenv()
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

MODULE_PROFILES = {
    "Computational Creativity": {
        "focus": "computational creativity, generative systems, creative AI, algorithmic creation, human-computer co-creativity",
        "style": "Explain ideas in terms of creative systems, originality, generation, and how computation supports creative practice."
    },
    "SciArt and Big Data Analysis": {
        "focus": "sciart, visualisation, data interpretation, big data, artistic representation of scientific information",
        "style": "Explain ideas using examples from data visualisation, scientific communication, and artistic interpretation of complex datasets."
    },
    "Developmental Computing": {
        "focus": "developmental systems, learning processes, adaptive behaviour, growth, emergence, computational development",
        "style": "Explain ideas in terms of progression, adaptation, emergent behaviour, and system development over time."
    },
    "Database and Domain Modelling": {
        "focus": "database design, ER models, schemas, entities, relationships, normalisation, domain modelling",
        "style": "Explain ideas clearly and structurally, focusing on data organisation, relationships, system logic, and modelling decisions."
    },
    "Entertainment Technology": {
        "focus": "interactive systems, immersive media, audience engagement, entertainment experiences, real-time systems",
        "style": "Explain ideas through interactivity, user engagement, entertainment design, and the technical systems behind digital experiences."
    },
    "Digital Arts Lab": {
        "focus": "digital art practice, experimentation, multimedia creation, tools, prototyping, artistic workflows",
        "style": "Explain ideas using creative workflows, experimentation, tools, and practical artistic outcomes."
    },
    "Creativity and Computing": {
        "focus": "creative practice, computation, digital creativity, creative problem solving, technology-supported expression",
        "style": "Explain ideas in a broad Creative Computing context, linking technical concepts to artistic and creative outcomes."
    },
    "Games and Gamification": {
        "focus": "game mechanics, player experience, engagement, motivation, reward systems, gamification design",
        "style": "Explain ideas in terms of gameplay, motivation, interaction, and how systems are designed to engage users."
    }
}

st.title("AI-Powered Multimedia Learning Tutor")
st.write("Upload lecture audio to generate a transcript, summary, key points, tutor responses, and revision questions.")


@st.cache_resource
def load_whisper():
    return WhisperModel("small", device="cpu", compute_type="int8")


def limit_transcript(transcript: str, max_chars: int = 12000) -> str:
    """
    Limits transcript length without cutting mid-sentence.
    This helps control API cost and avoids sending overly long prompts.
    """
    if len(transcript) <= max_chars:
        return transcript

    sentences = re.split(r'(?<=[.!?])\s+', transcript)
    result = ""

    for sentence in sentences:
        if len(result) + len(sentence) > max_chars:
            break
        result += sentence + " "

    return result.strip()


def transcribe_audio(path: str) -> str:
    model = load_whisper()
    segments, _ = model.transcribe(path, beam_size=5)
    text_parts = [seg.text.strip() for seg in segments]
    return " ".join(text_parts).strip()


def summarize_text_openai(transcript: str, module_name: str) -> str:
    profile = MODULE_PROFILES[module_name]
    safe_transcript = limit_transcript(transcript)

    prompt = f"""
You are a helpful tutor for a Creative Computing student.

Module: {module_name}
Module focus: {profile['focus']}
Teaching style: {profile['style']}

Your job is to turn the lecture into useful study material for a student on this module.
Make the response feel relevant to {module_name}, even if the lecture itself is broad.

Summarise the following lecture transcript.

Return the answer in this format:
1. Lecture Overview
2. Key Concepts
3. Why This Matters in {module_name}
4. Tools / Techniques Mentioned
5. Simple Revision Notes

Keep the explanation clear, student-friendly, and relevant to Creative Computing.

Lecture transcript:
{safe_transcript}
"""

    response = client.responses.create(
        model="gpt-5.4-mini",
        input=prompt
    )
    return response.output_text.strip()


def answer_question_openai(transcript: str, module_name: str, question: str) -> str:
    profile = MODULE_PROFILES[module_name]
    safe_transcript = limit_transcript(transcript)

    prompt = f"""
You are a Creative Computing tutor.

Module: {module_name}
Module focus: {profile['focus']}
Teaching style: {profile['style']}

Use only the lecture content below when answering.
If the answer is not in the lecture, say that clearly.

Your answer should feel useful to a student studying {module_name}.

Lecture transcript:
{safe_transcript}

Student question:
{question}

Respond in this structure:
- Direct answer
- Simpler explanation
- Example relevant to {module_name}
- Practical takeaway for a Creative Computing student
"""

    response = client.responses.create(
        model="gpt-5.4-mini",
        input=prompt
    )
    return response.output_text.strip()


def generate_revision_questions(transcript: str, module_name: str) -> str:
    profile = MODULE_PROFILES[module_name]
    safe_transcript = limit_transcript(transcript)

    prompt = f"""
You are a tutor for the Creative Computing module: {module_name}.

Module focus: {profile['focus']}
Teaching style: {profile['style']}

Using only the lecture transcript below, generate 5 revision questions.
Each question should include a short model answer.

Make the questions useful for a student revising this module.

Transcript:
{safe_transcript}
"""

    response = client.responses.create(
        model="gpt-5.4-mini",
        input=prompt
    )
    return response.output_text.strip()


def extract_key_points(transcript: str, max_points: int = 6):
    sents = re.split(r'(?<=[.!?])\s+', transcript)
    sents = [s.strip() for s in sents if len(s.strip()) > 25]

    signals = [
        "important", "key", "remember", "means", "because",
        "for example", "so", "therefore", "workflow", "process",
        "design", "creative", "interaction", "user", "system",
        "data", "model", "game", "art", "technology"
    ]

    scored = []
    for s in sents:
        score = sum(1 for w in signals if w in s.lower())
        score += min(len(s) / 120, 1.0)
        scored.append((score, s))

    scored.sort(reverse=True, key=lambda x: x[0])
    points = [s for _, s in scored[:max_points]]

    if not points:
        points = sents[:max_points]

    return points


def build_export_text(module_name: str, transcript: str, summary: str, key_points, revision_questions: str = "") -> str:
    points_text = "\n".join([f"- {p}" for p in key_points])

    export_text = f"""
AI-Powered Multimedia Learning Tutor Notes

MODULE CONTEXT
{module_name}

SUMMARY
{summary}

KEY POINTS
{points_text}

"""

    if revision_questions:
        export_text += f"""
REVISION QUESTIONS
{revision_questions}

"""

    export_text += f"""
TRANSCRIPT
{transcript}
"""

    return export_text.strip()


def test_openai_connection():
    response = client.responses.create(
        model="gpt-5.4-mini",
        input="Say exactly: OpenAI connection successful."
    )
    return response.output_text.strip()


module_choice = st.selectbox(
    "Select module",
    list(MODULE_PROFILES.keys())
)

uploaded = st.file_uploader(
    "Upload an audio file (mp3/wav/m4a/mp4)",
    type=["mp3", "wav", "m4a", "mp4"]
)

with st.expander("System Test"):
    if st.button("Test OpenAI connection"):
        try:
            st.success(test_openai_connection())
        except Exception as e:
            st.error(f"OpenAI test failed: {e}")

if uploaded:
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded.name)[1]) as tmp:
        tmp.write(uploaded.read())
        audio_path = tmp.name

    st.audio(uploaded)

    if st.button("Generate Learning Materials"):
        try:
            with st.spinner("Transcribing audio with Whisper..."):
                transcript = transcribe_audio(audio_path)

            with st.spinner("Generating summary with OpenAI..."):
                summary = summarize_text_openai(transcript, module_choice)

            key_points = extract_key_points(transcript)

            st.session_state["transcript"] = transcript
            st.session_state["summary"] = summary
            st.session_state["key_points"] = key_points
            st.session_state["module_choice"] = module_choice
            st.session_state["revision_questions"] = ""

        except Exception as e:
            st.error(f"Something went wrong: {e}")

    if "transcript" in st.session_state:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Transcript")
            st.text_area(
                "Full transcript",
                st.session_state["transcript"],
                height=320
            )

        with col2:
            st.subheader("Summary")
            st.write(st.session_state["summary"])

            st.subheader("Key Points")
            for p in st.session_state["key_points"]:
                st.write(f"• {p}")

        st.divider()

        st.subheader("Ask the AI Tutor")
        q = st.text_input("Ask a question about the lecture")

        if st.button("Ask"):
            if not q.strip():
                st.warning("Please enter a question first.")
            else:
                try:
                    with st.spinner("Generating tutor response..."):
                        ans = answer_question_openai(
                            st.session_state["transcript"],
                            st.session_state.get("module_choice", module_choice),
                            q
                        )
                    st.write(ans)
                except Exception as e:
                    st.error(f"Question answering failed: {e}")

        st.divider()

        st.subheader("Revision Support")

        if st.button("Generate Revision Questions"):
            try:
                with st.spinner("Generating revision questions..."):
                    revision_questions = generate_revision_questions(
                        st.session_state["transcript"],
                        st.session_state.get("module_choice", module_choice)
                    )

                st.session_state["revision_questions"] = revision_questions
                st.write(revision_questions)

            except Exception as e:
                st.error(f"Revision question generation failed: {e}")

        if st.session_state.get("revision_questions"):
            st.subheader("Saved Revision Questions")
            st.write(st.session_state["revision_questions"])

        export_notes = build_export_text(
            st.session_state.get("module_choice", module_choice),
            st.session_state["transcript"],
            st.session_state["summary"],
            st.session_state["key_points"],
            st.session_state.get("revision_questions", "")
        )

        st.download_button(
            label="Download Study Notes",
            data=export_notes,
            file_name="lecture_study_notes.txt",
            mime="text/plain"
        )