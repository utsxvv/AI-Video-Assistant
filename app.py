"""AI Video Assistant — Streamlit UI.

Run with:  streamlit run app.py
Reuses the same core/utils modules as main.py (main.py is not modified).
"""

import re
import shutil
import tempfile
import time
import traceback
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# --------------------------------------------------------------------------- #
# Page config (must be the first Streamlit call)
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="VidNote: Video Assistant",
    page_icon=":material/movie:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --------------------------------------------------------------------------- #
# Backend imports (same modules main.py uses)
# --------------------------------------------------------------------------- #
try:
    from utils.audio_processor import process_input
    from core.transcriber import transcribe_all
    from core.summarize import summarize_transcript, generate_title
    from core.extractor import (
        extract_action_items,
        extract_key_decisions,
        extract_questions,
    )
    from core.rag_engine import build_rag_chain, ask_question
except Exception as exc:  # pragma: no cover
    st.error(
        "Could not import the backend modules. Run this app from the same "
        "folder as `main.py` (the one containing `core/` and `utils/`)."
    )
    st.exception(exc)
    st.stop()

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --accent: #B38B6D;
    --line: rgba(128, 128, 128, 0.35);
    --muted: #808080;
    --mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}
html, body, [class*="css"], .stApp {
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
}
#MainMenu, footer {visibility: hidden;}
.block-container {
    max-width: 1280px; padding: 3rem 1.5rem 6rem; min-height: 100dvh;
}

/* ---- motion: opacity + transform only ---- */
@keyframes rise {
    from {opacity: 0; transform: translateY(16px);}
    to   {opacity: 1; transform: translateY(0);}
}
@keyframes sweep {
    from {transform: translateX(-100%);}
    to   {transform: translateX(100%);}
}
.rise {animation: rise 420ms ease-out both;}
.stTabs, [data-testid="stFileUploader"], .steps {animation: rise 420ms ease-out both;}
[data-testid="stColumn"]:nth-child(1) [data-testid="stMetric"] {animation: rise 420ms ease-out both;}
[data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"] {animation: rise 420ms 80ms ease-out both;}
[data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"] {animation: rise 420ms 160ms ease-out both;}
[data-testid="stColumn"]:nth-child(4) [data-testid="stMetric"] {animation: rise 420ms 240ms ease-out both;}

/* ---- type ---- */
.label-caps {
    font-size: .75rem; font-weight: 500; letter-spacing: .12em;
    text-transform: uppercase; color: var(--muted);
}
.hero-title {
    font-size: clamp(2.5rem, 5vw, 4rem); font-weight: 700;
    line-height: 1.05; letter-spacing: -0.03em; margin: .9rem 0 1.2rem;
}
.hero-copy {font-size: 1.05rem; line-height: 1.6; max-width: 46ch; color: var(--muted);}
.rule {border: 0; border-top: 1px solid var(--line); margin: 2.5rem 0 2rem;}
.video-title {
    font-size: 2.25rem; font-weight: 700; letter-spacing: -0.02em;
    line-height: 1.15; margin: .4rem 0 .4rem; max-width: 30ch;
}
.meta {font-family: var(--mono); font-size: .8rem; color: var(--muted); word-break: break-all;}

/* ---- components: sharp edges ---- */
.stButton > button, .stDownloadButton > button,
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-secondary"] {
    border-radius: 0 !important; font-weight: 600; padding: 12px 20px;
    transition: transform 200ms ease-out, box-shadow 200ms ease-out, background-color 200ms ease-out;
}
[data-testid="stBaseButton-primary"] {border: 1px solid var(--accent);}
[data-testid="stBaseButton-secondary"] {border: 1.5px solid var(--line);}
.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-1px); box-shadow: 0 2px 12px rgba(0, 0, 0, .12);
}
.stButton > button:active, .stDownloadButton > button:active {transform: translateY(0);}

[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="textarea"],
textarea, [data-testid="stFileUploaderDropzone"], [data-testid="stChatInput"],
[data-testid="stChatInput"] > div {border-radius: 0 !important;}
[data-baseweb="input"], [data-baseweb="textarea"], [data-testid="stFileUploaderDropzone"] {
    border: 1px solid var(--line) !important;
}
[data-baseweb="input"]:focus-within, [data-baseweb="textarea"]:focus-within {
    outline: 2px solid var(--accent); outline-offset: 2px;
}
label p, [data-testid="stWidgetLabel"] p {
    font-size: .75rem !important; font-weight: 500 !important;
    letter-spacing: .12em; text-transform: uppercase; color: var(--muted);
}

div[data-testid="stMetric"] {
    border: 1px solid var(--line); border-radius: 0; padding: 18px 20px;
    box-shadow: 0 2px 12px rgba(0, 0, 0, .06);
}
div[data-testid="stMetricLabel"] p {color: var(--muted);}
div[data-testid="stMetricValue"] {font-family: var(--mono); font-weight: 500;}

.stTabs [data-baseweb="tab-list"] {gap: 0; border-bottom: 1px solid var(--line);}
.stTabs [data-baseweb="tab"] {padding: 12px 20px; font-weight: 500;}
.stTabs [aria-selected="true"] {font-weight: 600;}
.stTabs [data-baseweb="tab-highlight"] {background-color: var(--accent); height: 2px;}

[data-testid="stChatMessage"] {border-radius: 0; border: 1px solid var(--line); background: transparent;}
[data-testid="stExpander"] {border-radius: 0;}
[data-testid="stAlert"] {border-radius: 0;}
[data-testid="stSidebar"] {border-right: 1px solid var(--line);}

/* ---- processing steps ---- */
.steps {border-top: 1px solid var(--line); margin: 1.5rem 0 1rem;}
.step {
    display: grid; grid-template-columns: 3rem 1fr auto; gap: 1rem;
    align-items: center; padding: .85rem 0 .85rem .9rem;
    border-bottom: 1px solid var(--line); border-left: 2px solid transparent;
}
.step .n {font-family: var(--mono); font-size: .8rem; color: var(--muted);}
.step .s {font-size: .75rem; font-weight: 500; letter-spacing: .12em; text-transform: uppercase; color: var(--muted);}
.step.done {opacity: .55;}
.step.active {border-left-color: var(--accent); font-weight: 600;}
.step.active .s {color: var(--accent);}

/* ---- skeleton (no spinners) ---- */
.skel {position: relative; overflow: hidden; height: .9rem; margin: .55rem 0; background: var(--line);}
.skel::after {
    content: ""; position: absolute; inset: 0;
    background: linear-gradient(90deg, transparent, rgba(255, 255, 255, .35), transparent);
    animation: sweep 1.4s ease-in-out infinite;
}

/* ---- empty state ---- */
.empty {text-align: center; padding: 2.5rem 1rem 1.5rem; border: 1px dashed var(--line); margin-bottom: 1rem;}
.empty svg {stroke: var(--accent);}
.empty .t {font-weight: 600; margin-top: .8rem;}
.empty .d {color: var(--muted); font-size: .9rem;}

.footer-note {color: var(--muted); font-size: .8rem; margin-top: 4rem;}

@media (max-width: 768px) {
    .block-container {padding: 2rem 1rem 4rem;}
    .step {grid-template-columns: 2.2rem 1fr auto;}
}

/* ---- SaaS shell ---- */
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"], [data-testid="stSidebarNav"] {display: none !important;}
header[data-testid="stHeader"] {display: none;}
.block-container {padding-top: 1.25rem;}

.topbar {
    display: flex; align-items: center; gap: .7rem;
    padding: .35rem 0 1rem; border-bottom: 1px solid var(--line);
}
.topbar .mark {width: 22px; height: 22px; background: var(--accent); position: relative;}
.topbar .mark::after {content: ""; position: absolute; left: 6px; top: 6px; width: 10px; height: 10px; background: currentColor;}
.topbar .brand {font-weight: 700; letter-spacing: -0.01em; font-size: 1.05rem;}
.topbar .tag {
    margin-left: .4rem; padding: .1rem .5rem; font-size: .7rem; font-weight: 500;
    letter-spacing: .1em; text-transform: uppercase; border: 1px solid var(--line); color: var(--muted);
}

.hero-title {font-size: clamp(2.5rem, 5vw, 3.75rem);}
.checks {list-style: none; padding: 0; margin: 1.6rem 0 0;}
.checks li {display: flex; gap: .7rem; align-items: baseline; padding: .55rem 0; border-top: 1px solid var(--line); font-size: .95rem;}
.checks li:last-child {border-bottom: 1px solid var(--line);}
.checks .k {font-family: var(--mono); font-size: .75rem; color: var(--accent); min-width: 2rem;}

[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 0 !important;}
.card-title {font-weight: 700; font-size: 1.15rem; letter-spacing: -0.01em; margin-bottom: .2rem;}
.card-sub {color: var(--muted); font-size: .9rem; margin-bottom: 1rem;}

.section {display: grid; grid-template-columns: 4fr 8fr; gap: 2rem; padding: 2.5rem 0; border-top: 1px solid var(--line);}
.section h3 {margin: 0; font-size: 1.5rem; letter-spacing: -0.01em;}
.rows {display: grid; gap: 0;}
.row {display: grid; grid-template-columns: 3rem 14rem 1fr; gap: 1rem; padding: 1rem 0; border-bottom: 1px solid var(--line);}
.row:first-child {padding-top: 0;}
.row .n {font-family: var(--mono); font-size: .8rem; color: var(--accent);}
.row .h {font-weight: 600;}
.row .d {color: var(--muted);}

.panel-head {display: flex; justify-content: space-between; align-items: baseline; margin-bottom: .6rem;}
.panel-title {font-weight: 700; font-size: 1.05rem;}

.proc {max-width: 720px; margin: 4rem auto 0;}
.proc h2 {font-size: 1.75rem; letter-spacing: -0.02em; margin: .3rem 0 .4rem;}

@media (max-width: 768px) {
    .section {grid-template-columns: 1fr; gap: 1rem;}
    .row {grid-template-columns: 2.2rem 1fr; }
    .row .d {grid-column: 2;}
}
@media (prefers-reduced-motion: reduce) {
    * {animation: none !important; transition: none !important;}
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# Constants & helpers
# --------------------------------------------------------------------------- #
MEDIA_TYPES = ["mp4", "mov", "mkv", "avi", "webm", "mp3", "wav", "m4a", "ogg", "flac"]
URL_PATTERN = re.compile(r"^https?://", re.IGNORECASE)
SUGGESTED_QUESTIONS = [
    "What is this video about?",
    "What are the main takeaways?",
    "Who are the speakers or people mentioned?",
    "What should I do after watching this?",
]


def init_state() -> None:
    defaults = {"result": None, "messages": [], "source_label": "", "error": None}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def fmt_duration(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 60}m {seconds % 60:02d}s" if seconds >= 60 else f"{seconds}s"


def build_report(result: dict) -> str:
    """Markdown report for download."""
    return (
        f"# {result['title']}\n\n"
        f"_Generated by VidNote on "
        f"{datetime.now():%Y-%m-%d %H:%M}_\n\n"
        f"## Summary\n\n{result['summary']}\n\n"
        f"## Action Items\n\n{result['action_items']}\n\n"
        f"## Key Decisions\n\n{result['key_decisions']}\n\n"
        f"## Open Questions\n\n{result['open_questions']}\n"
    )


def build_chat_export(messages: list) -> str:
    lines = ["# Chat with video\n"]
    for m in messages:
        who = "You" if m["role"] == "user" else "Assistant"
        lines.append(f"**{who}:** {m['content']}\n")
    return "\n".join(lines)


def safe_filename(text: str) -> str:
    cleaned = re.sub(r"[^\w\- ]+", "", text).strip().replace(" ", "_")
    return cleaned[:60] or "video_analysis"


STEPS = [
    "Process audio",
    "Transcribe",
    "Generate title",
    "Write summary",
    "Extract action items",
    "Extract key decisions",
    "Find open questions",
    "Build chat index",
]


def steps_html(active: int) -> str:
    rows = []
    for i, label in enumerate(STEPS):
        if i < active:
            cls, state = "done", "Done"
        elif i == active:
            cls, state = "active", "In progress"
        else:
            cls, state = "", "Queued"
        rows.append(
            f'<div class="step {cls}"><span class="n">{i + 1:02d}</span>'
            f'<span>{label}</span><span class="s">{state}</span></div>'
        )
    return '<div class="steps">' + "".join(rows) + "</div>"


def analyze(source: str, paint) -> dict:
    """Run the same steps as main.run_pipeline, reporting progress to the UI."""
    start = time.perf_counter()

    paint(0)
    chunks = process_input(source)
    if not chunks:
        raise ValueError("No audio chunks were generated. Check the link or file.")

    paint(1)
    transcript = transcribe_all(chunks)
    if not transcript or not transcript.strip():
        raise ValueError("Transcription is empty. The video may have no speech.")

    paint(2)
    title = generate_title(transcript)

    paint(3)
    summary = summarize_transcript(transcript)

    paint(4)
    action_items = extract_action_items(transcript)

    paint(5)
    decisions = extract_key_decisions(transcript)

    paint(6)
    questions = extract_questions(transcript)

    paint(7)
    rag_chain = build_rag_chain(transcript)

    paint(8)
    return {
        "title": str(title).strip().strip('"'),
        "transcript": transcript,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain,
        "chunks": len(chunks),
        "processing_time": time.perf_counter() - start,
    }


def start_job(source: str, label: str, cleanup_dir: str | None = None) -> None:
    st.session_state.job = {"source": source, "label": label, "cleanup": cleanup_dir}
    st.session_state.error = None
    st.rerun()


def reset_all() -> None:
    st.session_state.result = None
    st.session_state.messages = []
    st.session_state.source_label = ""
    st.session_state.error = None
    st.rerun()


# --------------------------------------------------------------------------- #
# Views
# --------------------------------------------------------------------------- #
ICON_CHAT = (
    '<svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke-width="1.5" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>'
)


def render_topbar(show_new: bool = False) -> None:
    left, right = st.columns([5, 2], vertical_alignment="center")
    left.markdown(
        '<div class="topbar"><span class="mark"></span>'
        '<span class="brand">VidNote: Video Assistant</span><span class="tag">Beta</span></div>',
        unsafe_allow_html=True,
    )
    if show_new:
        with right:
            if st.button("New analysis", icon=":material/add:", type="primary", use_container_width=True):
                reset_all()


def render_landing() -> None:
    render_topbar()
    st.write("")
    left, right = st.columns([7, 5], gap="large", vertical_alignment="center")

    with left:
        st.markdown(
            '<div class="rise"><span class="label-caps">Video intelligence</span>'
            '<div class="hero-title">Every video, searchable and summarised.</div>'
            '<div class="hero-copy">Add a link or a file. Get a structured summary, '
            "action items, decisions and open questions, and a chat that answers "
            "from the transcript.</div>"
            '<ul class="checks">'
            '<li><span class="k">01</span>YouTube links, video and audio files</li>'
            '<li><span class="k">02</span>Answers grounded in the transcript</li>'
            '<li><span class="k">03</span>Export reports as Markdown</li></ul></div>',
            unsafe_allow_html=True,
        )

    with right:
        with st.container(border=True):
            st.markdown(
                '<div class="card-title">Analyze a video</div>'
                '<div class="card-sub">Choose a source to get started.</div>',
                unsafe_allow_html=True,
            )
            err = st.session_state.get("error")
            if err:
                st.error(err[0])
                with st.expander("Technical details"):
                    st.code(err[1])

            tab_url, tab_file = st.tabs(["YouTube link", "Upload file"])
            with tab_url:
                url = st.text_input(
                    "Video link", placeholder="https://www.youtube.com/watch?v=..."
                ).strip()
                if st.button(
                    "Analyze video", icon=":material/arrow_forward:",
                    type="primary", use_container_width=True, key="go_url",
                ):
                    if not url:
                        st.warning("Enter a video link.")
                    elif not URL_PATTERN.match(url):
                        st.warning("The link must start with http:// or https://")
                    else:
                        start_job(url, url)
            with tab_file:
                file = st.file_uploader(
                    "Media file", type=MEDIA_TYPES,
                    help="Supported: " + ", ".join(MEDIA_TYPES),
                )
                if st.button(
                    "Analyze file", icon=":material/arrow_forward:",
                    type="primary", use_container_width=True, key="go_file",
                ):
                    if file is None:
                        st.warning("Choose a file first.")
                    else:
                        tmp_dir = tempfile.mkdtemp(prefix="video_assistant_")
                        path = Path(tmp_dir) / Path(file.name).name
                        path.write_bytes(file.getbuffer())
                        start_job(str(path), file.name, cleanup_dir=tmp_dir)
            st.caption("Up to 500 MB. Media is processed for this session only.")

    st.markdown(
        '<div class="section"><div><span class="label-caps">Output</span>'
        "<h3>What you get</h3></div><div class=\"rows\">"
        '<div class="row"><span class="n">01</span><span class="h">Summary</span>'
        '<span class="d">A concise overview and a generated title.</span></div>'
        '<div class="row"><span class="n">02</span><span class="h">Action items</span>'
        '<span class="d">Tasks and follow-ups mentioned in the video.</span></div>'
        '<div class="row"><span class="n">03</span><span class="h">Key decisions</span>'
        '<span class="d">What was agreed, and what changed.</span></div>'
        '<div class="row"><span class="n">04</span><span class="h">Open questions</span>'
        '<span class="d">Items that were raised and left unresolved.</span></div>'
        '<div class="row"><span class="n">05</span><span class="h">Chat</span>'
        '<span class="d">Ask follow-up questions, answered from the transcript.</span></div>'
        "</div></div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="footer-note">VidNote: Video Assistant. Built with retrieval-augmented generation.</div>',
        unsafe_allow_html=True,
    )


def render_processing(job: dict) -> None:
    render_topbar()
    _, mid, _ = st.columns([1, 6, 1])
    with mid:
        st.markdown(
            '<div class="proc rise"><span class="label-caps">Processing</span>'
            "<h2>Analyzing your video</h2>"
            f'<div class="meta">{job["label"]}</div></div>',
            unsafe_allow_html=True,
        )
        bar = st.progress(0.0)
        box = st.empty()

        def paint(active: int) -> None:
            box.markdown(steps_html(active), unsafe_allow_html=True)
            bar.progress(min(active / len(STEPS), 1.0))

        try:
            result = analyze(job["source"], paint)
        except Exception as exc:
            st.session_state.error = (f"Analysis failed: {exc}", traceback.format_exc())
        else:
            st.session_state.result = result
            st.session_state.messages = []
            st.session_state.source_label = job["label"]
        finally:
            if job.get("cleanup"):
                shutil.rmtree(job["cleanup"], ignore_errors=True)
    st.rerun()


def render_chat_panel(result: dict) -> None:
    st.markdown(
        '<div class="panel-head"><span class="panel-title">Ask the video</span>'
        '<span class="label-caps">From transcript</span></div>',
        unsafe_allow_html=True,
    )
    box = st.container(height=520, border=True)
    question = st.chat_input("Ask about the video")
    question = question or st.session_state.pop("pending_question", None)

    with box:
        if not st.session_state.messages and not question:
            st.markdown(
                f'<div class="empty">{ICON_CHAT}<div class="t">No questions yet</div>'
                '<div class="d">Try a suggestion or type your own below.</div></div>',
                unsafe_allow_html=True,
            )
            for i, q in enumerate(SUGGESTED_QUESTIONS):
                if st.button(q, key=f"sugg_{i}", use_container_width=True):
                    st.session_state.pending_question = q
                    st.rerun()

        for m in st.session_state.messages:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m.get("elapsed") is not None:
                    st.caption(f"{m['elapsed']:.1f}s")

        if question:
            question = question.strip()
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                holder = st.empty()
                holder.markdown(
                    '<div class="skel" style="width:90%"></div>'
                    '<div class="skel" style="width:75%"></div>'
                    '<div class="skel" style="width:60%"></div>',
                    unsafe_allow_html=True,
                )
                try:
                    t0 = time.perf_counter()
                    answer = ask_question(result["rag_chain"], question)
                    elapsed = time.perf_counter() - t0
                    holder.markdown(answer)
                    st.caption(f"{elapsed:.1f}s")
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "elapsed": elapsed}
                    )
                except Exception as exc:
                    msg = f"The question could not be answered: {exc}"
                    holder.error(msg)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": msg, "elapsed": None}
                    )

    if st.session_state.messages:
        a, b = st.columns(2)
        if a.button("Clear chat", icon=":material/delete:", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        b.download_button(
            "Export chat", build_chat_export(st.session_state.messages),
            icon=":material/download:", file_name="chat.md",
            mime="text/markdown", use_container_width=True,
        )


def render_results() -> None:
    result = st.session_state.result
    render_topbar(show_new=True)
    st.write("")

    head, dl1, dl2 = st.columns([6, 1.3, 1.3], vertical_alignment="bottom")
    head.markdown(
        '<div class="rise"><span class="label-caps">Analysis</span>'
        f'<div class="video-title">{result["title"]}</div>'
        f'<div class="meta">{st.session_state.source_label}</div></div>',
        unsafe_allow_html=True,
    )
    base = safe_filename(result["title"])
    dl1.download_button(
        "Report", build_report(result), icon=":material/download:",
        file_name=f"{base}_report.md", mime="text/markdown", use_container_width=True,
    )
    dl2.download_button(
        "Transcript", result["transcript"], icon=":material/download:",
        file_name=f"{base}_transcript.txt", mime="text/plain", use_container_width=True,
    )

    st.write("")
    words = len(result["transcript"].split())
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    c1.metric("Processing time", fmt_duration(result["processing_time"]))
    c2.metric("Words", f"{words:,}")
    c3.metric("Read time", f"{max(1, round(words / 200))} min")
    c4.metric("Chunks", result.get("chunks", "-"))

    st.write("")
    main_col, chat_col = st.columns([7, 5], gap="large")

    with main_col:
        tabs = st.tabs(
            [
                ":material/subject: Summary",
                ":material/task_alt: Action items",
                ":material/gavel: Decisions",
                ":material/help: Open questions",
                ":material/description: Transcript",
            ]
        )
        with tabs[0]:
            st.markdown(result["summary"])
        with tabs[1]:
            st.markdown(result["action_items"])
        with tabs[2]:
            st.markdown(result["key_decisions"])
        with tabs[3]:
            st.markdown(result["open_questions"])
        with tabs[4]:
            st.text_area(
                "Full transcript", result["transcript"], height=480,
                label_visibility="collapsed",
            )

    with chat_col:
        render_chat_panel(result)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    init_state()
    job = st.session_state.pop("job", None)
    if job:
        render_processing(job)
    elif st.session_state.result is None:
        render_landing()
    else:
        render_results()


main()