# ✦ VidNote — AI Video Assistant

## 📌 About

**VidNote** is a web-based AI video and audio intelligence application designed to turn YouTube links and local media files into searchable transcripts, structured summaries, actionable meeting insights, and interactive Q&A using **Faster Whisper, LangChain, ChromaDB, and Groq LLMs**.

Built to streamline video comprehension and note-taking, this system focuses on **automated audio extraction and chunked transcription, map-reduce summarization, structured insight extraction (action items, key decisions, open questions), and transcript-grounded RAG chat** for fast, hallucination-free analysis.

No clutter — just an intelligent video assistant tailored for real-world learning, meeting, and research workflows.

## ⚙️ Tech Stack

- **Speech-to-Text & Audio**: Faster Whisper (`int8` CPU, VAD filter), yt-dlp, pydub, FFmpeg
- **LLM Orchestration & Inference**: LangChain (`langchain-core`, `langchain-text-splitters`), LangChain Groq, Groq Cloud (`openai/gpt-oss-20b`)
- **Vector Database & Embeddings**: ChromaDB (`langchain-chroma`), HuggingFace Embeddings (`sentence-transformers/all-MiniLM-L6-v2`)
- **Frontend & Web UI**: Streamlit, Custom Minimalist CSS (`JetBrains Mono`, light/dark theme config), BaseWeb
- **Utilities & Environment**: Python-dotenv, Watchdog

## ✨ Features

- 🎬 Supports **YouTube URLs** and **local media uploads** (`mp4`, `mov`, `mkv`, `avi`, `webm`, `mp3`, `wav`, `m4a`, `ogg`, `flac`) up to 500 MB  
- 🎙️ Automated audio conversion (16 kHz mono WAV), 10-minute chunking, and local **Faster Whisper** transcription with configurable model (`WHISPER_MODEL`)  
- ✍️ Auto-generated **title** and map-reduce **summary** capturing key points across long transcripts  
- 📋 Structured insight extraction for **Action Items** (with owners & due dates), **Key Decisions**, and **Open Questions**  
- 💬 Transcript-grounded **RAG Chat** powered by ChromaDB (`all-MiniLM-L6-v2`) and Groq with suggested prompts and response timing  
- 🌐 Clean, responsive **Streamlit Web UI** (`VidNote`) featuring sharp editorial styling, animated loading skeletons, metrics (processing time, word count, read time, chunks), and tabbed results  
- ⚡ Live **8-step progress tracker** with real-time pipeline status updates  
- 📥 Instant one-click exports for **Analysis Report (`.md`)**, **Full Transcript (`.txt`)**, and **Chat History (`.md`)**  
- 🚀 Dual execution support: interactive web application (`app.py`) or lightweight terminal CLI (`main.py`)  

## 📬 Connect

For questions or support, contact:

- **Gmail**: [utssavvpatel@gmail.com](mailto:utssavvpatel@gmail.com)
- **LinkedIn**: [Utsav Patel](https://www.linkedin.com/in/utsxvv)
- **GitHub**: [@utsxvv](https://github.com/utsxvv)

<p align="center">
  Made with ❤️ by UTSAV
</p>
