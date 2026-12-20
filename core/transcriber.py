from faster_whisper import WhisperModel
import os
from dotenv import load_dotenv

load_dotenv()

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")

_model = None


def load_model():
    global _model

    if _model is None:
        print(f"Loading Faster Whisper model: {WHISPER_MODEL} ...")

        _model = WhisperModel(
            WHISPER_MODEL,
            device="cpu",
            compute_type="int8"
        )

        print("Faster Whisper model loaded.")

    return _model


def transcribe_chunk(chunk_path: str, language: str = "english") -> str:
    model = load_model()
    translate = language.lower() == "hinglish"
    task = "translate" if translate else "transcribe"

    segments, info = model.transcribe(
        chunk_path,
        task=task,
        language=None if translate else "en",
        beam_size=1,
        vad_filter=True
    )

    return " ".join(
        segment.text.strip() for segment in segments
    )


def transcribe_all(chunks: list,language: str = "english") -> str:
    full_transcript = []
    print("Using Faster Whisper for transcription.")

    for i, chunk in enumerate(chunks):
        print(f"Processing chunk {i + 1}/{len(chunks)}...")

        text = transcribe_chunk(
            chunk,
            language=language
        )

        full_transcript.append(text)

    print("Transcription complete.")

    return " ".join(full_transcript).strip()