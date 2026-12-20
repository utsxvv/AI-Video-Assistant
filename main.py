from dotenv import load_dotenv
import time
import traceback

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarize import summarize_transcript, generate_title
from core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions
)
from core.rag_engine import build_rag_chain, ask_question


load_dotenv()


def run_pipeline(source: str) -> dict:
    """Process a video and generate analysis with a RAG chain."""

    start_time = time.perf_counter()

    print("\n🚀 Starting AI Video Assistant...")

    # Step 1: Process audio
    print("\n[1/8] Processing audio...")

    chunks = process_input(source)

    if not chunks:
        raise ValueError("No audio chunks were generated.")

    print(f"Audio chunks generated: {len(chunks)}")

    # Step 2: Transcription
    print("\n[2/8] Generating transcript...")

    transcript = transcribe_all(chunks)

    if not transcript.strip():
        raise ValueError("Transcription is empty.")

    print(f"Transcript length: {len(transcript)} characters")
    print(f"Transcript preview: {transcript[:300]}")

    # Step 3: Title generation
    print("\n[3/8] Generating title...")
    title = generate_title(transcript)

    # Step 4: Summarization
    print("\n[4/8] Generating summary...")
    summary = summarize_transcript(transcript)

    # Step 5: Action items
    print("\n[5/8] Extracting action items...")
    action_items = extract_action_items(transcript)

    # Step 6: Key decisions
    print("\n[6/8] Extracting key decisions...")
    decisions = extract_key_decisions(transcript)

    # Step 7: Questions
    print("\n[7/8] Extracting questions...")
    questions = extract_questions(transcript)

    # Step 8: RAG pipeline
    print("\n[8/8] Building RAG chain...")
    rag_chain = build_rag_chain(transcript)

    elapsed_time = time.perf_counter() - start_time

    print("\n✅ Pipeline completed successfully!")
    print(f"⏱️ Processing time: {elapsed_time / 60:.2f} minutes")

    return {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain,
        "processing_time": elapsed_time
    }


def print_section(title: str, content: str) -> None:
    """Display a formatted section in the terminal."""

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    print(content)


def display_results(result: dict) -> None:
    """Display all generated video analysis results."""

    print_section("📌 TITLE", result["title"])

    print_section("📋 SUMMARY", result["summary"])

    print_section("✅ ACTION ITEMS", result["action_items"])

    print_section("🔑 KEY DECISIONS", result["key_decisions"])

    print_section("❓ OPEN QUESTIONS", result["open_questions"])


def start_chat(rag_chain) -> None:
    """Start an interactive RAG-based Q&A session."""

    print("\n" + "=" * 60)
    print("💬 CHAT WITH YOUR VIDEO")
    print("=" * 60)

    print("Ask any question related to the video.")
    print("Type 'exit', 'quit' or 'q' to end the session.\n")

    while True:

        question = input("You: ").strip()

        if question.lower() in {"exit", "quit", "q"}:
            print("\n👋 Thank you for using AI Video Assistant!")
            break

        if not question:
            print("Please enter a valid question.\n")
            continue

        try:
            start_time = time.perf_counter()

            answer = ask_question(rag_chain, question)

            elapsed_time = time.perf_counter() - start_time

            print(f"\n🤖 Assistant: {answer}")
            print(f"\n⏱️ Response time: {elapsed_time:.2f} seconds\n")

        except Exception as e:
            print(f"\n❌ Error while answering: {e}\n")


def main() -> None:
    """CLI entry point for AI Video Assistant."""

    print("=" * 60)
    print("🎬 AI VIDEO ASSISTANT")
    print("=" * 60)

    try:

        source = input(
            "\nEnter YouTube URL or local file path: "
        ).strip().strip('"')

        if not source:
            print("❌ Please provide a valid source.")
            return

        # Execute processing pipeline
        result = run_pipeline(source)

        # Display analysis
        display_results(result)

        # Start interactive Q&A
        start_chat(result["rag_chain"])

    except KeyboardInterrupt:
        print("\n👋 Application stopped by user.")

    except Exception as e:
        print(f"\n❌ Pipeline failed: {e}")
        traceback.print_exc()


if __name__ == "__main__":
    main()