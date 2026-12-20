from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.extractor import (
    extract_action_items,
    extract_questions,
    extract_key_decisions
)
from core.summarize import summarize_transcript, generate_title


source = "https://youtu.be/-w1pMupZ3dA?si=Rxo6V1PV7pddQFcR"

# Step 1: Process audio
chunks = process_input(source)

# Step 2: Generate transcript
transcript = transcribe_all(chunks, language="english")

print("\n" + "=" * 50)
print("TRANSCRIPT")
print("=" * 50)
print(transcript)

# Step 3: Generate title
title = generate_title(transcript)

print("\n" + "=" * 50)
print("TITLE")
print("=" * 50)
print(title)

# Step 4: Generate summary
summary = summarize_transcript(transcript)

print("\n" + "=" * 50)
print("SUMMARY")
print("=" * 50)
print(summary)

# Step 5: Extract action items
action_items = extract_action_items(transcript)

print("\n" + "=" * 50)
print("ACTION ITEMS")
print("=" * 50)
print(action_items)

# Step 6: Extract questions
questions = extract_questions(transcript)

print("\n" + "=" * 50)
print("QUESTIONS")
print("=" * 50)
print(questions)

# Step 7: Extract key decisions
key_decisions = extract_key_decisions(transcript)

print("\n" + "=" * 50)
print("KEY DECISIONS")
print("=" * 50)
print(key_decisions)

print("\n" + "=" * 50)
print("Processing completed successfully!")