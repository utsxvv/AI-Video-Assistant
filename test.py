from utils.audio_processor import process_input
from core.transcriber import transcribe_all

source = "https://youtu.be/Hl9b0lWDwWY?si=J61hTHxZTSWvRd17"

chunks = process_input(source)

print(transcribe_all(chunks, "hinglish"))