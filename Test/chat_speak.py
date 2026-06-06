import os
import sys
import subprocess
import sounddevice as sd
from cartesia import Cartesia

VOICE_ID = "aaa0bf6d-bc07-40f2-bc6b-66afc5fd42f6"
CARTESIA_API_KEY = os.getenv("CARTESIA_API_KEY")

if not CARTESIA_API_KEY:
    CARTESIA_API_KEY = input("Enter CARTESIA_API_KEY: ").strip()

if not CARTESIA_API_KEY or any(ord(ch) > 127 for ch in CARTESIA_API_KEY):
    print("ERROR: CARTESIA_API_KEY is missing or contains non-ASCII characters.")
    print("Please set an ASCII API key in CARTESIA_API_KEY or enter it when prompted.")
    sys.exit(1)

client = Cartesia(api_key=CARTESIA_API_KEY)

def speak(text, sample_rate=44100):
    stream = sd.RawOutputStream(samplerate=sample_rate, channels=1, dtype="float32")
    stream.start()

    generator = client.tts.sse(
        model_id="sonic-3",
        transcript=text,
        voice={"mode": "id", "id": VOICE_ID},
        output_format={
            "container": "raw",
            "encoding": "pcm_f32le",
            "sample_rate": sample_rate
        }
    )

    for event in generator:
        if event.type == "chunk" and hasattr(event, "audio"):
            stream.write(event.audio)

    stream.stop()
    stream.close()

def get_model_reply(prompt, model="mistral:latest"):
    completed = subprocess.run(
        ["ollama", "run", model, prompt],
        capture_output=True,
        text=True,
        encoding="utf-8"
    )
    if completed.returncode == 0:
        return completed.stdout.strip()

    raise RuntimeError("Failed to get reply from ollama:\n" + completed.stderr)

def main():
    print("Chat + Speak พร้อมใช้งาน (พิมพ์ว่างเพื่อออก)")
    while True:
        user_text = input("You: ").strip()
        if not user_text:
            break

        try:
            reply = get_model_reply(user_text)
        except Exception as exc:
            print("Error:", exc)
            break

        print("AI:", reply)
        speak(reply)

if __name__ == "__main__":
    main()