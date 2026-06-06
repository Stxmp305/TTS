import os
import sys
from openai import OpenAI

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    OPENAI_API_KEY = input("Enter OPENAI_API_KEY: ").strip()

if not OPENAI_API_KEY:
    print("ERROR: OPENAI_API_KEY is required.")
    print("Set the variable with: $env:OPENAI_API_KEY = 'your-key'" if os.name == 'nt' else "export OPENAI_API_KEY='your-key'")
    sys.exit(1)

client = OpenAI(api_key=OPENAI_API_KEY)
OUTPUT_FILE = "thailand_test.mp3"
VOICE_NAME = "alloy"  # available voices: alloy, echo, fable, onyx, nova, shimmer

def text_to_speech(text: str, filename: str = OUTPUT_FILE):
    print("⏳ กำลังส่งข้อความไปแปลงเป็นเสียง...")
    response = client.audio.speech.create(
        model="tts-1",
        voice=VOICE_NAME,
        input=text
    )
    response.write_to_file(filename)
    print(f"✨ แปลงเสียงเสร็จเรียบร้อย! บันทึกไฟล์เป็น: {filename}")

    if os.name == "nt":
        try:
            os.startfile(filename)
            print("🎧 เปิดไฟล์เสียงอัตโนมัติแล้ว")
        except OSError:
            print("⚠️ ไม่สามารถเปิดไฟล์อัตโนมัติได้ กรุณาเปิดไฟล์ด้วยตนเอง")


if __name__ == "__main__":
    print("OpenAI TTS: พิมพ์ข้อความเพื่อแปลงเป็นเสียงภาษาไทย")
    text = input("💬 พิมพ์ข้อความที่ต้องการให้ AI แปลงเป็นเสียง: ").strip()
    if not text:
        print("ยกเลิกเนื่องจากไม่มีข้อความ")
        sys.exit(0)
    text_to_speech(text)
