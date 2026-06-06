from supertonic import TTS

# Create TTS instance (auto-download ONNX assets if missing)
tts = TTS(auto_download=True)

# Choose voice style (M1 is available in Supertonic samples)
style = tts.get_voice_style(voice_name="M1")

text = "สวัสดีครับ ผมชื่อสมชาย และผมชอบเรียนภาษาไทย"

wav, duration = tts.synthesize(text, voice_style=style, lang="th")

out_path = r"C:\Users\Purip\OneDrive\เอกสาร\Test\test_supertonic.wav"
tts.save_audio(wav, out_path)
print(f"Saved {out_path} ({duration:.2f}s)")
