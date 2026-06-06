import asyncio
import json
import re
import threading
import queue
import requests
import edge_tts
import sounddevice as sd
import numpy as np
import tempfile
import os
import miniaudio
import time

# ====== CONFIG ======
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "llama3.2:3b"
VOICE = "th-TH-NiwatNeural"
VOICE_RATE = "+10%"        # เร็วขึ้นนิดนึงให้ฟังเป็นธรรมชาติ
TEMPERATURE = 0.2
TOP_P = 0.9
SYSTEM_PROMPT = """You are a Thai language assistant.
CRITICAL: Respond ONLY in Thai script. Never use Chinese or English characters except proper nouns.
No bullet points, no markdown. Use natural sentence endings with periods or question marks.

Example:
User: แนะนำอาหารนนทบุรี
Assistant: แถวท่าน้ำนนท์มีข้าวแกงและขนมไทยอร่อยครับ ลองไปตลาดเช้าได้เลย
User: อากาศวันนี้เป็นไง
Assistant: ไม่มีข้อมูลสดครับ ลองเช็ค weather app ได้เลย"""
NUM_CONVERT_THREADS = 4
AUDIO_RATE = 22050
# ====================

cancel_event = threading.Event()

# ---- Sentence splitter สำหรับภาษาไทย ----
# ตัดที่จุดสิ้นสุดประโยคจริงๆ ไม่ตัดกลางคำ
SENTENCE_END = re.compile(r'([^.!?]*[.!?ๆ])\s*')
FALLBACK_LEN = 45  # ถ้าไม่มี punctuation นานเกิน fallback ตัดที่ space

def split_sentences(buffer):
    """
    คืน (sentences_list, remaining)
    ตัดที่ประโยคสมบูรณ์เท่านั้น ถ้าไม่มี punctuation และยาวพอ fallback ตัดที่ space
    """
    sentences = []
    remaining = buffer

    while remaining:
        m = SENTENCE_END.match(remaining)
        if m and m.group(1).strip():
            sent = m.group(1).strip()
            remaining = remaining[m.end():].strip()
            if len(sent) >= 2:
                sentences.append(sent)
            continue

        # fallback: ถ้า buffer ยาวเกิน FALLBACK_LEN และมี space
        if len(remaining) >= FALLBACK_LEN:
            cut = remaining.rfind(" ", 10, FALLBACK_LEN)
            if cut > 0:
                sent = remaining[:cut].strip()
                remaining = remaining[cut:].strip()
                if sent:
                    sentences.append(sent)
                continue
            # ภาษาไทยล้วน ไม่มี space — รอ punctuation ต่อไป
            # แต่ถ้ายาวมากจนเกินไป (>100) ตัดตรงเลย
            if len(remaining) > 100:
                sentences.append(remaining[:FALLBACK_LEN])
                remaining = remaining[FALLBACK_LEN:]
                continue

        break

    return sentences, remaining


def clean_text(text):
    text = re.sub(r"/+", "", text)
    text = re.sub(r"[\u4e00-\u9fff\u3400-\u4dbf]+", "", text)
    text = re.sub(r"\*+", "", text)
    text = re.sub(r"#+\s*", "", text)
    text = re.sub(r"`+", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tts_to_numpy_sync(text):
    async def _convert(tmp_path):
        communicate = edge_tts.Communicate(text, VOICE, rate=VOICE_RATE)
        await communicate.save(tmp_path)
        decoded = miniaudio.decode_file(
            tmp_path,
            output_format=miniaudio.SampleFormat.SIGNED16,
            nchannels=1,
            sample_rate=AUDIO_RATE,
        )
        if len(decoded.samples) == 0:
            raise RuntimeError("No audio returned from edge_tts")
        samples = np.frombuffer(decoded.samples, dtype=np.int16).astype(np.float32) / 32768.0
        return samples, decoded.sample_rate

    for attempt in range(3):
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            tmp_path = f.name
        try:
            loop = asyncio.new_event_loop()
            try:
                return loop.run_until_complete(_convert(tmp_path))
            finally:
                loop.close()
        except Exception:
            if attempt == 2:
                raise
            time.sleep(0.2)
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass


def run_turn(user_messages):
    text_q = queue.Queue()
    audio_q = queue.Queue()
    play_done = threading.Event()
    tts_done = threading.Event()
    stream_stopped = threading.Event()
    ordered_q = queue.PriorityQueue()

    def convert_worker():
        while True:
            try:
                item = text_q.get(timeout=0.3)
            except queue.Empty:
                if cancel_event.is_set():
                    break
                continue
            if item is None:
                text_q.task_done()
                break
            seq, text = item
            cleaned = clean_text(text)
            if not cleaned or len(cleaned) < 2 or cancel_event.is_set():
                text_q.task_done()
                continue
            try:
                samples, _ = tts_to_numpy_sync(cleaned)
                if samples is not None and not cancel_event.is_set():
                    ordered_q.put((seq, samples))
            except Exception as e:
                print(f"\n[TTS Error] {e}")
            finally:
                text_q.task_done()

    def ordering_worker():
        expected_seq = 0
        buf = {}
        while True:
            if cancel_event.is_set():
                break
            try:
                seq, samples = ordered_q.get(timeout=0.2)
                buf[seq] = samples
                while expected_seq in buf:
                    audio_q.put(buf.pop(expected_seq))
                    expected_seq += 1
            except queue.Empty:
                if tts_done.is_set() and ordered_q.empty():
                    while expected_seq in buf:
                        audio_q.put(buf.pop(expected_seq))
                        expected_seq += 1
                    audio_q.put(None)
                    break

    current_samples = [None]
    current_pos = [0]

    def audio_callback(outdata, frames, time_info, status):
        out = np.zeros(frames, dtype=np.float32)
        written = 0
        while written < frames:
            if current_samples[0] is None or current_pos[0] >= len(current_samples[0]):
                try:
                    nxt = audio_q.get_nowait()
                    if nxt is None:
                        outdata[:, 0] = out
                        stream_stopped.set()
                        raise sd.CallbackStop
                    current_samples[0] = nxt
                    current_pos[0] = 0
                except queue.Empty:
                    break
            left = len(current_samples[0]) - current_pos[0]
            take = min(frames - written, left)
            out[written:written + take] = current_samples[0][current_pos[0]:current_pos[0] + take]
            current_pos[0] += take
            written += take
        outdata[:, 0] = out

    def play_worker():
        while audio_q.empty() and not cancel_event.is_set():
            time.sleep(0.01)
        if cancel_event.is_set():
            play_done.set()
            return
        try:
            with sd.OutputStream(
                samplerate=AUDIO_RATE,
                channels=1,
                dtype="float32",
                callback=audio_callback,
                blocksize=512,
                latency="low",
            ):
                while not stream_stopped.is_set() and not cancel_event.is_set():
                    time.sleep(0.05)
        except Exception as e:
            if "CallbackStop" not in str(type(e).__name__):
                print(f"\n[Playback Error] {e}")
        finally:
            play_done.set()

    def stream_ollama():
        payload = {
            "model": MODEL,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + user_messages,
            "stream": True,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
        }
        response = requests.post(OLLAMA_URL, json=payload, stream=True)
        buffer = ""
        full_response = ""
        seq = 0

        for line in response.iter_lines():
            if cancel_event.is_set():
                break
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if data.get("done"):
                break
            token = data.get("message", {}).get("content", "")
            if not token:
                continue
            token = clean_text(token)
            if not token:
                continue
            print(token, end="", flush=True)
            buffer += token
            full_response += token

            sentences, buffer = split_sentences(buffer)
            for s in sentences:
                if s and not cancel_event.is_set():
                    text_q.put((seq, s))
                    seq += 1

        # flush ที่เหลือ
        remaining = buffer.strip()
        if remaining and len(remaining) >= 2 and not cancel_event.is_set():
            text_q.put((seq, remaining))

        for _ in range(NUM_CONVERT_THREADS):
            text_q.put(None)

        return full_response, seq + 1

    convert_threads = [
        threading.Thread(target=convert_worker, daemon=True)
        for _ in range(NUM_CONVERT_THREADS)
    ]
    ordering_thread = threading.Thread(target=ordering_worker, daemon=True)
    play_thread = threading.Thread(target=play_worker, daemon=True)

    for t in convert_threads:
        t.start()
    ordering_thread.start()
    play_thread.start()

    full_response, _ = stream_ollama()

    text_q.join()
    tts_done.set()
    ordering_thread.join()
    play_done.wait()
    print()

    return full_response if not cancel_event.is_set() else None


def main():
    print("=== Ollama Chat + TTS ===")
    print(f"Model: {MODEL} | Voice: {VOICE} {VOICE_RATE}")
    print("กด Ctrl+C เพื่อยกเลิกขณะ AI พูด | พิมพ์ 'quit' เพื่อออก\n")

    messages = []

    try:
        while True:
            user_input = input("คุณ: ").strip()
            if user_input.lower() in ["quit", "exit", "q"]:
                break
            if not user_input:
                continue

            cancel_event.clear()
            messages.append({"role": "user", "content": user_input})
            print("\nAI: ", end="", flush=True)

            try:
                response = run_turn(messages)
            except KeyboardInterrupt:
                cancel_event.set()
                print("\n[ยกเลิก — พิมพ์คำถามใหม่ได้เลย]")
                messages.pop()
                continue

            if response:
                messages.append({"role": "assistant", "content": response})

    except KeyboardInterrupt:
        print("\n\nกำลังปิด...")


if __name__ == "__main__":
    main()