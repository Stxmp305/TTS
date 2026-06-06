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
VOICE_RATE = "+10%"
TEMPERATURE = 0.2
TOP_P = 0.9
SYSTEM_PROMPT = """You are a Thai language assistant.
CRITICAL: Respond ONLY in Thai script. Never use Chinese or English characters except proper nouns.
No bullet points, no markdown.
Use commas to separate phrases naturally, and end sentences with periods or question marks.

Example:
User: แนะนำอาหารนนทบุรี
Assistant: แถวท่าน้ำนนท์มีข้าวแกง, ขนมไทย, และอาหารริมน้ำอร่อยมากครับ.
User: ผักอะไรดี
Assistant: มะเขือเทศ, แครอท, และผักบุ้งเป็นผักที่ดีต่อสุขภาพครับ."""
NUM_CONVERT_THREADS = 4
AUDIO_RATE = 22050
PREFETCH_BEFORE_SECS = 0.5  # เริ่ม prefetch chunk ถัดไปก่อนจบ 0.5s
# ====================

cancel_event = threading.Event()
PHRASE_END = re.compile(r'[,\.!?]\s*')


def clean_text(text):
    text = re.sub(r"/+", "", text)
    text = re.sub(r"[\u4e00-\u9fff\u3400-\u4dbf]+", "", text)
    text = re.sub(r"\*+", "", text)
    text = re.sub(r"#+\s*", "", text)
    text = re.sub(r"`+", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_chunks(buffer, first_sent):
    """ตัดที่ comma และ punctuation เท่านั้น ไม่ตัดกลางคำ"""
    chunks = []
    remaining = buffer

    while remaining:
        m = PHRASE_END.search(remaining)
        if m:
            chunk = remaining[:m.start()].strip()  # ไม่เอา punctuation ติดไปด้วย
            remaining = remaining[m.end():].strip()
            if chunk and len(chunk) >= 2:
                chunks.append(chunk)
                first_sent[0] = 1
            continue
        # ไม่มี punctuation เลย — รอต่อ
        # safety: ถ้ายาวมากผิดปกติ (>120) ตัดที่ space
        if len(remaining) > 120:
            cut = remaining.rfind(" ", 20, 80)
            if cut > 0:
                chunks.append(remaining[:cut].strip())
                remaining = remaining[cut:].strip()
                continue
        break

    return chunks, remaining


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
            raise RuntimeError("No audio")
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
    first_sent = [0]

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
                    audio_q.put(None)  # sentinel
                    break

    # double buffer: buf_a กำลังเล่น, buf_b รอ prefetch
    buf_a = [None]
    buf_b = [None]
    pos_a = [0]
    sentinel_in_b = [False]  # buf_b เป็น sentinel (None) หมายความว่าจบแล้ว

    def audio_callback(outdata, frames, time_info, status):
        out = np.zeros(frames, dtype=np.float32)
        written = 0

        while written < frames:
            # buf_a หมด — สลับไป buf_b
            if buf_a[0] is None or pos_a[0] >= len(buf_a[0]):
                if sentinel_in_b[0]:
                    # buf_b เป็น sentinel จบแล้ว
                    outdata[:, 0] = out
                    stream_stopped.set()
                    raise sd.CallbackStop
                if buf_b[0] is not None:
                    buf_a[0] = buf_b[0]
                    pos_a[0] = 0
                    buf_b[0] = None
                    sentinel_in_b[0] = False
                else:
                    # ดึงจาก queue โดยตรง
                    try:
                        nxt = audio_q.get_nowait()
                        if nxt is None:
                            outdata[:, 0] = out
                            stream_stopped.set()
                            raise sd.CallbackStop
                        buf_a[0] = nxt
                        pos_a[0] = 0
                    except queue.Empty:
                        break  # silence

            # prefetch buf_b ถ้าเหลือน้อยกว่า PREFETCH_BEFORE_SECS
            if buf_a[0] is not None and buf_b[0] is None and not sentinel_in_b[0]:
                remaining_secs = (len(buf_a[0]) - pos_a[0]) / AUDIO_RATE
                if remaining_secs < PREFETCH_BEFORE_SECS:
                    try:
                        nxt = audio_q.get_nowait()
                        if nxt is None:
                            sentinel_in_b[0] = True
                        else:
                            buf_b[0] = nxt
                    except queue.Empty:
                        pass

            if buf_a[0] is None:
                break

            left = len(buf_a[0]) - pos_a[0]
            take = min(frames - written, left)
            out[written:written + take] = buf_a[0][pos_a[0]:pos_a[0] + take]
            pos_a[0] += take
            written += take

        outdata[:, 0] = out

    def play_worker():
        # รอ chunk แรก
        while audio_q.empty() and not cancel_event.is_set():
            time.sleep(0.005)
        if cancel_event.is_set():
            play_done.set()
            return
        # prefill buf_a ก่อนเปิด stream
        try:
            nxt = audio_q.get_nowait()
            if nxt is None:
                play_done.set()
                return
            buf_a[0] = nxt
            pos_a[0] = 0
        except queue.Empty:
            play_done.set()
            return

        try:
            with sd.OutputStream(
                samplerate=AUDIO_RATE,
                channels=1,
                dtype="float32",
                callback=audio_callback,
                blocksize=256,
                latency="low",
            ):
                while not stream_stopped.is_set() and not cancel_event.is_set():
                    time.sleep(0.02)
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

            chunks, buffer = split_chunks(buffer, first_sent)
            for chunk in chunks:
                if chunk and not cancel_event.is_set():
                    text_q.put((seq, chunk))
                    seq += 1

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
    print("กำลัง warm up model...", end="", flush=True)
    try:
        requests.post(OLLAMA_URL, json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "สวัสดี"}],
            "stream": False,
            "options": {"num_predict": 1}
        }, timeout=30)
        print(" พร้อมแล้ว")
    except Exception:
        print(" (ข้ามไป)")

    print("กด Ctrl+C เพื่อยกเลิก | พิมพ์ 'quit' เพื่อออก\n")
    messages = []

    try:
        while True:
            user_input = input("คุณ: ").strip()
            if user_input.lower() in ["quit", "exit", "q"]:
                break
            if not user_input:
                continue
            cancel_event.clear()
            # ลบ first_sent[0] = 0 ออก — มันอยู่ใน run_turn แล้ว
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