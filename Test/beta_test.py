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
TEMPERATURE = 0.2
TOP_P = 0.9
SYSTEM_PROMPT = """You are a Thai language assistant.
CRITICAL: Respond ONLY in Thai script. Never use Chinese or English characters except proper nouns.
No bullet points, no markdown.

Example:
User: แนะนำอาหารนนทบุรี
Assistant: แถวท่าน้ำนนท์มีข้าวแกงและขนมไทยอร่อยครับ ลองไปตลาดเช้าได้เลย
User: อากาศวันนี้เป็นไง
Assistant: ไม่มีข้อมูลสดครับ ลองเช็ค weather app ได้เลย"""
NUM_CONVERT_THREADS = 5
AUDIO_RATE = 22050
MAX_CHUNK_LENGTH = 60
MIN_CHUNK_LENGTH = 10
FIRST_CHUNK_MAX = 15
# ====================

cancel_event = threading.Event()
first_chunk_sent = [False]


def clean_text(text):
    # ลบสัญลักษณ์ / และตัวอักษรภาษาจีนที่อาจปะปนมา
    text = re.sub(r"/+", "", text)
    text = re.sub(r"[\u4e00-\u9fff\u3400-\u4dbf]+", "", text)
    text = re.sub(r"\*+", "", text)
    text = re.sub(r"#+\s*", "", text)
    text = re.sub(r"`+", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
    text = re.sub(r"([\.\!\?。！？])([^ \n])", r"\1 \2", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tts_to_numpy_sync(text):
    """แปลง text → numpy float32 ได้ใน thread โดยคืนค่า samples และ sample rate"""
    async def _convert(tmp_path):
        communicate = edge_tts.Communicate(text, VOICE)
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
        except Exception as e:
            if attempt == 2:
                raise
            time.sleep(0.1)
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass


def get_chunks(buffer):
    """
    ตัดที่ punctuation เท่านั้น สำหรับภาษาไทย
    chunk แรกให้สั้นพิเศษเพื่อเริ่มพูดเร็ว
    """
    chunks = []
    remaining = buffer

    while len(remaining) > 0:
        # หา punctuation (.!?。！？ ฯ) ก่อนเสมอ
        match = re.search(r"([\.\!\?。！？ๆ ฯ])(\s*)", remaining)
        if match:
            chunk = remaining[: match.end()].strip()
            remaining = remaining[match.end() :].strip()
            if chunk and len(chunk) >= 3:
                chunks.append(chunk)
            continue

        # chunk แรก: ถ้ายังไม่เคยส่งเลย ให้ตัดที่ความยาวสั้นพิเศษ
        # เพื่อให้ TTS เริ่มแปลงได้เร็ว ไม่รอ punctuation
        if not first_chunk_sent[0] and len(remaining) >= FIRST_CHUNK_MAX:
            # หา space ในช่วงสั้น — ถ้าไม่มีก็ส่งทั้งก้อน (ภาษาไทยไม่มี space)
            cut_pos = remaining.rfind(" ", 5, FIRST_CHUNK_MAX)
            if cut_pos > 0:
                chunk = remaining[:cut_pos].strip()
                remaining = remaining[cut_pos:].strip()
            else:
                # ไม่มี space = ภาษาไทยล้วน ส่งทั้งก้อนที่มี
                chunk = remaining[:FIRST_CHUNK_MAX]
                remaining = remaining[FIRST_CHUNK_MAX:]
            if chunk:
                chunks.append(chunk)
            continue

        # chunk ปกติ หลังจาก chunk แรกออกไปแล้ว:
        # ถ้ายาวมากพอ ลองหา space — แต่ถ้าไม่มีให้รอต่อ
        if first_chunk_sent[0] and len(remaining) >= MAX_CHUNK_LENGTH:
            cut_pos = remaining.rfind(" ", MIN_CHUNK_LENGTH, MAX_CHUNK_LENGTH)
            if cut_pos > 0:
                chunk = remaining[:cut_pos].strip()
                remaining = remaining[cut_pos:].strip()
                if chunk:
                    chunks.append(chunk)
                continue
            # ไม่มี space (ภาษาไทยล้วน) → รอ punctuation ต่อไป
            # แต่ถ้า buffer ยาวมากผิดปกติ (>120) ให้ตัดกลางเลย
            if len(remaining) > 120:
                chunk = remaining[:MAX_CHUNK_LENGTH]
                remaining = remaining[MAX_CHUNK_LENGTH:]
                if chunk:
                    chunks.append(chunk)
                continue
            break

        break

    if chunks:
        first_chunk_sent[0] = True

    return chunks, remaining


class AudioPipeline:
    def __init__(self):
        self.lock = threading.Lock()
        self.queue = queue.Queue()
        self.current = None
        self.position = 0
        self.response_complete = threading.Event()
        self.audio_available = threading.Event()

    def put(self, samples):
        if samples is None:
            return
        self.queue.put(samples)
        self.audio_available.set()

    def has_pending(self):
        with self.lock:
            return (self.current is not None and self.position < len(self.current)) or not self.queue.empty()

    def get_frames(self, frame_count):
        out = np.zeros((frame_count,), dtype=np.float32)
        written = 0

        while written < frame_count:
            if self.current is None or self.position >= len(self.current):
                try:
                    self.current = self.queue.get_nowait()
                    self.position = 0
                except queue.Empty:
                    break

            chunk_left = len(self.current) - self.position
            take = min(frame_count - written, chunk_left)
            out[written : written + take] = self.current[self.position : self.position + take]
            self.position += take
            written += take

        return out


def run_turn(user_messages):
    text_q = queue.Queue()
    audio_q = queue.Queue()  # ไม่มี maxsize
    play_done = threading.Event()
    tts_done = threading.Event()
    stream_stopped = threading.Event()  # เพิ่ม: track ว่า audio จบแล้ว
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
                samples, rate = tts_to_numpy_sync(cleaned)
                if samples is not None and not cancel_event.is_set():
                    ordered_q.put((seq, samples))
            except Exception as e:
                print(f"\n[TTS Error] {e}")
            finally:
                text_q.task_done()

    def ordering_worker():
        expected_seq = 0
        buffer = {}
        while True:
            if cancel_event.is_set():
                break
            try:
                seq, samples = ordered_q.get(timeout=0.2)
                buffer[seq] = samples
                while expected_seq in buffer:
                    audio_q.put(buffer.pop(expected_seq))
                    expected_seq += 1
            except queue.Empty:
                if tts_done.is_set() and ordered_q.empty():
                    while expected_seq in buffer:
                        audio_q.put(buffer.pop(expected_seq))
                        expected_seq += 1
                    audio_q.put(None)  # sentinel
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
                        stream_stopped.set()  # แจ้งว่าจบแล้ว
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
                # รอจนกว่า callback จะ set stream_stopped หรือ cancel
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
            chunks, buffer = get_chunks(buffer)
            for chunk in chunks:
                if chunk and not cancel_event.is_set():
                    text_q.put((seq, chunk))
                    seq += 1

        remaining = buffer.strip()
        if remaining and len(remaining) > 1 and not cancel_event.is_set():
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
    print()  # ขึ้นบรรทัดใหม่หลังพูดเสร็จ

    return full_response if not cancel_event.is_set() else None

def main():
    print("=== Ollama Chat + TTS ===")
    print(f"Model: {MODEL} | Voice: {VOICE}")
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
            first_chunk_sent[0] = False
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
