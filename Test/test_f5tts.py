#!/usr/bin/env python3
"""
Enhanced Thai TTS with pyttsx3
Uses producer-consumer threading for real-time playback
"""

import os
import queue
import threading
import winsound
import pyttsx3

# Configuration
TEMP_DIR = "./temp_f5tts_audio"

# Global state
audio_queue = queue.Queue()
generation_done = False

def split_thai_text(text, max_length=40):
    """Split Thai text by spaces with length limit."""
    tokens = text.split()
    chunks = []
    current = ""
    
    for token in tokens:
        if len(current) + len(token) + 1 <= max_length:
            current += token + " "
        else:
            if current:
                chunks.append(current.strip())
            current = token + " "
    
    if current:
        chunks.append(current.strip())
    
    return chunks if chunks else [text]

def pyttsx3_producer(text_chunks):
    """Generate audio using pyttsx3."""
    global generation_done
    
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 185)
        
        for i, chunk in enumerate(text_chunks, 1):
            print(f"🎤 Synthesizing... ({i}/{len(text_chunks)}): {chunk}")
            
            try:
                os.makedirs(TEMP_DIR, exist_ok=True)
                wav_file = f"{TEMP_DIR}/chunk_{i}.wav"
                
                engine.save_to_file(chunk, wav_file)
                engine.runAndWait()
                
                file_size = os.path.getsize(wav_file) if os.path.isfile(wav_file) else 0
                if file_size > 0:
                    audio_queue.put(wav_file)
                    print(f"✅ Created: {wav_file} ({file_size} bytes)")
                else:
                    print(f"⚠️  Warning: {wav_file} is empty")
                    
            except Exception as e:
                print(f"❌ Synthesis error: {chunk} - {e}")
                continue
                
    finally:
        generation_done = True

def audio_player_consumer():
    """Play audio files from queue using winsound."""
    while True:
        try:
            try:
                wav_file = audio_queue.get(timeout=0.5)
            except queue.Empty:
                if generation_done:
                    break
                continue
            
            if os.path.isfile(wav_file):
                print(f"🔊 Playing: {wav_file}")
                try:
                    winsound.PlaySound(wav_file, winsound.SND_FILENAME)
                    print(f"✅ Playback done")
                except Exception as e:
                    print(f"❌ Playback error: {e}")
                finally:
                    try:
                        os.remove(wav_file)
                    except:
                        pass
            else:
                print(f"⚠️  File not found: {wav_file}")
                
        except Exception as e:
            print(f"❌ Consumer error: {e}")
            if generation_done:
                break

def main():
    """Main interactive TTS loop."""
    global generation_done
    
    print("🎵 Thai Text-to-Speech System")
    print("=" * 50)
    print("Engine: pyttsx3 + winsound")
    print("Type text and press [Enter]. Type 'exit' to quit.")
    print("=" * 50)
    
    while True:
        try:
            user_input = input("\n📝 Input: ").strip()
            
            if user_input.lower() in ('exit', 'quit', 'bye'):
                print("👋 Goodbye!")
                break
            
            if not user_input:
                continue
            
            # Reset flags and queue
            generation_done = False
            while not audio_queue.empty():
                try:
                    audio_queue.get_nowait()
                except queue.Empty:
                    break
            
            # Split text into chunks
            chunks = split_thai_text(user_input)
            print(f"✂️ Split into {len(chunks)} chunks, reading immediately...")
            
            # Start producer and consumer threads
            producer = threading.Thread(target=pyttsx3_producer, args=(chunks,))
            consumer = threading.Thread(target=audio_player_consumer)
            
            producer.daemon = True
            consumer.daemon = True
            
            producer.start()
            consumer.start()
            
            producer.join()
            consumer.join()
            
        except KeyboardInterrupt:
            print("\n\n⚠️  Interrupted")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
