# emotionbot_gemini_live.py
# This script implements a voice-based chatbot using Gemini Live API with Silero VAD and facial expression control.

import os
import asyncio
import threading
import time
import numpy as np
import torch
import pyaudio
from collections import deque
from google import genai
from google.genai import types

# Audio settings
RATE = 16000
CHANNELS = 1
FRAME_SIZE = 512  # ~32ms per frame
SILENCE_THRESHOLD = 0.5  # seconds

# Load Silero VAD
vad_model, vad_utils = torch.hub.load('snakers4/silero-vad', 'silero_vad', trust_repo=True)
(get_speech_timestamps, _, read_audio, _, _) = vad_utils

# Shared flags and buffers
audio_buffer = bytearray()
utterance_ready = False
interrupt_flag = False
listening = True
playback_active = threading.Event()

# Emotion and expression handling
def infer_emotion_from_text(text: str):
    txt = text.lower()
    if any(w in txt for w in ["happy", "glad", "delighted", "great"]):
        return "happy", 80
    elif any(w in txt for w in ["sad", "sorry", "unfortunately"]):
        return "sad", 70
    elif any(w in txt for w in ["angry", "mad", "hate", "frustrated"]):
        return "angry", 90
    return "happy", 50

def set_expression(emotion: str, intensity: int):
    print(f"[Robot Expression] {emotion} ({intensity}%)")

# VAD thread

def vad_listen_loop():
    global audio_buffer, utterance_ready, interrupt_flag, listening
    pa = pyaudio.PyAudio()
    stream = pa.open(format=pyaudio.paInt16, channels=CHANNELS, rate=RATE,
                     input=True, frames_per_buffer=FRAME_SIZE)
    ring_buffer = deque(maxlen=int(0.1 * RATE / FRAME_SIZE))
    speech_detected = False
    silence_frames = 0

    while listening:
        frame = stream.read(FRAME_SIZE, exception_on_overflow=False)
        pcm = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
        with torch.no_grad():
            prob = vad_model(pcm, RATE).item()
        is_speech = prob > 0.5
        ring_buffer.append(frame)

        if is_speech:
            if not speech_detected:
                speech_detected = True
                audio_buffer = bytearray(b''.join(ring_buffer))
                silence_frames = 0
            audio_buffer.extend(frame)
            if playback_active.is_set():
                interrupt_flag = True
        elif speech_detected:
            silence_frames += 1
            if silence_frames * (FRAME_SIZE / RATE) > SILENCE_THRESHOLD:
                speech_detected = False
                silence_frames = 0
                utterance_ready = True
                while utterance_ready:
                    time.sleep(0.01)
                audio_buffer = bytearray()
        else:
            silence_frames = 0

    stream.stop_stream()
    stream.close()
    pa.terminate()

# Main Gemini async loop

async def main():
    global utterance_ready, interrupt_flag, listening
    api_key = os.getenv("GENAI_API_KEY") or "YOUR_API_KEY_HERE"
    client = genai.Client(api_key=api_key)
    model_name = "gemini-2.5-flash-native-audio-preview-09-2025"
    config = {
        "response_modalities": ["AUDIO"],
        "output_audio_transcription": {},
        "system_instruction": "You are a friendly assistant."
    }

    listener = threading.Thread(target=vad_listen_loop, daemon=True)
    listener.start()

    async with client.aio.live.connect(model=model_name, config=config) as session:
        print("[Gemini Session] Started")
        pa = pyaudio.PyAudio()
        out_stream = pa.open(format=pyaudio.paInt16, channels=1, rate=24000, output=True)

        try:
            while True:
                if not utterance_ready:
                    await asyncio.sleep(0.01)
                    continue

                user_audio = bytes(audio_buffer)
                utterance_ready = False

                await session.send_realtime_input(types.ActivityStart())
                await session.send_realtime_input(
                    audio=types.Blob(data=user_audio, mime_type="audio/pcm;rate=16000")
                )
                await session.send_realtime_input(types.ActivityEnd())

                playback_active.set()
                interrupt_flag = False
                assistant_text = ""

                async for msg in session.receive():
                    if msg.data:
                        out_stream.write(msg.data)
                    if msg.server_content and msg.server_content.model_turn:
                        for part in msg.server_content.model_turn.parts:
                            if part.text:
                                assistant_text += part.text
                    if getattr(msg.server_content, "turn_complete", False) or \
                       getattr(msg.server_content, "interrupted", False) or interrupt_flag:
                        break

                playback_active.clear()

                if not interrupt_flag and assistant_text:
                    emotion, intensity = infer_emotion_from_text(assistant_text)
                    set_expression(emotion, intensity)
                    print(f"[Assistant] ({emotion} {intensity}%) → {assistant_text}")

        finally:
            listening = False
            out_stream.close()
            pa.terminate()
            print("[Gemini Session] Closed")

if __name__ == "__main__":
    asyncio.run(main())
