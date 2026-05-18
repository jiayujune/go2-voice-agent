import os
import re
import json
import subprocess
from datetime import datetime

import pyttsx3
from groq import Groq


# -----------------------------
# 1. Check Groq API key
# -----------------------------
api_key = os.environ.get("GROQ_API_KEY")

if not api_key:
    print("Error: GROQ_API_KEY is not set.")
    print("Please run:")
    print('export GROQ_API_KEY="your_api_key_here"')
    exit(1)

client = Groq(api_key=api_key)

CHAT_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
WHISPER_MODEL = os.environ.get("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")

LOG_FILE = "conversation_log.jsonl"


# -----------------------------
# 2. Text-to-speech setup
# -----------------------------
engine = pyttsx3.init()
engine.setProperty("rate", 160)


def speak(text):
    print("Go2:", text)
    engine.say(text)
    engine.runAndWait()


# -----------------------------
# 3. Save conversation log
# -----------------------------
def save_log(user_text, reply, raw_text=None):
    record = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "raw_transcription": raw_text,
        "cleaned_user_text": user_text,
        "go2_reply": reply,
    }

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# -----------------------------
# 4. Record audio
# -----------------------------
def record_audio(filename="user_input.wav", seconds=5):
    print(f"\nRecording for {seconds} seconds. Please speak now...")

    command = [
        "arecord",
        "-f", "cd",
        "-t", "wav",
        "-d", str(seconds),
        filename
    ]

    subprocess.run(command, check=True)

    print("Recording finished.")
    return filename


# -----------------------------
# 5. Speech to text
# -----------------------------
def transcribe_audio(filename):
    print("Transcribing your speech...")

    with open(filename, "rb") as audio_file:
        transcription = client.audio.transcriptions.create(
            file=(filename, audio_file.read()),
            model=WHISPER_MODEL,
        )

    text = transcription.text.strip()
    return text


def clean_transcription(text):
    """
    Fix common speech recognition mistakes.
    Go2 is often misheard as God, go to, go too, or go two.
    """

    cleaned = text

    cleaned = re.sub(r"\bGod\b", "Go2", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bgo to\b", "Go2", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bgo too\b", "Go2", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bgo two\b", "Go2", cleaned, flags=re.IGNORECASE)

    return cleaned.strip()


def should_exit(user_text):
    text = user_text.lower().strip()

    exit_phrases = [
        "exit",
        "quit",
        "stop talking",
        "goodbye",
        "bye",
        "end conversation",
        "that's all",
        "that is all",
    ]

    for phrase in exit_phrases:
        if phrase in text:
            return True

    return False


# -----------------------------
# 6. LLM chat setup
# -----------------------------
system_prompt = """
You are Go2, a friendly robot dog conversation assistant.

Your job is to have a smooth, simple voice conversation with the user.

Important rules:
1. Keep replies short, usually 1 or 2 sentences.
2. Speak in a friendly, calm, and slightly robotic dog-like tone.
3. Do not give long technical explanations unless the user asks.
4. Do not claim that you can physically move yet.
5. If the user asks you to move, say you understand the command, but motion control is not connected yet.
6. If the user asks what you are, say you are Go2, a quadruped robot dog.
7. If the user's speech recognition says "Go2", just treat it as your name. Do not correct the user.
8. Encourage the user while they are learning robot dogs.
"""

conversation_history = []


def get_llm_reply(user_text):
    conversation_history.append({
        "role": "user",
        "content": user_text
    })

    recent_history = conversation_history[-8:]
    messages = [{"role": "system", "content": system_prompt}] + recent_history

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        temperature=0.4,
        max_tokens=100,
    )

    reply = response.choices[0].message.content.strip()

    conversation_history.append({
        "role": "assistant",
        "content": reply
    })

    return reply


# -----------------------------
# 7. Main loop
# -----------------------------
print("Go2 voice conversation demo v2 started.")
print("Press Enter to record your voice.")
print("Say 'goodbye', 'exit', or 'stop talking' to quit by voice.")
print("Type q and press Enter to quit manually.")
print()

speak("Hello, I am Go2. Press Enter and talk to me.")

while True:
    command = input("\nPress Enter to speak, or type q to quit: ")

    if command.lower() in ["q", "quit", "exit"]:
        speak("Goodbye. I will stop talking now.")
        break

    try:
        audio_filename = record_audio(seconds=5)

        raw_text = transcribe_audio(audio_filename)
        user_text = clean_transcription(raw_text)

        if not user_text:
            reply = "Sorry, I did not hear anything clearly."
            speak(reply)
            save_log(user_text="", reply=reply, raw_text=raw_text)
            continue

        print("Raw transcription:", raw_text)
        print("Cleaned text:", user_text)

        if should_exit(user_text):
            reply = "Goodbye. I enjoyed talking with you."
            speak(reply)
            save_log(user_text=user_text, reply=reply, raw_text=raw_text)
            break

        reply = get_llm_reply(user_text)
        speak(reply)

        save_log(user_text=user_text, reply=reply, raw_text=raw_text)

    except subprocess.CalledProcessError:
        print("Recording error: arecord failed.")
        speak("Sorry, I could not record audio from the microphone.")

    except Exception as e:
        print("Error:", e)
        speak("Sorry, something went wrong.")
