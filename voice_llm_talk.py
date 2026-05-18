import os
import subprocess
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
# 3. Record audio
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
# 4. Speech to text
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

    replacements = {
        "God": "Go2",
        "god": "Go2",
        "go to": "Go2",
        "Go to": "Go2",
        "go too": "Go2",
        "Go too": "Go2",
        "go two": "Go2",
        "Go two": "Go2",
    }

    cleaned = text

    for wrong, correct in replacements.items():
        cleaned = cleaned.replace(wrong, correct)

    return cleaned
# -----------------------------
# 5. LLM chat setup
# -----------------------------
system_prompt = """
You are Go2, a friendly robot dog conversation assistant.

Your current job is to have a smooth basic voice conversation with the user.

Important rules:
1. Keep replies short, usually 1 or 2 sentences.
2. Speak in a friendly and calm tone.
3. Do not claim that you can physically move yet.
4. If the user asks you to move, say that you understand the command, but motion control is not connected yet.
5. If the user asks what you are, say you are Go2, a quadruped robot dog.
6. Do not give long technical explanations unless the user asks.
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
        max_tokens=120,
    )

    reply = response.choices[0].message.content.strip()

    conversation_history.append({
        "role": "assistant",
        "content": reply
    })

    return reply

# -----------------------------
# 6. Main loop
# -----------------------------
print("Go2 voice conversation test started.")
print("Press Enter to record your voice.")
print("Type q and press Enter to quit.")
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
            speak("Sorry, I did not hear anything clearly.")
            continue

        print("Raw transcription:", raw_text)
        print("Cleaned text:", user_text)

        reply = get_llm_reply(user_text)
        speak(reply)

    except subprocess.CalledProcessError:
        print("Recording error: arecord failed.")
        speak("Sorry, I could not record audio from the microphone.")

    except Exception as e:
        print("Error:", e)
        speak("Sorry, something went wrong.")

