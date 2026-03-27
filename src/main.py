# ─────────────────────────────────────────────
#  main.py  –  complete voice robot pipeline
#
#  Pipeline:
#    Mic → STT (Moonshine) → immediate ACK
#    → Normalize → Intent+Entity → Semantic Match
#    → Val1 (keyword) → Val2 (room check)
#    → Confirmation TTS → Confidence check
#    → Navigation + Logging → ROS2 + TTS → End
# ─────────────────────────────────────────────

import sys
import time
import os

# Make sure src/ is on the path when run from project root
sys.path.insert(0, os.path.dirname(__file__))

from config import (
    MATCH_MODE, FUZZY_THRESH, EMBED_THRESH, AMBIGUOUS_GAP,
    MAX_RETRIES, STT_TIMEOUT, STT_PHRASE_LIMIT, TTS_RATE,
    STT_BACKEND, VOSK_MODEL_PATH,
    USE_ROS2, ROS2_TOPIC,
    HOME_LOCATION, AUTO_RETURN_HOME,
)
from map import (
    FLOOR_GRAPH, LOCATIONS, DISPLAY,
    ALIASES, ALIAS_LOOKUP, LOCATION_DESCRIPTIONS,
)
from helpers import log, normalize, extract_intent, log_command
import networkx as nx


# ══════════════════════════════════════════════
# 1. TTS  (initialized once, used everywhere)
# ══════════════════════════════════════════════
_tts = None

def _get_tts():
    global _tts
    if _tts is None:
        import pyttsx3
        _tts = pyttsx3.init()
        _tts.setProperty("rate", TTS_RATE)
    return _tts

def speak(text: str) -> None:
    log.info(f"Speaking: {text!r}")
    engine = _get_tts()
    engine.say(text)
    engine.runAndWait()


# ══════════════════════════════════════════════
# 2. STT — Moonshine / Google / Vosk
# ══════════════════════════════════════════════
def listen() -> str | None:
    """Record one utterance and return transcribed text, or None."""
    if STT_BACKEND == "moonshine":
        return _listen_moonshine()
    elif STT_BACKEND == "vosk":
        return _listen_vosk()
    else:
        return _listen_google()


def _listen_google() -> str | None:
    import speech_recognition as sr
    r = sr.Recognizer()
    r.pause_threshold  = 0.8
    r.energy_threshold = 300
    with sr.Microphone() as source:
        r.adjust_for_ambient_noise(source, duration=0.4)
        log.info("Listening …")
        try:
            audio = r.listen(
                source,
                timeout=STT_TIMEOUT,
                phrase_time_limit=STT_PHRASE_LIMIT,
            )
        except sr.WaitTimeoutError:
            log.warning("No speech detected.")
            return None
    try:
        text = r.recognize_google(audio)
        log.info(f"Heard: {text!r}")
        return text
    except sr.UnknownValueError:
        log.warning("STT could not understand audio.")
        return None
    except sr.RequestError as e:
        log.error(f"STT request failed: {e}")
        return None


def _listen_moonshine() -> str | None:
    """
    Uses moonshine-onnx for fully offline, fast STT.
    Install: pip install moonshine-onnx sounddevice
    """
    try:
        import numpy as np
        import sounddevice as sd
        from moonshine_onnx import MoonshineOnnxModel, load_audio

        SAMPLE_RATE = 16000
        log.info("Listening (Moonshine) …")

        # Record up to STT_PHRASE_LIMIT seconds
        audio = sd.rec(
            int(SAMPLE_RATE * STT_PHRASE_LIMIT),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
        )
        sd.wait()
        audio = audio.squeeze()

        # Trim silence from the end
        rms = np.sqrt(np.mean(audio[-SAMPLE_RATE:]**2))
        if rms < 0.003:
            log.warning("No speech detected (silence).")
            return None

        model = MoonshineOnnxModel(model_name="moonshine/base")
        tokens = model.generate(audio[np.newaxis, :].astype(np.float32))
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_pretrained("UsefulSensors/moonshine-base")
        text = tokenizer.decode_batch(tokens)[0]
        log.info(f"Heard (Moonshine): {text!r}")
        return text

    except ImportError:
        log.warning("moonshine-onnx not installed, falling back to Google STT.")
        return _listen_google()
    except Exception as e:
        log.error(f"Moonshine error: {e}")
        return None


def _listen_vosk() -> str | None:
    try:
        import json as _json
        import sounddevice as sd
        import numpy as np
        from vosk import Model, KaldiRecognizer

        model = Model(VOSK_MODEL_PATH)
        rec   = KaldiRecognizer(model, 16000)

        log.info("Listening (Vosk) …")
        SAMPLE_RATE = 16000
        audio = sd.rec(
            int(SAMPLE_RATE * STT_PHRASE_LIMIT),
            samplerate=SAMPLE_RATE, channels=1, dtype="int16",
        )
        sd.wait()
        rec.AcceptWaveform(audio.tobytes())
        result = _json.loads(rec.Result())
        text = result.get("text", "").strip()
        if not text:
            return None
        log.info(f"Heard (Vosk): {text!r}")
        return text
    except ImportError:
        log.warning("vosk not installed, falling back to Google STT.")
        return _listen_google()
    except Exception as e:
        log.error(f"Vosk error: {e}")
        return None


# ══════════════════════════════════════════════
# 3. SEMANTIC MATCH
# ══════════════════════════════════════════════

# --- Fuzzy ---
def _fuzzy_match(command: str) -> tuple[str | None, float]:
    from rapidfuzz import process, fuzz

    # Stage 1 – exact alias hit (zero compute)
    for phrase in [command] + command.split():
        if phrase in ALIAS_LOOKUP:
            return ALIAS_LOOKUP[phrase], 1.0

    best_loc, best_score = None, 0.0

    # Stage 2 – per-word typo correction
    for word in command.split():
        result = process.extractOne(word, ALIAS_LOOKUP.keys(), scorer=fuzz.ratio)
        if result and result[1] > best_score * 100:
            best_score = result[1] / 100.0
            best_loc   = ALIAS_LOOKUP[result[0]]

    # Stage 3 – full-phrase partial match
    result = process.extractOne(
        command, ALIAS_LOOKUP.keys(), scorer=fuzz.partial_ratio
    )
    if result and result[1] / 100.0 > best_score:
        best_score = result[1] / 100.0
        best_loc   = ALIAS_LOOKUP[result[0]]

    if best_score * 100 >= FUZZY_THRESH:
        return best_loc, best_score
    return None, best_score


# --- Embedding ---
_embed_model = None
_loc_vecs    = None
_loc_keys    = list(LOCATION_DESCRIPTIONS.keys())
_loc_descs   = list(LOCATION_DESCRIPTIONS.values())

def _embedding_match(command: str) -> tuple[str | None, float]:
    global _embed_model, _loc_vecs
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np

    if _embed_model is None:
        log.info("Loading embedding model (once) …")
        _embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    if _loc_vecs is None:
        _loc_vecs = _embed_model.encode(_loc_descs)

    q     = _embed_model.encode([command])
    scores = cosine_similarity(q, _loc_vecs)[0]
    idx    = int(np.argmax(scores))
    score  = float(scores[idx])

    if score >= EMBED_THRESH:
        return _loc_keys[idx], score
    return None, score


def find_destination(command: str) -> tuple[str | None, float]:
    if MATCH_MODE == "embedding":
        return _embedding_match(command)
    return _fuzzy_match(command)


# ══════════════════════════════════════════════
# 4. VALIDATION
# ══════════════════════════════════════════════

def val1_keyword(text: str, intent: dict) -> bool:
    """
    Val 1 – keyword gate.
    Passes if the text contains at least one recognized intent keyword
    or a room mention, i.e. the utterance is navigation-related.
    """
    if intent["intent"] in ("go", "return"):
        return True
    if intent["room_mention"] is not None:
        return True
    # Also pass if any alias word appears verbatim
    low = text.lower()
    return any(alias in low for alias in ALIAS_LOOKUP)


def val2_room_check(dest: str | None) -> bool:
    """
    Val 2 – room validity gate.
    Passes if the matched destination is actually in the floor graph.
    """
    return dest is not None and dest in FLOOR_GRAPH.nodes


# ══════════════════════════════════════════════
# 5. PATHFINDING
# ══════════════════════════════════════════════

def get_path(start: str, end: str) -> list[str]:
    try:
        return nx.shortest_path(FLOOR_GRAPH, start, end)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        log.error(f"No path from {start!r} to {end!r}")
        return []


# ══════════════════════════════════════════════
# 6. ROS2 PUBLISHER  (gracefully stubbed)
# ══════════════════════════════════════════════

def publish_nav_goal(destination: str) -> None:
    if not USE_ROS2:
        log.info(f"[ROS2 stub] Navigation goal: {destination}")
        return

    # rclpy is only imported here so the whole module loads on Windows too
    try:
        import rclpy
        from rclpy.node import Node
        from std_msgs.msg import String

        rclpy.init(args=None)
        node = rclpy.create_node("voice_nav_publisher")
        pub  = node.create_publisher(String, ROS2_TOPIC, 10)
        time.sleep(0.2)
        msg = String(); msg.data = destination
        pub.publish(msg)
        log.info(f"[ROS2] Published: {destination}")
        node.destroy_node()
        rclpy.shutdown()

    except Exception as e:
        log.error(f"ROS2 publish failed: {e}. Running in stub mode.")


# ══════════════════════════════════════════════
# 7. MAIN LOOP
# ══════════════════════════════════════════════

def main() -> None:
    current = HOME_LOCATION
    speak("Robot ready. Where should I go?")

    while True:
        retries   = 0
        dest_confirmed: str | None = None

        # ── Listen → match → validate loop ──────
        while retries <= MAX_RETRIES and dest_confirmed is None:

            # Step A: record
            raw = listen()
            if not raw:
                speak("I didn't catch that. Please try again.")
                retries += 1
                continue

            # Step B: immediate acknowledgment  ← NEW
            speak(f"You said: {raw}")

            # Step C: normalize + intent
            cleaned = normalize(raw)
            intent  = extract_intent(cleaned)
            log.info(f"Normalized: {cleaned!r}  intent={intent['intent']}")

            # Step D: semantic match
            dest, score = find_destination(cleaned)
            log.info(f"Match: {dest!r}  score={score:.2f}")

            # Step E: Val 1 – keyword check
            if not val1_keyword(cleaned, intent):
                log.warning("Val1 failed – no navigation keyword detected.")
                speak("I'm not sure that's a destination. Can you say the room name?")
                retries += 1
                continue

            # Step F: Val 2 – room validity
            if not val2_room_check(dest):
                log.warning(f"Val2 failed – {dest!r} not in map.")
                retries += 1
                if retries <= MAX_RETRIES:
                    speak("I couldn't find that room. Please repeat the room number.")
                else:
                    speak("I'm having trouble understanding. Please try again.")
                continue

            # Step G: Confidence check
            threshold = EMBED_THRESH if MATCH_MODE == "embedding" else FUZZY_THRESH / 100
            if score < threshold:
                retries += 1
                speak(f"I'm not confident I understood. Did you mean {DISPLAY[dest]}?")
                # Wait for a yes/no (simplified: re-listen and check for yes)
                confirm_raw = listen()
                if confirm_raw and any(
                    w in confirm_raw.lower() for w in ("yes", "yeah", "correct", "yep", "right")
                ):
                    dest_confirmed = dest
                else:
                    speak("OK, let me try again. Please repeat your destination.")
                continue

            # Step H: Confirmation TTS  ← NEW
            speak(f"Did you mean {DISPLAY[dest]}?")
            confirm_raw = listen()
            if confirm_raw and any(
                w in confirm_raw.lower() for w in ("yes", "yeah", "correct", "yep", "right", "go")
            ):
                dest_confirmed = dest
            else:
                speak("Got it, please say your destination again.")
                retries += 1

        # ── If still no confirmed destination ───
        if dest_confirmed is None:
            log_command(raw or "", cleaned or "", None, 0.0, False)
            speak("I'm sorry, I couldn't understand. Please press the call button.")
            continue

        # ── Same location check ──────────────────
        if dest_confirmed == current:
            speak(f"I'm already at {DISPLAY[dest_confirmed]}.")
            continue

        # ── Pathfinding ──────────────────────────
        path = get_path(current, dest_confirmed)
        if not path:
            speak(f"I cannot find a path to {DISPLAY[dest_confirmed]}.")
            continue

        path_display = " then ".join(DISPLAY.get(p, p) for p in path)
        log_command(raw, cleaned, dest_confirmed, score, True, path)

        # ── Parallel: ROS2 + TTS ─────────────────
        speak(f"Got it, moving to {DISPLAY[dest_confirmed]}. Route: {path_display}.")
        speak("Please move aside, robot coming through.")

        publish_nav_goal(dest_confirmed)

        # Simulated travel (replace with real nav callback / action client)
        time.sleep(2)
        current = dest_confirmed
        speak(f"Arrived at {DISPLAY[dest_confirmed]}.")

        # ── Auto-return to hub ───────────────────
        if AUTO_RETURN_HOME and current != HOME_LOCATION:
            time.sleep(1)
            speak(f"Returning to {DISPLAY[HOME_LOCATION]}.")
            return_path = get_path(current, HOME_LOCATION)
            if return_path:
                publish_nav_goal(HOME_LOCATION)
                time.sleep(2)
                current = HOME_LOCATION
                speak(f"Back at {DISPLAY[HOME_LOCATION]}. Ready for next command.")


if __name__ == "__main__":
    main()
