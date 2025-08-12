# vad_listener.py
import sounddevice as sd
import numpy as np
import torch
from queue import Queue
from state import SharedState

# ── Silero VAD load ─────────────────────────────────────────────────────────
model, utils = torch.hub.load(
    repo_or_dir="snakers4/silero-vad",
    model="silero_vad",
    trust_repo=True,
)
(get_speech_timestamps, _, _, _, _) = utils   # we drop collect_chunks

# ── Safe NumPy chunker ──────────────────────────────────────────────────────
def collect_chunks_numpy(wav_1d: np.ndarray, ts_list):
    pieces = [
        wav_1d[int(ts["start"]) : int(ts["end"])]
        for ts in ts_list
        if ts["end"] > ts["start"]
    ]
    return np.concatenate(pieces) if pieces else np.empty(0, dtype=wav_1d.dtype)

# ── Listener thread ─────────────────────────────────────────────────────────
def vad_listener(audio_queue: Queue, state: SharedState, sample_rate: int = 16_000):
    print("🎧 VAD listening thread started…")
    buffer_size = sample_rate * 5  # seconds → samples

    while True:
        try:
            # 1️⃣  Record 5-second ring buffer
            audio = sd.rec(buffer_size, samplerate=sample_rate,
                           channels=1, dtype="float32")
            sd.wait()

            # 2️⃣  Flatten → 1-D float32
            wav = np.asarray(audio, dtype=np.float32).reshape(-1)
            if wav.size == 0:
                print("❌ Empty buffer – skipping")
                continue

            # 3️⃣  Clip to (-1, 1)
            wav = np.clip(wav, -1.0, 1.0)

            # 4️⃣  Run VAD
            speech_ts = get_speech_timestamps(wav, model,
                                              sampling_rate=sample_rate)
            print("🧠 VAD result:", speech_ts)
            if not speech_ts:
                print("🔇 No speech detected.")
                continue

            # 5️⃣  Clamp timestamps to valid range
            for ts in speech_ts:
                ts["start"] = max(0, min(ts["start"], len(wav) - 1))
                ts["end"]   = max(0, min(ts["end"],   len(wav)))

            # 6️⃣  Slice speech with our own NumPy helper
            speech_audio = collect_chunks_numpy(wav, speech_ts)
            if speech_audio.size == 0:
                print("⚠️  Chunk empty after slicing – skipping")
                continue

            # 7️⃣  Send to main thread
            audio_queue.put((speech_audio, sample_rate))
            state.user_is_speaking.set()
            print("✅ Speech chunk queued, len:", len(speech_audio))

        except Exception as err:
            print("❌ Error in VAD processing:", err)
