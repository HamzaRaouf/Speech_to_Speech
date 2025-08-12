#!/usr/bin/env python3
"""vad_graph.py – Live plot of voice activity detected by WebRTC VAD.

This script captures audio from the default microphone (or selected device),
runs WebRTC's VAD to decide if each short frame contains speech, and displays
an updating graph where 1 = speech detected, 0 = silence.

Usage examples:
  python vad_graph.py                # default mic, 30-ms frames
  python vad_graph.py -d 2 --mode 3  # pick device 2, aggressive VAD

Dependencies:
  pip install sounddevice numpy matplotlib webrtcvad
"""
from __future__ import annotations

import argparse
import queue
import threading
import time
from collections import deque
from typing import Deque

import matplotlib.pyplot as plt
import numpy as np
import sounddevice as sd
import webrtcvad

# ---------------- Configuration ---------------- #
SAMPLE_RATE = 16_000  # Hz – WebRTC VAD supports only 8000, 16000, 32000, 48000
FRAME_DURATION = 30   # ms – allowed: 10, 20, 30
FRAME_SAMPLES = SAMPLE_RATE * FRAME_DURATION // 1000  # samples per frame
HISTORY_FRAMES = 400  # how many detections to show (~12 s at 30 ms)

# ------------------------------------------------ #

audio_q: "queue.Queue[np.ndarray]" = queue.Queue()
stop_event = threading.Event()

def audio_callback(indata, frames, time_info, status):  # pylint: disable=unused-argument
    if status:
        print(status)
    audio_q.put(indata.copy())


def main() -> None:
    parser = argparse.ArgumentParser(description="WebRTC VAD live graph")
    parser.add_argument("-d", "--device", help="Input device index or substring")
    parser.add_argument("--mode", type=int, choices=range(4), default=3,
                        help="VAD aggressiveness (0=least, 3=most). Default 1.")
    parser.add_argument("--figsize", type=float, nargs=2, metavar=("W", "H"), default=(12, 4))
    parser.add_argument("--trigger-ms", type=int, default=150,
                        help="Minimum continuous speech duration to trigger voice (ms)")
    parser.add_argument("--hangover-ms", type=int, default=1000,
                        help="Hold time after speech ends before returning to silence (ms)")
    parser.add_argument("--energy-thresh", type=int, default=800,
                        help="Minimum mean absolute amplitude (int16) to treat frame as speech")
    args = parser.parse_args()

    # Select device (simple heuristic like previous script)
    device_idx = None
    if args.device is not None:
        try:
            device_idx = int(args.device)
        except ValueError:
            # search by substring
            for idx, dev in enumerate(sd.query_devices()):
                if dev["max_input_channels"] > 0 and args.device.lower() in dev["name"].lower():
                    device_idx = idx
                    break
            if device_idx is None:
                raise ValueError(f"No input device matching '{args.device}'")
    else:
        device_idx = sd.default.device[0]

    print(f"Using input device #{device_idx}: {sd.query_devices(device_idx)['name']}")

    vad = webrtcvad.Vad(args.mode)

    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",  # int16 PCM required for VAD
        blocksize=FRAME_SAMPLES,
        device=device_idx,
        callback=audio_callback,
    )
    stream.start()
    print("Capturing … press Ctrl+C to stop")

    history: Deque[int] = deque([0]*HISTORY_FRAMES, maxlen=HISTORY_FRAMES)
    x = np.arange(-HISTORY_FRAMES+1, 1) * (FRAME_DURATION/1000)

    plt.style.use("seaborn-v0_8-talk")
    fig, ax = plt.subplots(figsize=args.figsize)
    line, = ax.step(x, history, where="post")
    ax.set_ylim(-0.1, 1.1)
    ax.set_xlabel("Seconds (older → left)")
    ax.set_ylabel("Speech detected (1=yes)")
    ax.set_yticks([0, 1])

    trigger_frames = max(1, args.trigger_ms // FRAME_DURATION)
    hang_frames = max(1, args.hangover_ms // FRAME_DURATION)

    speech_active = False
    speech_counter = 0
    silence_counter = 0

    last_draw = time.perf_counter()
    try:
        while not stop_event.is_set():
            try:
                pcm = audio_q.get(timeout=0.1)
            except queue.Empty:
                continue

            # Calculate simple energy filter to ignore faint noise
            energy = float(np.mean(np.abs(pcm)))
            is_speech_frame = energy > args.energy_thresh and vad.is_speech(pcm.tobytes(), SAMPLE_RATE)

            if is_speech_frame:
                speech_counter += 1
                silence_counter = 0
            else:
                silence_counter += 1
                speech_counter = 0

            if not speech_active and speech_counter >= trigger_frames:
                speech_active = True
            elif speech_active and silence_counter >= hang_frames:
                speech_active = False

            history.append(1 if speech_active else 0)

            now = time.perf_counter()
            if now - last_draw >= 1/30:
                line.set_ydata(history)
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
                last_draw = now
    except KeyboardInterrupt:
        print("\nStopping …")
    finally:
        stop_event.set()
        stream.stop(); stream.close()

    plt.ioff()
    plt.show()


if __name__ == "__main__":
    plt.ion()
    main()

