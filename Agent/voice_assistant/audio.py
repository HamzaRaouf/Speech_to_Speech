# # voice_assistant/audio.py

import speech_recognition as sr
import pygame
import time
import logging
import pydub
from io import BytesIO
from pydub import AudioSegment
from functools import lru_cache
import sounddevice as sd
import soundfile as sf
import numpy as np
import wave
import pyaudio
import logging
from colorama import Fore

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

@lru_cache(maxsize=None)
def get_recognizer():
    """
    Return a cached speech recognizer instance
    """
    return sr.Recognizer()

def record_audio(file_path, timeout=10, phrase_time_limit=None, retries=3, energy_threshold=2000, 
                 pause_threshold=1, phrase_threshold=0.1, dynamic_energy_threshold=True, 
                 calibration_duration=1):
    """
    Record audio from the microphone and save it as an MP3 file.
    
    Args:
    file_path (str): The path to save the recorded audio file.
    timeout (int): Maximum time to wait for a phrase to start (in seconds).
    phrase_time_limit (int): Maximum time for the phrase to be recorded (in seconds).
    retries (int): Number of retries if recording fails.
    energy_threshold (int): Energy threshold for considering whether a given chunk of audio is speech or not.
    pause_threshold (float): How much silence the recognizer interprets as the end of a phrase (in seconds).
    phrase_threshold (float): Minimum length of a phrase to consider for recording (in seconds).
    dynamic_energy_threshold (bool): Whether to enable dynamic energy threshold adjustment.
    calibration_duration (float): Duration of the ambient noise calibration (in seconds).
    """
    recognizer = get_recognizer()
    recognizer.energy_threshold = energy_threshold
    recognizer.pause_threshold = pause_threshold
    recognizer.phrase_threshold = phrase_threshold
    recognizer.dynamic_energy_threshold = dynamic_energy_threshold
    
    for attempt in range(retries):
        try:
            with sr.Microphone() as source:
                logging.info("Calibrating for ambient noise...")
                recognizer.adjust_for_ambient_noise(source, duration=calibration_duration)
                logging.info("Recording started")
                # Listen for the first phrase and extract it into audio data
                audio_data = recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
                logging.info("Recording complete")

                # Convert the recorded audio data to an MP3 file
                wav_data = audio_data.get_wav_data()
                audio_segment = pydub.AudioSegment.from_wav(BytesIO(wav_data))
                mp3_data = audio_segment.export(file_path, format="mp3", bitrate="128k", parameters=["-ar", "22050", "-ac", "1"])
                return
        except sr.WaitTimeoutError:
            logging.warning(f"Listening timed out, retrying... ({attempt + 1}/{retries})")
        except Exception as e:
            logging.error(f"Failed to record audio: {e}")
            if attempt == retries -1:
                raise
        
    logging.error("Recording failed after all retries")

def play_audio(file_path):
    """
    Play an audio file using pygame.
    
    Args:
    file_path (str): The path to the audio file to play.
    """
    try:
        pygame.mixer.init()
        pygame.mixer.music.load(file_path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            pygame.time.wait(100)
    except pygame.error as e:
        logging.error(f"Failed to play audio: {e}")
    except Exception as e:
        logging.error(f"An unexpected error occurred while playing audio: {e}")
    finally:
        pygame.mixer.quit()




# ============================= Changes for VAD ===========================
# # voice_assistant/audio.py

# import sounddevice as sd
# import soundfile as sf
# import threading
# import numpy as np
# from pydub import AudioSegment
# import logging
# import os

# # Configure logging
# logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# # Global variables to control playback
# playback_thread = None
# stop_event = threading.Event()


# def play_audio(file_path):
#     """
#     Play a WAV or MP3 file using sounddevice. Playback can be interrupted using stop_audio().
    
#     Args:
#         file_path (str): Path to the audio file (supports .wav and .mp3).
#     """
#     def _play():
#         try:
#             if file_path.endswith(".wav"):
#                 data, samplerate = sf.read(file_path, dtype='float32')
#             elif file_path.endswith(".mp3"):
#                 audio = AudioSegment.from_mp3(file_path).set_channels(1).set_frame_rate(16000)
#                 data = np.array(audio.get_array_of_samples()).astype(np.float32) / (2 ** 15)
#                 samplerate = 16000
#             else:
#                 logging.error(f"Unsupported audio format: {file_path}")
#                 return

#             sd.play(data, samplerate)

#             # Wait until playback finishes or is interrupted
#             while sd.get_stream().active:
#                 if stop_event.is_set():
#                     logging.info("🔇 Stopping playback early due to interruption.")
#                     sd.stop()
#                     break

#             sd.stop()

#         except Exception as e:
#             logging.error(f"Error during audio playback: {e}")

#     # Launch playback in a new thread
#     global playback_thread
#     stop_event.clear()
#     playback_thread = threading.Thread(target=_play)
#     playback_thread.start()


# def stop_audio():
#     """
#     Interrupt the currently playing audio by setting the stop flag and joining the thread.
#     """
#     stop_event.set()
#     global playback_thread
#     if playback_thread and playback_thread.is_alive():
#         playback_thread.join()


# def delete_file(path):
#     """
#     Delete a file if it exists, with logging.
    
#     Args:
#         path (str): Path to the file to delete.
#     """
#     try:
#         if os.path.exists(path):
#             os.remove(path)
#             logging.info(f"🧹 Deleted file: {path}")
#     except Exception as e:
#         logging.warning(f"Could not delete {path}: {e}")
