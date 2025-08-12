import logging
import time
import threading
import queue
import os
from colorama import Fore, init
from voice_assistant.audio import record_audio, play_audio
from voice_assistant.transcription import transcribe_audio
from voice_assistant.response_generation import generate_response
from voice_assistant.text_to_speech import text_to_speech
from voice_assistant.utils import delete_file
from voice_assistant.config import Config
from voice_assistant.api_key_manager import get_transcription_api_key, get_response_api_key, get_tts_api_key
import torch
import numpy
import sounddevice as sd
from abc import ABC, abstractmethod
from collections import deque
import wave

# Observer Pattern Implementation
class SpeechObserver(ABC):
    @abstractmethod
    def on_speech_detected(self):
        pass

class SpeechSubject:
    def __init__(self):
        self._observers = []
        self._speaking = False

    def attach(self, observer: SpeechObserver):
        if observer not in self._observers:
            self._observers.append(observer)

    def detach(self, observer: SpeechObserver):
        self._observers.remove(observer)

    def notify_speech_detected(self):
        for observer in self._observers:
            observer.on_speech_detected()

    @property
    def speaking(self):
        return self._speaking

    @speaking.setter
    def speaking(self, value):
        self._speaking = value

class AudioPlayer(SpeechObserver):
    def __init__(self, speech_subject):
        self.speech_subject = speech_subject
        self.speech_subject.attach(self)
        self.should_stop = False
        self._current_stream = None
        self._audio_data = None
        self._stream_finished = threading.Event()

    def on_speech_detected(self):
        if self.speech_subject.speaking:
            self.should_stop = True
            logging.info(Fore.YELLOW + "Speech detected during playback, interrupting..." + Fore.RESET)
            if self._current_stream:
                try:
                    self._current_stream.abort()  # Use abort instead of stop for immediate effect
                    self._stream_finished.set()
                except Exception as e:
                    logging.error(f"Error stopping stream: {e}")

    def play(self, audio_file):
        self.should_stop = False
        self._stream_finished.clear()
        self.speech_subject.speaking = True
        
        try:
            import soundfile as sf
            import sounddevice as sd
            
            # Read the entire audio file
            with sf.SoundFile(audio_file) as f:
                self._audio_data = f.read()
                samplerate = f.samplerate
                channels = len(self._audio_data.shape) if len(self._audio_data.shape) > 1 else 1
                
                def callback(outdata, frames, time, status):
                    if status:
                        logging.warning(f"Status: {status}")
                    if self.should_stop:
                        raise sd.CallbackAbort  # Use CallbackAbort for immediate stop
                    
                    if len(self._audio_data) > 0:
                        if len(self._audio_data) >= frames:
                            outdata[:] = self._audio_data[:frames].reshape(-1, channels)
                            self._audio_data = self._audio_data[frames:]
                        else:
                            outdata[:len(self._audio_data)] = self._audio_data.reshape(-1, channels)
                            outdata[len(self._audio_data):] = 0
                            self._audio_data = numpy.array([])
                    else:
                        raise sd.CallbackStop
                
                def finished_callback():
                    self.speech_subject.speaking = False
                    self._stream_finished.set()
                
                stream = sd.OutputStream(
                    samplerate=samplerate,
                    channels=channels,
                    callback=callback,
                    finished_callback=finished_callback
                )
                self._current_stream = stream
                
                with stream:
                    stream.start()
                    while stream.active and not self.should_stop:
                        self._stream_finished.wait(timeout=0.1)
                        if self._stream_finished.is_set():
                            break
                            
        except Exception as e:
            logging.error(f"Error playing audio: {e}")
        finally:
            self.speech_subject.speaking = False
            self._current_stream = None
            self._audio_data = None
            self._stream_finished.set()

# Create global instances
speech_subject = SpeechSubject()
audio_player = AudioPlayer(speech_subject)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Initialize colorama
init(autoreset=True)

# Global variables and constants
SAMPLE_RATE = 16000  # 16 kHz sample rate
CHUNK_SIZE = 512  # Required chunk size for Silero VAD at 16kHz
SPEECH_WINDOW = 5  # Number of frames to check for speech
VAD_THRESHOLD = 0.5  # VAD confidence threshold
PRE_BUFFER_SIZE = int(0.5 * SAMPLE_RATE)  # 0.5 seconds of pre-buffer

is_playing = False
stop_event = threading.Event()
audio_q = queue.Queue()
vad_buffer = deque(maxlen=SPEECH_WINDOW)
pre_speech_buffer = deque(maxlen=PRE_BUFFER_SIZE)
calibrated = False

class AudioBuffer:
    def __init__(self):
        self.buffer = numpy.array([], dtype=numpy.float32)
        self.is_speech_started = False
        self.speech_buffer = []

    def add_samples(self, samples):
        self.buffer = numpy.append(self.buffer, samples)

    def get_chunks(self, chunk_size):
        chunks = []
        while len(self.buffer) >= chunk_size:
            chunk = self.buffer[:chunk_size]
            chunks.append(chunk)
            self.buffer = self.buffer[chunk_size:]
        return chunks

    def clear(self):
        self.buffer = numpy.array([], dtype=numpy.float32)
        self.speech_buffer = []
        self.is_speech_started = False

class VoiceDetector:
    def __init__(self):
        from silero_vad import load_silero_vad
        self.model = load_silero_vad()
        self.model.eval()
        self.audio_buffer = AudioBuffer()
        self.speech_detected = False
        self.speech_start_time = None
        self.reset_state()

    def reset_state(self):
        self.triggered = False
        self.voiced_frames = 0
        self.silent_frames = 0
        self.speech_detected = False
        self.speech_start_time = None
        self.audio_buffer.clear()

    def is_speech(self, audio_chunk):
        try:
            if len(audio_chunk) != CHUNK_SIZE:
                return False

            audio_tensor = torch.from_numpy(audio_chunk).float()
            audio_tensor = audio_tensor.unsqueeze(0)

            with torch.no_grad():
                speech_prob = self.model(audio_tensor, SAMPLE_RATE)
                return speech_prob.item() > VAD_THRESHOLD

        except Exception as e:
            logging.error(f"Error in speech detection: {e}")
            return False

    def save_audio(self, filename='test.wav'):
        if len(self.audio_buffer.speech_buffer) > 0:
            try:
                audio_data = numpy.concatenate(self.audio_buffer.speech_buffer)
                with wave.open(filename, 'wb') as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)  # 16-bit audio
                    wf.setframerate(SAMPLE_RATE)
                    # Convert float32 to int16
                    audio_data_int = (audio_data * 32767).astype(numpy.int16)
                    wf.writeframes(audio_data_int.tobytes())
                return True
            except Exception as e:
                logging.error(f"Error saving audio: {e}")
                return False
        return False

    def process_audio(self, audio_chunk):
        # Always add incoming audio to pre-speech buffer
        for sample in audio_chunk:
            pre_speech_buffer.append(sample)

        # Add new audio to buffer
        self.audio_buffer.add_samples(audio_chunk)
        chunks = self.audio_buffer.get_chunks(CHUNK_SIZE)
        
        for chunk in chunks:
            is_speech = self.is_speech(chunk)
            vad_buffer.append(is_speech)
            
            if any(vad_buffer):
                if not self.speech_detected:
                    # Speech just started - include pre-buffer
                    self.speech_detected = True
                    self.speech_start_time = time.time()
                    self.audio_buffer.is_speech_started = True
                    # Add pre-buffer to speech buffer
                    self.audio_buffer.speech_buffer.append(numpy.array(pre_speech_buffer))
                
                # Continue adding audio while speech is detected
                self.audio_buffer.speech_buffer.append(chunk)
                return True
            
            elif self.speech_detected:
                # Add a bit more audio after speech ends
                self.audio_buffer.speech_buffer.append(chunk)
                # Check if we've captured enough silence
                if len(self.audio_buffer.speech_buffer) > 5:  # About 100ms of silence
                    self.save_audio()
                    self.reset_state()
                    return False
        
        return self.speech_detected

voice_detector = VoiceDetector()

# Function to check if the assistant is speaking
def is_assistant_speaking():
    return is_playing

def vad_callback(indata, frames, time_info, status):
    """
    VAD callback function to process microphone data.
    """
    if status:
        logging.warning(f"VAD callback status: {status}")
    
    try:
        if indata.ndim > 1:
            indata = indata.mean(axis=1)
        
        if numpy.any(indata):
            audio_q.put(indata.copy())
    except Exception as e:
        logging.error(f"Error in VAD callback: {e}")

def silero_vad_listener():
    """
    Enhanced Silero VAD listener that continuously monitors for speech,
    even during playback.
    """
    try:
        # Initialize input stream with smaller blocksize
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype='float32',      
            blocksize=CHUNK_SIZE,  # Use the same size as required by Silero VAD
            callback=vad_callback
        ) as stream:
            logging.info("VAD listener started")
            
            while not stop_event.is_set():
                try:
                    # Get audio frame with a short timeout
                    frame = audio_q.get(timeout=0.1)
                    
                    # Process frame for speech detection
                    if voice_detector.process_audio(frame):
                        logging.info(Fore.GREEN + "Speech detected!" + Fore.RESET)
                        
                        # If assistant is speaking, interrupt it
                        if is_playing:
                            logging.info(Fore.YELLOW + "Interrupting current playback..." + Fore.RESET)
                            speech_subject.notify_speech_detected()
                            stop_event.set()
                            time.sleep(0.1)  # Small delay to allow cleanup
                            stop_event.clear()
                            voice_detector.reset_state()
                            
                except queue.Empty:
                    continue
                except Exception as e:
                    logging.error(f"Error processing audio frame: {e}")
                    time.sleep(0.1)
                    
    except Exception as e:
        logging.error(f"Error in VAD listener: {e}")
    finally:
        logging.info("VAD listener stopped")

# Function to stop audio playback when new speech is detected
def stop_playing_audio():
    """
    This function should be called to stop the audio playback process.
    """
    global is_playing
    is_playing = False

# Function to play the audio file in a separate thread
def play_audio_in_background(output_file_updated):
    """Play audio file in background with interruption support"""
    global is_playing
    try:
        is_playing = True
        audio_player.play(output_file_updated)
    finally:
        is_playing = False

# Main function for speech-to-text, response generation, and text-to-speech
def listen_and_process_speech():
    chat_history = [{"role": "system", "content": """ You are a helpful Assistant called Verbi. 
         You are friendly and fun and you will help the users with their requests.
         Your answers are short and concise and should be no more than 3 lines."""}]
    
    global calibrated
    calibration_count = 0
    max_calibration_attempts = 3
    
    while True:
        try:
            # Calibrate for ambient noise only at the start or after errors
            if not calibrated and calibration_count < max_calibration_attempts:
                logging.info("Calibrating for ambient noise...")
                time.sleep(1)  # Give time for system to settle
                calibrated = True
                calibration_count += 1

            # Record audio from the microphone
            record_audio(Config.INPUT_AUDIO)

            # Get the API key for transcription
            transcription_api_key = get_transcription_api_key()
            
            # Transcribe the audio file
            user_input = transcribe_audio(Config.TRANSCRIPTION_MODEL, transcription_api_key, Config.INPUT_AUDIO, Config.LOCAL_MODEL_PATH)

            # Check if the transcription is empty
            if not user_input:
                logging.info("No transcription was returned. Starting recording again.")
                continue
                
            logging.info(Fore.GREEN + "You said: " + user_input + Fore.RESET)

            # Check for exit keywords
            if "goodbye" in user_input.lower() or "arrivederci" in user_input.lower():
                break

            # Generate and play response even if assistant is currently speaking
            # The observer pattern will handle interruption if needed
            
            # Append the user's input to the chat history
            chat_history.append({"role": "user", "content": user_input})

            # Get the API key for response generation
            response_api_key = get_response_api_key()

            # Generate a response
            response_text = generate_response(Config.RESPONSE_MODEL, response_api_key, chat_history, Config.LOCAL_MODEL_PATH)
            logging.info(Fore.CYAN + "Response: " + response_text + Fore.RESET)

            # Append the assistant's response to the chat history
            if len(chat_history) >= 5:
                del(chat_history[1])  # Limit chat history size
            chat_history.append({"role": "assistant", "content": response_text})

            # Set output file format based on the TTS model
            if Config.TTS_MODEL in ['openai', 'elevenlabs', 'melotts', 'cartesia']:
                output_file = 'output.mp3'
            else:
                output_file = 'output.wav'

            # Get the API key for TTS
            tts_api_key = get_tts_api_key()

            # Convert the response text to speech
            text_to_speech(Config.TTS_MODEL, tts_api_key, response_text, output_file, Config.LOCAL_MODEL_PATH)

            # Play the generated speech audio in a separate thread
            output_file_updated = f"voice_assistant/{output_file}"
            
            # Start a new thread for audio playback
            playback_thread = threading.Thread(target=play_audio_in_background, args=(output_file_updated,))
            playback_thread.start()

            # Wait for playback to complete or be interrupted
            playback_thread.join(timeout=30)  # Add timeout to prevent hanging

            # Clean up audio files
            try:
                if os.path.exists(output_file):
                    delete_file(output_file)
                delete_file(Config.INPUT_AUDIO)
            except Exception as e:
                logging.warning(f"Error cleaning up files: {e}")

        except Exception as e:
            logging.error(Fore.RED + f"An error occurred: {e}" + Fore.RESET)
            calibrated = False  # Reset calibration on error
            try:
                delete_file(Config.INPUT_AUDIO)
                if 'output_file' in locals():
                    delete_file(output_file)
            except:
                pass
            time.sleep(1)

# Main function to run the voice assistant with multi-threading
def main():
    # Start the Silero VAD listener in a separate thread
    vad_thread = threading.Thread(target=silero_vad_listener)
    vad_thread.daemon = True
    vad_thread.start()

    # Start the listening and processing in a separate thread
    listening_thread = threading.Thread(target=listen_and_process_speech)
    listening_thread.daemon = True
    listening_thread.start()

    # Keep the main thread alive
    while True:
        time.sleep(1)

if __name__ == "__main__":
    main()
