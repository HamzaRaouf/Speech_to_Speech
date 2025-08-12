# voice_assistant/controller.py
import soundfile as sf
from voice_assistant.transcription import transcribe_audio
from voice_assistant.response_generation import generate_response
from voice_assistant.text_to_speech import text_to_speech
from voice_assistant.audio import play_audio, stop_audio
from voice_assistant.utils import delete_file
from voice_assistant.config import Config
from voice_assistant.api_key_manager import get_transcription_api_key, get_response_api_key, get_tts_api_key
import tempfile
import os
import logging
from colorama import Fore, init
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def handle_conversation(audio_data, sr, chat_history, state):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
        sf.write(f.name, audio_data, sr)
        input_path = f.name

    transcription_api_key = get_transcription_api_key()
    user_input = transcribe_audio(Config.TRANSCRIPTION_MODEL, transcription_api_key, input_path, Config.LOCAL_MODEL_PATH)
    logging.info(Fore.GREEN + "You said: " + user_input + Fore.RESET)
    os.remove(input_path)

    if not user_input:
        return None

    chat_history.append({"role": "user", "content": user_input})
    response_api_key = get_response_api_key()
    response = generate_response(Config.RESPONSE_MODEL, response_api_key, chat_history, Config.LOCAL_MODEL_PATH)
    logging.info(Fore.CYAN + "Response: " + response + Fore.RESET)
    chat_history.append({"role": "assistant", "content": response})
    tts_api_key = get_tts_api_key()
    if Config.TTS_MODEL == 'openai' or Config.TTS_MODEL == 'elevenlabs' or Config.TTS_MODEL == 'melotts' or Config.TTS_MODEL == 'cartesia':
        output_file = 'output.mp3'
    else:
        output_file = 'output.wav'

    text_to_speech(Config.TTS_MODEL, tts_api_key, response, output_file, Config.LOCAL_MODEL_PATH)

    state.system_is_speaking.set()
    output_file_updated = f"voice_assistant/{output_file}"
    play_audio(output_file_updated)
    state.system_is_speaking.clear()
