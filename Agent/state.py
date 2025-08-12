# voice_assistant/state.py
from threading import Event

class SharedState:
    def __init__(self):
        self.user_is_speaking = Event()
        self.system_is_speaking = Event()

    def reset(self):
        self.user_is_speaking.clear()
        self.system_is_speaking.clear()
