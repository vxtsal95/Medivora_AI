"""Local English speech recognition; no persistent audio storage."""
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from threading import Lock
import os

_lock = Lock()
@lru_cache(maxsize=1)
def model():
    from faster_whisper import WhisperModel
    return WhisperModel(os.getenv('WHISPER_MODEL','base.en'), device='cpu', compute_type='int8')

def transcribe(path):
    start = perf_counter()
    with _lock:
        segments, info = model().transcribe(str(path), language='en', beam_size=5, vad_filter=True)
        text = ' '.join(s.text.strip() for s in segments).strip()
    return {'transcript': text, 'duration_seconds': info.duration, 'latency_seconds': round(perf_counter()-start,3)}

def transcribe_bytes(audio):
    if not audio or len(audio)>8*1024*1024:
        raise ValueError('Audio must be between 1 byte and 8 MiB')
    with TemporaryDirectory() as folder:
        path=Path(folder)/'recording.webm'
        path.write_bytes(audio)
        return transcribe(path)
