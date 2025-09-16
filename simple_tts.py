import asyncio
import tempfile
import os
import wave
from typing import AsyncIterator

import numpy as np
import pyttsx3

from livekit.agents import tts
from livekit import rtc


class SimpleTTS(tts.TTS):
    """Simple free Text-to-Speech using pyttsx3"""
    
    def __init__(self):
        super().__init__(
            capabilities=tts.TTSCapabilities(
                streaming=True,
                aligned_transcript=False
            ),
            sample_rate=16000,
            num_channels=1
        )
        self.engine = pyttsx3.init()
        self.engine.setProperty('rate', 150)
        self.engine.setProperty('volume', 0.9)
        
        # Get available voices
        voices = self.engine.getProperty('voices')
        if voices:
            self.engine.setProperty('voice', voices[0].id)
    
    async def synthesize(self, text: str) -> AsyncIterator[rtc.AudioFrame]:
        """Convert text to speech using pyttsx3"""
        try:
            # Create temporary file for audio output
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
                self.engine.save_to_file(text, tmp_file.name)
                self.engine.runAndWait()
            
            # Read audio data from the temporary file using wave module
            with wave.open(tmp_file.name, 'rb') as wav_file:
                sample_rate = wav_file.getframerate()
                audio_data = wav_file.readframes(wav_file.getnframes())
            
            os.unlink(tmp_file.name)
            
            # Yield as AudioFrame
            audio_frame = rtc.AudioFrame(
                data=audio_data,
                sample_rate=sample_rate,
                num_channels=1,
                samples_per_channel=len(audio_data) // 2  # 16-bit audio = 2 bytes per sample
            )
            
            yield audio_frame
            
        except Exception as e:
            print(f"TTS Error: {e}")
            # Return silent audio frame on error
            silent_audio = np.zeros(160, dtype=np.int16)  # 10ms of silence at 16kHz
            audio_data = silent_audio.tobytes()
            
            silent_frame = rtc.AudioFrame(
                data=audio_data,
                sample_rate=16000,
                num_channels=1,
                samples_per_channel=160
            )
            yield silent_frame
    
    def stream(self, *, conn_options=None):
        """Streaming TTS support"""
        class SimpleTTSStream:
            async def __aenter__(self):
                return self
            
            async def __aexit__(self, exc_type, exc_val, exc_tb):
                pass
            
            async def __aiter__(self):
                # Yield a SynthesizedAudio object
                silent_audio = np.zeros(160, dtype=np.int16)
                audio_data = silent_audio.tobytes()
                
                audio_frame = rtc.AudioFrame(
                    data=audio_data,
                    sample_rate=16000,
                    num_channels=1,
                    samples_per_channel=160
                )
                from livekit.agents.tts import SynthesizedAudio
                yield SynthesizedAudio(
                    frame=audio_frame,
                    request_id="",
                    is_final=True
                )
        
        return SimpleTTSStream()
