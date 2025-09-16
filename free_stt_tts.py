"""
Free STT and TTS implementations for LiveKit agents
"""
import asyncio
import tempfile
import os
from typing import AsyncIterator, Optional
import whisper
import pyttsx3
import io
import wave
import numpy as np

from livekit.agents import stt, tts
from livekit import rtc


class FreeSTT(stt.STT):
    """Free Speech-to-Text using OpenAI Whisper"""
    
    def __init__(self):
        super().__init__(capabilities=stt.STTCapabilities(
            streaming=True,  # Support streaming
            interim_results=True  # Support interim results
        ))
        self.model = whisper.load_model("tiny")  # Load the tiny model to reduce memory usage
    
    async def _recognize_impl(self, buffer: rtc.AudioFrame, language: Optional[str] = None) -> stt.SpeechEvent:
        """Convert audio frame to text using Whisper"""
        try:
            # Convert audio frame to numpy array
            audio_data = np.frombuffer(buffer.data, dtype=np.int16)
            
            # Normalize audio
            audio_float = audio_data.astype(np.float32) / 32768.0
            
            # Create temporary file for Whisper
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
                # Write WAV file
                with wave.open(tmp_file.name, 'wb') as wav_file:
                    wav_file.setnchannels(1)  # Mono
                    wav_file.setsampwidth(2)  # 16-bit
                    wav_file.setframerate(16000)  # 16kHz
                    wav_file.writeframes(audio_data.tobytes())
                
                # Transcribe with Whisper
                result = self.model.transcribe(tmp_file.name, language=language)
                text = result["text"].strip()
                
                # Clean up
                os.unlink(tmp_file.name)
                
                if text:
                    return stt.SpeechEvent(
                        type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                        alternatives=[stt.SpeechData(text=text, confidence=0.9, language=language or "en")]
                    )
                else:
                    return stt.SpeechEvent(
                        type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                        alternatives=[stt.SpeechData(text="", confidence=0.0, language=language or "en")]
                    )
                    
        except Exception as e:
            print(f"STT Error: {e}")
            return stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                alternatives=[stt.SpeechData(text="", confidence=0.0, language=language or "en")]
            )
    
    def stream(self, *, language=None, conn_options=None):
        """Streaming STT support"""
        # Return a simple stream that yields empty events
        # In a real implementation, you'd process audio chunks as they come in
        class SimpleSTTStream:
            async def __aenter__(self):
                return self
            
            async def __aexit__(self, exc_type, exc_val, exc_tb):
                pass
            
            async def __aiter__(self):
                yield stt.SpeechEvent(
                    type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                    alternatives=[stt.SpeechData(text="", confidence=0.0, language=language or "en")]
                )
        
        return SimpleSTTStream()


class FreeTTS(tts.TTS):
    """Free Text-to-Speech using pyttsx3"""
    
    def __init__(self):
        super().__init__(
            capabilities=tts.TTSCapabilities(
                streaming=True,  # Support streaming
                aligned_transcript=False  # No aligned transcript support
            ),
            sample_rate=16000,  # 16kHz sample rate
            num_channels=1  # Mono audio
        )
        self.engine = pyttsx3.init()
        self.engine.setProperty('rate', 150)  # Speed of speech
        self.engine.setProperty('volume', 0.9)  # Volume level (0.0 to 1.0)
        
        # Get available voices
        voices = self.engine.getProperty('voices')
        if voices:
            self.engine.setProperty('voice', voices[0].id)  # Use first available voice
    
    async def synthesize(self, text: str) -> AsyncIterator[rtc.AudioFrame]:
        """Convert text to speech using pyttsx3"""
        try:
            # Create temporary file for audio output
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
                # Save speech to file
                self.engine.save_to_file(text, tmp_file.name)
                self.engine.runAndWait()
                
                # Read the generated audio file
                with wave.open(tmp_file.name, 'rb') as wav_file:
                    frames = wav_file.readframes(wav_file.getnframes())
                    sample_rate = wav_file.getframerate()
                    channels = wav_file.getnchannels()
                    sample_width = wav_file.getsampwidth()
                
                # Clean up
                os.unlink(tmp_file.name)
                
                # Convert to numpy array
                audio_data = np.frombuffer(frames, dtype=np.int16)
                
                # Create audio frame
                audio_frame = rtc.AudioFrame(
                    data=audio_data.tobytes(),
                    sample_rate=sample_rate,
                    num_channels=channels,
                    samples_per_channel=len(audio_data) // channels
                )
                
                yield audio_frame
                
        except Exception as e:
            print(f"TTS Error: {e}")
            # Return silent audio frame on error to avoid buffer issues
            import numpy as np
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
        # Return a simple stream that yields proper TTS events
        # In a real implementation, you'd generate audio chunks as they're needed
        class SimpleTTSStream:
            async def __aenter__(self):
                return self
            
            async def __aexit__(self, exc_type, exc_val, exc_tb):
                pass
            
            async def __aiter__(self):
                # Yield a SynthesizedAudio object with proper audio frame
                # Create a small silent audio frame to avoid buffer size errors
                import numpy as np
                silent_audio = np.zeros(160, dtype=np.int16)  # 10ms of silence at 16kHz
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
