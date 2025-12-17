"""Speech-to-Text using OpenAI Whisper API."""

import logging
import tempfile
from pathlib import Path
from typing import Optional, BinaryIO

import numpy as np
import soundfile as sf
from openai import AsyncOpenAI

logger = logging.getLogger(__name__)


class SpeechToText:
    """Speech-to-Text using OpenAI Whisper API."""

    def __init__(self, openai_client: AsyncOpenAI):
        """Initialize STT with OpenAI client.

        Args:
            openai_client: Async OpenAI client instance
        """
        self.client = openai_client

    async def transcribe(
        self,
        audio_data: np.ndarray,
        sample_rate: int = 16000,
        language: str = "ko",
    ) -> str:
        """Transcribe audio data to text.

        Args:
            audio_data: Audio samples as numpy array
            sample_rate: Sample rate of the audio (default 16000)
            language: Language code (default "ko" for Korean)

        Returns:
            Transcribed text
        """
        try:
            # Save audio to temporary file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                temp_path = f.name
                sf.write(temp_path, audio_data, sample_rate)

            # Transcribe using Whisper API
            with open(temp_path, "rb") as audio_file:
                transcript = await self.client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file,
                    language=language,
                    response_format="text",
                )

            # Clean up temp file
            Path(temp_path).unlink(missing_ok=True)

            return transcript.strip()

        except Exception as e:
            logger.error(f"Error transcribing audio: {e}")
            return ""

    async def transcribe_file(
        self,
        file_path: str,
        language: str = "ko",
    ) -> str:
        """Transcribe audio file to text.

        Args:
            file_path: Path to the audio file
            language: Language code (default "ko" for Korean)

        Returns:
            Transcribed text
        """
        try:
            with open(file_path, "rb") as audio_file:
                transcript = await self.client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file,
                    language=language,
                    response_format="text",
                )
            return transcript.strip()

        except Exception as e:
            logger.error(f"Error transcribing file: {e}")
            return ""

    async def transcribe_bytes(
        self,
        audio_bytes: bytes,
        language: str = "ko",
    ) -> str:
        """Transcribe audio bytes to text.

        Args:
            audio_bytes: Audio data as bytes
            language: Language code (default "ko" for Korean)

        Returns:
            Transcribed text
        """
        try:
            # Save bytes to temporary file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                f.write(audio_bytes)
                temp_path = f.name

            result = await self.transcribe_file(temp_path, language)

            # Clean up
            Path(temp_path).unlink(missing_ok=True)

            return result

        except Exception as e:
            logger.error(f"Error transcribing bytes: {e}")
            return ""
