"""Voice clone manager using ElevenLabs Instant Voice Clone."""

import logging
import tempfile
import uuid
from pathlib import Path
from typing import Optional, List
from dataclasses import dataclass

import numpy as np
import soundfile as sf
from elevenlabs.client import AsyncElevenLabs

from ..database import DatabaseRepository, ClonedVoice

logger = logging.getLogger(__name__)


@dataclass
class VoiceCloneResult:
    """Result of voice cloning operation."""

    success: bool
    voice_id: Optional[str] = None
    voice_name: Optional[str] = None
    error: Optional[str] = None


class VoiceCloneManager:
    """Manager for ElevenLabs voice cloning."""

    def __init__(
        self,
        api_key: str,
        db_repository: DatabaseRepository,
    ):
        """Initialize voice clone manager.

        Args:
            api_key: ElevenLabs API key
            db_repository: Database repository for persistence
        """
        self.client = AsyncElevenLabs(api_key=api_key)
        self.db = db_repository

    async def clone_voice(
        self,
        user_id: uuid.UUID,
        audio_data: np.ndarray,
        sample_rate: int = 16000,
        voice_name: Optional[str] = None,
        description: str = "Custom voice clone",
    ) -> VoiceCloneResult:
        """Clone a voice from audio data.

        Args:
            user_id: User ID to associate with the cloned voice
            audio_data: Audio samples as numpy array (should be at least 30 seconds)
            sample_rate: Sample rate of the audio
            voice_name: Optional name for the voice
            description: Description of the voice

        Returns:
            VoiceCloneResult with success status and voice ID
        """
        try:
            # Check audio duration
            duration = len(audio_data) / sample_rate
            if duration < 30:
                return VoiceCloneResult(
                    success=False,
                    error=f"Audio too short: {duration:.1f}s. Need at least 30 seconds.",
                )

            # Save audio to temporary file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                temp_path = f.name
                sf.write(temp_path, audio_data, sample_rate)

            # Generate voice name if not provided
            if not voice_name:
                voice_name = f"Custom Voice {uuid.uuid4().hex[:8]}"

            # Clone voice using ElevenLabs API
            with open(temp_path, "rb") as audio_file:
                voice = await self.client.voices.add(
                    name=voice_name,
                    description=description,
                    files=[audio_file],
                )

            # Clean up temp file
            Path(temp_path).unlink(missing_ok=True)

            # Save to database
            await self.db.add_cloned_voice(
                user_id=user_id,
                voice_id=voice.voice_id,
                name=voice_name,
            )

            logger.info(f"Successfully cloned voice: {voice_name} ({voice.voice_id})")

            return VoiceCloneResult(
                success=True,
                voice_id=voice.voice_id,
                voice_name=voice_name,
            )

        except Exception as e:
            logger.error(f"Error cloning voice: {e}")
            return VoiceCloneResult(
                success=False,
                error=str(e),
            )

    async def clone_voice_from_file(
        self,
        user_id: uuid.UUID,
        file_path: str,
        voice_name: Optional[str] = None,
        description: str = "Custom voice clone",
    ) -> VoiceCloneResult:
        """Clone a voice from an audio file.

        Args:
            user_id: User ID to associate with the cloned voice
            file_path: Path to the audio file
            voice_name: Optional name for the voice
            description: Description of the voice

        Returns:
            VoiceCloneResult with success status and voice ID
        """
        try:
            # Load audio file
            audio_data, sample_rate = sf.read(file_path)

            return await self.clone_voice(
                user_id=user_id,
                audio_data=audio_data,
                sample_rate=sample_rate,
                voice_name=voice_name,
                description=description,
            )

        except Exception as e:
            logger.error(f"Error loading audio file: {e}")
            return VoiceCloneResult(
                success=False,
                error=str(e),
            )

    async def clone_voice_from_bytes(
        self,
        user_id: uuid.UUID,
        audio_bytes: bytes,
        voice_name: Optional[str] = None,
        description: str = "Custom voice clone",
    ) -> VoiceCloneResult:
        """Clone a voice from audio bytes.

        Args:
            user_id: User ID to associate with the cloned voice
            audio_bytes: Audio data as bytes (WAV format)
            voice_name: Optional name for the voice
            description: Description of the voice

        Returns:
            VoiceCloneResult with success status and voice ID
        """
        try:
            # Save bytes to temporary file and load
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                f.write(audio_bytes)
                temp_path = f.name

            audio_data, sample_rate = sf.read(temp_path)
            Path(temp_path).unlink(missing_ok=True)

            return await self.clone_voice(
                user_id=user_id,
                audio_data=audio_data,
                sample_rate=sample_rate,
                voice_name=voice_name,
                description=description,
            )

        except Exception as e:
            logger.error(f"Error processing audio bytes: {e}")
            return VoiceCloneResult(
                success=False,
                error=str(e),
            )

    async def get_user_voices(self, user_id: uuid.UUID) -> List[ClonedVoice]:
        """Get all cloned voices for a user.

        Args:
            user_id: User ID

        Returns:
            List of cloned voices
        """
        return await self.db.get_user_voices(user_id)

    async def delete_voice(self, voice_id: str) -> bool:
        """Delete a cloned voice from ElevenLabs.

        Args:
            voice_id: ElevenLabs voice ID

        Returns:
            True if deletion was successful
        """
        try:
            await self.client.voices.delete(voice_id)
            logger.info(f"Deleted voice: {voice_id}")
            return True
        except Exception as e:
            logger.error(f"Error deleting voice: {e}")
            return False

    async def get_available_voices(self) -> list:
        """Get all available voices from ElevenLabs.

        Returns:
            List of available voices
        """
        try:
            response = await self.client.voices.get_all()
            return response.voices
        except Exception as e:
            logger.error(f"Error getting voices: {e}")
            return []
