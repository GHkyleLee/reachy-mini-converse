"""
ElevenLabs TTS (Text-to-Speech) 모듈

ElevenLabs API를 사용한 감정 기반 음성 합성 모듈입니다.
다양한 감정 상태에 따라 목소리의 톤, 속도, 표현력을 조절합니다.

주요 기능:
- 감정 기반 음성 합성 (happy, sad, excited 등)
- 음성 스트리밍 지원
- 다국어 지원 (한국어 포함)
- 추천 음성 목록 제공
"""

import logging
from typing import Optional, AsyncIterator, List
from dataclasses import dataclass

from elevenlabs.client import AsyncElevenLabs
from elevenlabs import VoiceSettings

logger = logging.getLogger(__name__)


@dataclass
class VoiceInfo:
    """
    음성 정보

    Attributes:
        voice_id: ElevenLabs 음성 ID
        name: 음성 이름
        description: 음성 설명
        category: 카테고리 ("premade", "cloned", "custom")
        language: 지원 언어
        preview_url: 미리듣기 URL (선택사항)
    """
    voice_id: str
    name: str
    description: str
    category: str
    language: str
    preview_url: Optional[str] = None


# === 추천 음성 목록 (한국어/다국어 지원, 감정 표현 우수) ===
RECOMMENDED_VOICES = [
    VoiceInfo(
        voice_id="EXAVITQu4vr4xnSDxMaL",
        name="Sarah",
        description="부드럽고 친근한 여성 목소리, 감정 표현이 풍부함",
        category="premade",
        language="multilingual"
    ),
    VoiceInfo(
        voice_id="FGY2WhTYpPnrIDTdsKH5",
        name="Laura",
        description="따뜻하고 전문적인 여성 목소리",
        category="premade",
        language="multilingual"
    ),
    VoiceInfo(
        voice_id="TX3LPaxmHKxFdv7VOQHJ",
        name="Liam",
        description="활기차고 친근한 남성 목소리",
        category="premade",
        language="multilingual"
    ),
    VoiceInfo(
        voice_id="pFZP5JQG7iQjIQuC4Bku",
        name="Lily",
        description="밝고 생기 있는 여성 목소리, 감탄사 표현 우수",
        category="premade",
        language="multilingual"
    ),
    VoiceInfo(
        voice_id="XB0fDUnXU5powFXDhCwa",
        name="Charlotte",
        description="우아하고 감성적인 여성 목소리",
        category="premade",
        language="multilingual"
    ),
    VoiceInfo(
        voice_id="cgSgspJ2msm6clMCkdW9",
        name="Jessica",
        description="자연스럽고 표현력 좋은 여성 목소리",
        category="premade",
        language="multilingual"
    ),
    VoiceInfo(
        voice_id="iP95p4xoKVk53GoZ742B",
        name="Chris",
        description="따뜻하고 신뢰감 있는 남성 목소리",
        category="premade",
        language="multilingual"
    ),
    VoiceInfo(
        voice_id="onwK4e9ZLuTAKqWW03F9",
        name="Daniel",
        description="깊고 차분한 남성 목소리",
        category="premade",
        language="multilingual"
    ),
    VoiceInfo(
        voice_id="21m00Tcm4TlvDq8ikWAM",
        name="Rachel",
        description="클래식한 여성 목소리 (기본값)",
        category="premade",
        language="multilingual"
    ),
]


@dataclass
class EmotionalVoiceSettings:
    """
    감정별 음성 설정

    Attributes:
        stability: 음성 안정성 (0-1, 낮을수록 표현력 증가)
        similarity_boost: 원본 음성 유사도 (0-1)
        style: 표현력/스타일 (0-1, 높을수록 감정 표현 강화)
        speed: 말하기 속도 (0.5-2.0)
        description: 설정 설명
    """
    stability: float
    similarity_boost: float
    style: float
    speed: float
    description: str


# === 감정별 음성 설정 프리셋 ===
# 속도를 전반적으로 낮추고(0.85~0.95), style을 높여 감정 표현을 풍부하게
EMOTION_VOICE_PRESETS = {
    "happy": EmotionalVoiceSettings(
        stability=0.3,
        similarity_boost=0.75,
        style=0.85,     # 높은 표현력
        speed=0.92,     # 약간 느리게
        description="밝고 활기찬 톤"
    ),
    "excited": EmotionalVoiceSettings(
        stability=0.25,
        similarity_boost=0.8,
        style=0.95,     # 매우 높은 표현력
        speed=0.95,     # 신남은 약간 빠르게
        description="신나고 열정적인 톤"
    ),
    "sad": EmotionalVoiceSettings(
        stability=0.65,
        similarity_boost=0.5,
        style=0.6,      # 슬픔도 표현력 필요
        speed=0.8,      # 느리게
        description="차분하고 슬픈 톤"
    ),
    "angry": EmotionalVoiceSettings(
        stability=0.25,
        similarity_boost=0.85,
        style=0.8,      # 강한 표현력
        speed=0.88,     # 느리지만 강렬하게
        description="강렬하고 단호한 톤"
    ),
    "surprised": EmotionalVoiceSettings(
        stability=0.25,
        similarity_boost=0.7,
        style=0.9,      # 높은 표현력
        speed=0.9,      # 놀람은 살짝 빠르게
        description="놀란 듯한 톤"
    ),
    "fearful": EmotionalVoiceSettings(
        stability=0.45,
        similarity_boost=0.6,
        style=0.7,
        speed=0.9,
        description="불안한 톤"
    ),
    "curious": EmotionalVoiceSettings(
        stability=0.4,
        similarity_boost=0.7,
        style=0.75,     # 호기심 어린 표현
        speed=0.88,
        description="호기심 어린 톤"
    ),
    "loving": EmotionalVoiceSettings(
        stability=0.55,
        similarity_boost=0.7,
        style=0.8,      # 따뜻한 표현
        speed=0.82,     # 천천히 다정하게
        description="다정하고 따뜻한 톤"
    ),
    "playful": EmotionalVoiceSettings(
        stability=0.3,
        similarity_boost=0.75,
        style=0.9,      # 장난스러운 표현
        speed=0.9,
        description="장난스럽고 재미있는 톤"
    ),
    "neutral": EmotionalVoiceSettings(
        stability=0.5,
        similarity_boost=0.75,
        style=0.5,      # 적당한 표현력
        speed=0.88,     # 기본도 약간 느리게
        description="평온하고 중립적인 톤"
    ),
}


class TextToSpeech:
    """
    ElevenLabs TTS 클라이언트

    감정 기반 음성 합성을 제공합니다.
    다양한 감정에 따라 음성의 톤, 속도, 표현력을 자동 조절합니다.
    """

    def __init__(
        self,
        api_key: str,
        default_voice_id: str = "21m00Tcm4TlvDq8ikWAM",
        stability: float = 0.5,
        similarity_boost: float = 0.75,
    ):
        """
        TTS 클라이언트 초기화

        Args:
            api_key: ElevenLabs API 키
            default_voice_id: 기본 음성 ID (Rachel)
            stability: 기본 음성 안정성
            similarity_boost: 기본 유사도 부스트
        """
        self.client = AsyncElevenLabs(api_key=api_key)
        self.default_voice_id = default_voice_id
        self.stability = stability
        self.similarity_boost = similarity_boost
        self.current_emotion = "neutral"

    def set_emotion(self, emotion: str):
        """
        현재 TTS 감정 설정

        Args:
            emotion: 감정 이름 (happy, sad, angry 등)
        """
        self.current_emotion = emotion.lower()
        logger.info(f"TTS 감정 설정: {emotion}")

    def get_emotion_settings(self, emotion: Optional[str] = None) -> EmotionalVoiceSettings:
        """
        감정에 대한 음성 설정 반환

        Args:
            emotion: 감정 이름 (미지정시 현재 감정 사용)

        Returns:
            EmotionalVoiceSettings: 감정별 음성 설정
        """
        emotion = emotion or self.current_emotion
        return EMOTION_VOICE_PRESETS.get(emotion.lower(), EMOTION_VOICE_PRESETS["neutral"])

    async def synthesize(
        self,
        text: str,
        voice_id: Optional[str] = None,
        model_id: str = "eleven_multilingual_v2",
        emotion: Optional[str] = None,
    ) -> bytes:
        """
        텍스트를 음성으로 변환

        Args:
            text: 변환할 텍스트
            voice_id: 음성 ID (미지정시 기본값 사용)
            model_id: 모델 ID (다국어 v2 권장)
            emotion: 감정 (미지정시 현재 감정 사용)

        Returns:
            오디오 바이트 (MP3 형식)
        """
        try:
            voice_id = voice_id or self.default_voice_id

            # 감정 기반 음성 설정 적용
            emotion_settings = self.get_emotion_settings(emotion)
            logger.info(f"음성 합성 (감정: {emotion or self.current_emotion}, {emotion_settings.description})")

            # ElevenLabs API 호출 (비동기 스트림)
            audio_generator = self.client.text_to_speech.convert(
                text=text,
                voice_id=voice_id,
                model_id=model_id,
                voice_settings=VoiceSettings(
                    stability=emotion_settings.stability,
                    similarity_boost=emotion_settings.similarity_boost,
                    style=emotion_settings.style,
                    use_speaker_boost=True,
                ),
            )

            # 오디오 청크 수집
            audio_bytes = b""
            async for chunk in audio_generator:
                audio_bytes += chunk

            return audio_bytes

        except Exception as e:
            logger.error(f"음성 합성 오류: {e}")
            return b""

    async def synthesize_stream(
        self,
        text: str,
        voice_id: Optional[str] = None,
        model_id: str = "eleven_multilingual_v2",
        emotion: Optional[str] = None,
    ) -> AsyncIterator[bytes]:
        """
        텍스트를 음성으로 스트리밍 변환

        실시간 재생에 적합한 청크 단위 스트리밍을 제공합니다.

        Args:
            text: 변환할 텍스트
            voice_id: 음성 ID (미지정시 기본값 사용)
            model_id: 모델 ID
            emotion: 감정 (미지정시 현재 감정 사용)

        Yields:
            오디오 청크 (MP3 형식)
        """
        try:
            voice_id = voice_id or self.default_voice_id

            # 감정 기반 음성 설정 적용
            emotion_settings = self.get_emotion_settings(emotion)
            logger.info(f"음성 스트리밍 (감정: {emotion or self.current_emotion}, {emotion_settings.description})")

            # ElevenLabs API 스트리밍 호출
            audio_stream = self.client.text_to_speech.convert(
                text=text,
                voice_id=voice_id,
                model_id=model_id,
                voice_settings=VoiceSettings(
                    stability=emotion_settings.stability,
                    similarity_boost=emotion_settings.similarity_boost,
                    style=emotion_settings.style,
                    use_speaker_boost=True,
                ),
            )

            async for chunk in audio_stream:
                yield chunk

        except Exception as e:
            logger.error(f"음성 스트리밍 오류: {e}")

    def set_voice(self, voice_id: str):
        """
        현재 음성 변경

        Args:
            voice_id: ElevenLabs 음성 ID
        """
        self.default_voice_id = voice_id
        logger.info(f"음성 변경: {voice_id}")

    def get_recommended_voices(self) -> List[VoiceInfo]:
        """
        추천 음성 목록 반환

        Returns:
            VoiceInfo 객체 리스트
        """
        return RECOMMENDED_VOICES

    async def get_available_voices(self) -> list:
        """
        API에서 사용 가능한 음성 목록 조회

        Returns:
            음성 객체 리스트
        """
        try:
            response = await self.client.voices.get_all()
            return response.voices
        except Exception as e:
            logger.error(f"음성 목록 조회 오류: {e}")
            return []

    async def get_all_voices_with_recommended(self) -> List[VoiceInfo]:
        """
        추천 음성 + API 음성 전체 목록 반환

        Returns:
            VoiceInfo 객체 리스트 (추천 음성 우선)
        """
        voices = list(RECOMMENDED_VOICES)

        try:
            api_voices = await self.get_available_voices()
            # 추천 목록에 없는 API 음성 추가
            recommended_ids = {v.voice_id for v in RECOMMENDED_VOICES}
            for voice in api_voices:
                if voice.voice_id not in recommended_ids:
                    voices.append(VoiceInfo(
                        voice_id=voice.voice_id,
                        name=voice.name,
                        description=getattr(voice, 'description', '') or "사용자 정의 목소리",
                        category=getattr(voice, 'category', 'custom') or "custom",
                        language="multilingual",
                        preview_url=getattr(voice, 'preview_url', None)
                    ))
        except Exception as e:
            logger.error(f"API 음성 목록 조회 오류: {e}")

        return voices

    async def preview_voice(self, voice_id: str, text: str = "안녕하세요! 저는 Reachy Mini 로봇이에요. 만나서 반가워요!") -> bytes:
        """
        음성 미리듣기 생성

        Args:
            voice_id: 미리들을 음성 ID
            text: 샘플 텍스트

        Returns:
            오디오 바이트
        """
        return await self.synthesize(text, voice_id=voice_id, emotion="happy")

    def adjust_for_emotion(
        self,
        emotion: str,
    ) -> tuple[float, float]:
        """
        감정에 따른 음성 설정 조절 (레거시 호환용)

        Args:
            emotion: 감정 문자열

        Returns:
            (stability, similarity_boost) 튜플
        """
        emotion_settings = {
            "happy": (0.4, 0.8),
            "sad": (0.7, 0.6),
            "angry": (0.3, 0.9),
            "surprised": (0.3, 0.7),
            "fearful": (0.5, 0.6),
            "disgusted": (0.6, 0.7),
            "neutral": (0.5, 0.75),
        }
        return emotion_settings.get(emotion, (self.stability, self.similarity_boost))
