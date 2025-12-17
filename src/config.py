"""
애플리케이션 설정 모듈

환경 변수에서 설정값을 로드하여 관리합니다.
Pydantic Settings를 사용하여 타입 검증 및 기본값을 제공합니다.

환경 변수는 .env 파일 또는 시스템 환경 변수에서 로드됩니다.
"""

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """
    애플리케이션 설정 클래스

    환경 변수에서 자동으로 설정값을 로드합니다.
    각 필드의 alias는 환경 변수 이름과 매핑됩니다.
    """

    # === OpenAI API 설정 ===
    openai_api_key: str = Field(..., alias="OPENAI_API_KEY")

    # === ElevenLabs TTS API 설정 ===
    elevenlabs_api_key: str = Field(..., alias="ELEVENLABS_API_KEY")

    # === 데이터베이스 설정 ===
    # PostgreSQL + asyncpg 드라이버 사용, pgvector 확장 필요
    database_url: str = Field(
        "postgresql+asyncpg://postgres:postgres@localhost:5432/reachy_mini",
        alias="DATABASE_URL",
    )

    # === 앱 기본 설정 ===
    debug: bool = Field(False, alias="DEBUG")
    # 시뮬레이션 모드: True면 MuJoCo 시뮬레이터 사용, False면 실제 로봇 연결
    simulation_mode: bool = Field(True, alias="SIMULATION_MODE")

    # === 얼굴 인식 설정 ===
    # 유사도 임계값: 0.6 이상이면 동일 인물로 판단
    face_recognition_threshold: float = Field(0.6, alias="FACE_RECOGNITION_THRESHOLD")

    # === ElevenLabs 음성 설정 ===
    # 기본 음성 ID (Rachel 목소리)
    default_voice_id: str = Field("21m00Tcm4TlvDq8ikWAM", alias="DEFAULT_VOICE_ID")
    # 음성 안정성 (0-1): 높을수록 일관된 톤
    voice_stability: float = Field(0.5, alias="VOICE_STABILITY")
    # 음성 유사도 부스트 (0-1): 높을수록 원본 음성에 가깝게
    voice_similarity_boost: float = Field(0.75, alias="VOICE_SIMILARITY_BOOST")

    class Config:
        """Pydantic 설정"""
        env_file = ".env"           # 환경 변수 파일 경로
        env_file_encoding = "utf-8"  # 파일 인코딩
        extra = "ignore"             # 정의되지 않은 환경 변수 무시


def get_settings() -> Settings:
    """
    애플리케이션 설정 인스턴스 반환

    Returns:
        Settings: 환경 변수에서 로드된 설정 객체
    """
    return Settings()
