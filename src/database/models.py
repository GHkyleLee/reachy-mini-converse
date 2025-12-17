"""
SQLAlchemy 데이터베이스 모델 정의

PostgreSQL + pgvector를 사용한 데이터 모델입니다.

테이블 구조:
- users: 사용자 정보
- face_embeddings: 얼굴 임베딩 벡터 (pgvector)
- conversations: 대화 기록
- cloned_voices: ElevenLabs 복제 음성
"""

import uuid
from datetime import datetime
from typing import List, Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import String, Text, ForeignKey, DateTime, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """모든 모델의 기본 클래스"""
    pass


class User(Base):
    """
    사용자 모델

    얼굴 인식으로 등록된 사용자 정보를 저장합니다.

    Attributes:
        id: 고유 식별자 (UUID)
        name: 사용자 이름
        created_at: 등록 시간
        last_seen_at: 마지막 인식 시간
    """

    __tablename__ = "users"

    # 기본 키: UUID 자동 생성
    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    # 사용자 이름 (필수)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    # 생성 시간 (자동 설정)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    # 마지막 인식 시간 (자동 업데이트)
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    # === 관계 설정 ===
    # 사용자 삭제 시 연관 데이터도 함께 삭제 (cascade)
    face_embeddings: Mapped[List["FaceEmbedding"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    conversations: Mapped[List["Conversation"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    cloned_voices: Mapped[List["ClonedVoice"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class FaceEmbedding(Base):
    """
    얼굴 임베딩 모델

    사용자의 얼굴 특징을 128차원 벡터로 저장합니다.
    pgvector를 사용하여 유사도 검색을 수행합니다.

    Attributes:
        id: 고유 식별자 (UUID)
        user_id: 소유 사용자 ID (외래 키)
        embedding: 128차원 얼굴 임베딩 벡터
        created_at: 저장 시간
    """

    __tablename__ = "face_embeddings"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    # 사용자 외래 키 (삭제 시 같이 삭제)
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    # 128차원 얼굴 임베딩 벡터 (pgvector)
    embedding = mapped_column(Vector(128), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    # 사용자와의 관계
    user: Mapped["User"] = relationship(back_populates="face_embeddings")


class Conversation(Base):
    """
    대화 기록 모델

    사용자와 로봇 간의 대화 내용을 저장합니다.

    Attributes:
        id: 고유 식별자 (UUID)
        user_id: 사용자 ID (선택사항, 익명 대화 가능)
        role: 역할 ("user" 또는 "assistant")
        content: 대화 내용
        emotion: 감정 상태 (선택사항)
        created_at: 대화 시간
    """

    __tablename__ = "conversations"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    # 사용자 외래 키 (선택사항, 삭제 시 NULL로 설정)
    user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    # 역할: "user" 또는 "assistant"
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    # 대화 내용
    content: Mapped[str] = mapped_column(Text, nullable=False)
    # 감정 상태 (선택사항)
    emotion: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    # 사용자와의 관계 (선택적)
    user: Mapped[Optional["User"]] = relationship(back_populates="conversations")


class ClonedVoice(Base):
    """
    복제 음성 모델

    ElevenLabs에서 생성한 사용자별 복제 음성을 저장합니다.

    Attributes:
        id: 고유 식별자 (UUID)
        user_id: 소유 사용자 ID (외래 키)
        voice_id: ElevenLabs 음성 ID
        name: 음성 이름
        created_at: 생성 시간
    """

    __tablename__ = "cloned_voices"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    # 사용자 외래 키 (삭제 시 같이 삭제)
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    # ElevenLabs 음성 ID
    voice_id: Mapped[str] = mapped_column(String(255), nullable=False)
    # 음성 이름 (사용자 지정)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    # 사용자와의 관계
    user: Mapped["User"] = relationship(back_populates="cloned_voices")
