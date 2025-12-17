"""
데이터베이스 레포지토리 모듈

PostgreSQL 데이터베이스에 대한 CRUD 작업을 수행합니다.
SQLAlchemy 비동기 엔진을 사용하여 비동기 DB 작업을 지원합니다.

주요 기능:
- 사용자(User) 관리: 생성, 조회, 마지막 접속 시간 업데이트
- 얼굴 임베딩(FaceEmbedding): pgvector를 이용한 유사도 검색
- 대화 기록(Conversation): 채팅 히스토리 저장 및 조회
- 복제 음성(ClonedVoice): ElevenLabs 음성 클론 관리
"""

import uuid
from datetime import datetime
from typing import List, Optional, Tuple
from contextlib import asynccontextmanager

import numpy as np
from sqlalchemy import select, text, update
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker

from .models import Base, User, FaceEmbedding, Conversation, ClonedVoice


class DatabaseRepository:
    """
    데이터베이스 레포지토리

    모든 DB 작업을 캡슐화하여 다른 모듈에서 쉽게 사용할 수 있도록 합니다.
    """

    def __init__(self, database_url: str):
        """
        레포지토리 초기화

        Args:
            database_url: PostgreSQL 연결 URL (asyncpg 드라이버 사용)
        """
        # 비동기 DB 엔진 생성 (echo=False: SQL 로그 비활성화)
        self.engine = create_async_engine(database_url, echo=False)
        # 비동기 세션 팩토리 생성
        self.async_session = async_sessionmaker(
            self.engine, class_=AsyncSession, expire_on_commit=False
        )

    async def init_db(self):
        """
        데이터베이스 테이블 초기화

        모든 모델에 정의된 테이블을 생성합니다.
        이미 존재하는 테이블은 건너뜁니다.
        """
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    @asynccontextmanager
    async def session(self):
        """
        데이터베이스 세션 컨텍스트 매니저

        자동으로 커밋/롤백을 처리합니다.

        Yields:
            AsyncSession: 비동기 DB 세션
        """
        async with self.async_session() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    # ==================== 사용자 관련 작업 ====================

    async def create_user(self, name: str) -> User:
        """
        새 사용자 생성

        Args:
            name: 사용자 이름

        Returns:
            User: 생성된 사용자 객체
        """
        async with self.session() as session:
            user = User(name=name)
            session.add(user)
            await session.flush()
            await session.refresh(user)
            return user

    async def get_user(self, user_id: uuid.UUID) -> Optional[User]:
        """
        사용자 조회

        Args:
            user_id: 사용자 UUID

        Returns:
            User: 사용자 객체, 없으면 None
        """
        async with self.session() as session:
            result = await session.execute(select(User).where(User.id == user_id))
            return result.scalar_one_or_none()

    async def update_user_last_seen(self, user_id: uuid.UUID) -> None:
        """
        사용자 마지막 접속 시간 업데이트

        Args:
            user_id: 사용자 UUID
        """
        async with self.session() as session:
            await session.execute(
                update(User)
                .where(User.id == user_id)
                .values(last_seen_at=datetime.utcnow())
            )

    # ==================== 얼굴 임베딩 관련 작업 ====================

    async def add_face_embedding(
        self, user_id: uuid.UUID, embedding: np.ndarray
    ) -> FaceEmbedding:
        """
        얼굴 임베딩 추가

        한 사용자에 여러 임베딩을 저장할 수 있어 다양한 각도/조명에서의
        얼굴 인식 정확도를 향상시킬 수 있습니다.

        Args:
            user_id: 사용자 UUID
            embedding: 128차원 얼굴 임베딩 벡터

        Returns:
            FaceEmbedding: 생성된 임베딩 객체
        """
        async with self.session() as session:
            face_embedding = FaceEmbedding(
                user_id=user_id, embedding=embedding.tolist()
            )
            session.add(face_embedding)
            await session.flush()
            await session.refresh(face_embedding)
            return face_embedding

    async def find_similar_face(
        self, embedding: np.ndarray, threshold: float = 0.6
    ) -> Optional[Tuple[User, float]]:
        """
        유사한 얼굴 검색 (pgvector 코사인 유사도)

        데이터베이스에서 가장 유사한 얼굴을 찾습니다.
        pgvector의 <=> 연산자 (코사인 거리)를 사용합니다.

        Args:
            embedding: 검색할 얼굴 임베딩 벡터
            threshold: 유사도 임계값 (기본값 0.6)

        Returns:
            Tuple[User, float]: (사용자, 유사도) 또는 None (임계값 미달시)
        """
        async with self.session() as session:
            # pgvector 코사인 유사도 검색
            # <=> 연산자는 코사인 거리를 반환하므로 1에서 빼서 유사도로 변환
            embedding_list = embedding.tolist()
            query = text("""
                SELECT u.id, u.name, u.created_at, u.last_seen_at,
                       1 - (f.embedding <=> :embedding::vector) as similarity
                FROM face_embeddings f
                JOIN users u ON f.user_id = u.id
                ORDER BY f.embedding <=> :embedding::vector
                LIMIT 1
            """)
            result = await session.execute(query, {"embedding": str(embedding_list)})
            row = result.fetchone()

            if row and row.similarity >= threshold:
                user = User(
                    id=row.id,
                    name=row.name,
                    created_at=row.created_at,
                    last_seen_at=row.last_seen_at,
                )
                return user, row.similarity
            return None

    # ==================== 대화 기록 관련 작업 ====================

    async def add_conversation(
        self,
        role: str,
        content: str,
        user_id: Optional[uuid.UUID] = None,
        emotion: Optional[str] = None,
    ) -> Conversation:
        """
        대화 기록 추가

        Args:
            role: 역할 ("user" 또는 "assistant")
            content: 대화 내용
            user_id: 사용자 UUID (선택사항)
            emotion: 감정 상태 (선택사항)

        Returns:
            Conversation: 생성된 대화 기록 객체
        """
        async with self.session() as session:
            conversation = Conversation(
                user_id=user_id, role=role, content=content, emotion=emotion
            )
            session.add(conversation)
            await session.flush()
            await session.refresh(conversation)
            return conversation

    async def get_recent_conversations(
        self, user_id: Optional[uuid.UUID] = None, limit: int = 10
    ) -> List[Conversation]:
        """
        최근 대화 기록 조회

        Args:
            user_id: 사용자 UUID로 필터링 (선택사항)
            limit: 반환할 최대 개수

        Returns:
            List[Conversation]: 대화 기록 리스트 (시간순 정렬)
        """
        async with self.session() as session:
            query = select(Conversation).order_by(Conversation.created_at.desc())
            if user_id:
                query = query.where(Conversation.user_id == user_id)
            query = query.limit(limit)
            result = await session.execute(query)
            # 시간순으로 정렬하여 반환 (오래된 것이 먼저)
            return list(reversed(result.scalars().all()))

    # ==================== 복제 음성 관련 작업 ====================

    async def add_cloned_voice(
        self, user_id: uuid.UUID, voice_id: str, name: str
    ) -> ClonedVoice:
        """
        복제 음성 추가

        ElevenLabs에서 생성한 복제 음성 정보를 저장합니다.

        Args:
            user_id: 사용자 UUID
            voice_id: ElevenLabs 음성 ID
            name: 음성 이름

        Returns:
            ClonedVoice: 생성된 복제 음성 객체
        """
        async with self.session() as session:
            cloned_voice = ClonedVoice(user_id=user_id, voice_id=voice_id, name=name)
            session.add(cloned_voice)
            await session.flush()
            await session.refresh(cloned_voice)
            return cloned_voice

    async def get_user_voices(self, user_id: uuid.UUID) -> List[ClonedVoice]:
        """
        사용자의 복제 음성 목록 조회

        Args:
            user_id: 사용자 UUID

        Returns:
            List[ClonedVoice]: 복제 음성 리스트
        """
        async with self.session() as session:
            result = await session.execute(
                select(ClonedVoice).where(ClonedVoice.user_id == user_id)
            )
            return list(result.scalars().all())

    async def get_voice_by_id(self, voice_id: str) -> Optional[ClonedVoice]:
        """
        음성 ID로 복제 음성 조회

        Args:
            voice_id: ElevenLabs 음성 ID

        Returns:
            ClonedVoice: 복제 음성 객체, 없으면 None
        """
        async with self.session() as session:
            result = await session.execute(
                select(ClonedVoice).where(ClonedVoice.voice_id == voice_id)
            )
            return result.scalar_one_or_none()


# ==================== 전역 레포지토리 인스턴스 ====================

# 싱글톤 패턴으로 레포지토리 인스턴스 관리
_repository: Optional[DatabaseRepository] = None


def get_repository(database_url: Optional[str] = None) -> DatabaseRepository:
    """
    데이터베이스 레포지토리 싱글톤 획득

    최초 호출 시 레포지토리를 생성하고, 이후에는 동일한 인스턴스를 반환합니다.

    Args:
        database_url: 데이터베이스 연결 URL (최초 호출 시 필요)

    Returns:
        DatabaseRepository: 레포지토리 인스턴스
    """
    global _repository
    if _repository is None:
        if database_url is None:
            from ..config import get_settings
            database_url = get_settings().database_url
        _repository = DatabaseRepository(database_url)
    return _repository
