"""
얼굴 메모리 관리 모듈

얼굴 인식 결과를 데이터베이스에 저장하고 검색하는 기능을 제공합니다.
새로운 얼굴 등록, 기존 사용자 인식, 추가 얼굴 샘플 수집 등을 담당합니다.

주요 기능:
- 얼굴 인식 및 자동 등록 (identify_or_register)
- 기존 사용자 인식 (identify)
- 추가 얼굴 샘플 수집 (add_face_sample)
- 얼굴 감지 여부 확인 (detect_face)
"""

import asyncio
import logging
import uuid
from typing import Optional, Tuple
from dataclasses import dataclass

import numpy as np

from .recognition import FaceRecognizer
from ..database import DatabaseRepository, User

logger = logging.getLogger(__name__)


@dataclass
class RecognizedPerson:
    """
    인식된 사용자 정보

    Attributes:
        user: 사용자 DB 객체
        similarity: 유사도 점수 (0~1)
        is_new: 새로 등록된 사용자인지 여부
    """
    user: User
    similarity: float
    is_new: bool = False


class FaceMemoryManager:
    """
    얼굴 메모리 관리자

    얼굴 인식기와 데이터베이스를 연동하여 사용자를 식별하고 관리합니다.
    asyncpg 동시 접근 방지를 위한 비동기 락을 사용합니다.
    """

    def __init__(self, db_repository: DatabaseRepository, threshold: float = 0.6):
        """
        얼굴 메모리 관리자 초기화

        Args:
            db_repository: 데이터베이스 레포지토리
            threshold: 유사도 임계값 (기본값 0.6, 이상이면 동일 인물로 판단)
        """
        self.db = db_repository
        self.threshold = threshold
        self.recognizer = FaceRecognizer()
        # asyncpg 동시 접근 방지 락 (process_frame과 register_face 충돌 방지)
        self._db_lock = asyncio.Lock()

    async def identify_or_register(
        self, image: np.ndarray, name: Optional[str] = None
    ) -> Optional[RecognizedPerson]:
        """
        이미지에서 사용자 식별 또는 새 사용자 등록

        1. 얼굴 임베딩 추출
        2. 데이터베이스에서 유사한 얼굴 검색
        3. 임계값 이상이면 기존 사용자로 인식
        4. 임계값 미만이고 이름이 제공되면 새 사용자 등록

        Args:
            image: RGB 이미지 (numpy 배열)
            name: 새 사용자 등록시 이름 (선택사항)

        Returns:
            RecognizedPerson: 인식된 사용자 정보, 얼굴 미감지시 None
        """
        # 얼굴 임베딩 추출 (CPU 작업, 락 불필요)
        embedding = self.recognizer.get_face_embedding(image)
        if embedding is None:
            logger.debug("이미지에서 얼굴을 감지하지 못함")
            return None

        # DB 작업에 대해 락 적용 (asyncpg 동시 접근 방지)
        async with self._db_lock:
            # 유사한 얼굴 검색
            result = await self.db.find_similar_face(embedding, self.threshold)

            if result:
                # 기존 사용자 인식됨
                user, similarity = result
                await self.db.update_user_last_seen(user.id)
                logger.info(f"사용자 인식: {user.name} (유사도: {similarity:.2f})")
                return RecognizedPerson(user=user, similarity=similarity, is_new=False)

            # 매칭 실패 - 이름이 제공되면 새 사용자 등록
            if name:
                user = await self.register_new_face(embedding, name)
                return RecognizedPerson(user=user, similarity=1.0, is_new=True)

        logger.debug("알 수 없는 얼굴, 등록용 이름이 제공되지 않음")
        return None

    async def register_new_face(self, embedding: np.ndarray, name: str) -> User:
        """
        새 얼굴 데이터베이스에 등록

        Args:
            embedding: 얼굴 임베딩 벡터
            name: 사용자 이름

        Returns:
            User: 생성된 사용자 객체
        """
        # 사용자 생성
        user = await self.db.create_user(name)

        # 얼굴 임베딩 저장
        await self.db.add_face_embedding(user.id, embedding)

        logger.info(f"새 사용자 등록: {name} (ID: {user.id})")
        return user

    async def add_face_sample(
        self, user_id: uuid.UUID, image: np.ndarray
    ) -> bool:
        """
        기존 사용자에게 추가 얼굴 샘플 저장

        다양한 각도/조명의 얼굴을 추가로 등록하여 인식 정확도를 높입니다.

        Args:
            user_id: 사용자 UUID
            image: RGB 이미지 (numpy 배열)

        Returns:
            성공 여부
        """
        embedding = self.recognizer.get_face_embedding(image)
        if embedding is None:
            return False

        await self.db.add_face_embedding(user_id, embedding)
        logger.info(f"사용자 {user_id}에 얼굴 샘플 추가됨")
        return True

    async def identify(self, image: np.ndarray) -> Optional[Tuple[User, float]]:
        """
        이미지에서 사용자 식별 (등록 없음)

        새 사용자 등록 없이 기존 사용자만 검색합니다.

        Args:
            image: RGB 이미지 (numpy 배열)

        Returns:
            Tuple[User, float]: (사용자, 유사도) 또는 None
        """
        # 얼굴 임베딩 추출 (CPU 작업, 락 불필요)
        embedding = self.recognizer.get_face_embedding(image)
        if embedding is None:
            return None

        # DB 작업에 대해 락 적용
        async with self._db_lock:
            result = await self.db.find_similar_face(embedding, self.threshold)
            if result:
                user, similarity = result
                await self.db.update_user_last_seen(user.id)
                return user, similarity

        return None

    def detect_face(self, image: np.ndarray) -> bool:
        """
        이미지에서 얼굴 감지 여부 확인

        Args:
            image: RGB 이미지 (numpy 배열)

        Returns:
            얼굴이 감지되면 True
        """
        locations = self.recognizer.detect_faces(image)
        return len(locations) > 0
