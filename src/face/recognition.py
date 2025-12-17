"""
얼굴 인식 모듈

OpenCV 기반 얼굴 감지 및 임베딩 생성 모듈입니다.
Python 3.14+ 환경에서 dlib/tensorflow 없이도 동작합니다.

주요 기능:
- OpenCV Haar Cascade를 이용한 얼굴 감지
- 히스토그램 기반 128차원 얼굴 임베딩 생성
- 코사인 유사도를 이용한 얼굴 비교

Note:
    딥러닝 모델 없이 동작하므로 정확도가 다소 낮을 수 있습니다.
    실제 사용에서는 조명과 각도에 유의하세요.
"""

import logging
from typing import Optional, List, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


class FaceRecognizer:
    """
    얼굴 인식기

    OpenCV를 사용한 얼굴 감지와 기본 임베딩 생성을 담당합니다.
    dlib/tensorflow 없이도 동작하는 경량 구현입니다.
    """

    def __init__(self):
        """얼굴 인식기 초기화"""
        self._cv2 = None
        self._load_opencv()

    def _load_opencv(self):
        """
        OpenCV 얼굴 감지기 로드

        Haar Cascade 분류기를 사용하여 얼굴을 감지합니다.
        """
        try:
            import cv2
            self._cv2 = cv2
            # Haar Cascade 분류기 로드 (정면 얼굴 감지용)
            self._face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            logger.info("OpenCV 얼굴 감지기 초기화 완료")
        except Exception as e:
            logger.warning(f"OpenCV 사용 불가: {e}")

    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        이미지에서 얼굴 감지

        Args:
            image: RGB 이미지 (numpy 배열)

        Returns:
            얼굴 위치 리스트 [(top, right, bottom, left), ...]
        """
        if self._cv2 is None:
            return []

        try:
            # 그레이스케일 변환 (감지 성능 향상)
            gray = self._cv2.cvtColor(image, self._cv2.COLOR_RGB2GRAY)

            # 얼굴 감지 실행
            faces = self._face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,    # 이미지 축소 비율
                minNeighbors=5,     # 최소 이웃 수 (높을수록 정확)
                minSize=(30, 30),   # 최소 얼굴 크기
            )

            # (x, y, w, h) -> (top, right, bottom, left) 형식으로 변환
            locations = []
            for (x, y, w, h) in faces:
                locations.append((y, x + w, y + h, x))

            return locations
        except Exception as e:
            logger.error(f"얼굴 감지 오류: {e}")
            return []

    def get_face_embedding(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        이미지에서 얼굴 임베딩 추출

        딥러닝 모델 없이 히스토그램 및 통계 기반 특징을 추출합니다.
        첫 번째로 감지된 얼굴만 처리합니다.

        Args:
            image: RGB 이미지 (numpy 배열)

        Returns:
            128차원 임베딩 벡터, 얼굴 미감지시 None
        """
        try:
            locations = self.detect_faces(image)
            if not locations:
                logger.debug("이미지에서 얼굴을 찾을 수 없음")
                return None

            # 첫 번째 얼굴 영역 추출
            top, right, bottom, left = locations[0]
            face_region = image[top:bottom, left:right]

            # 기본 임베딩 계산
            embedding = self._compute_basic_embedding(face_region)
            return embedding

        except Exception as e:
            logger.error(f"얼굴 임베딩 추출 오류: {e}")
            return None

    def _compute_basic_embedding(self, face_region: np.ndarray) -> np.ndarray:
        """
        얼굴 영역에서 기본 임베딩 계산

        히스토그램, 통계, 영역별 특징을 결합하여 128차원 벡터를 생성합니다.

        Args:
            face_region: 얼굴 영역 이미지

        Returns:
            128차원 특징 벡터
        """
        try:
            # 표준 크기로 리사이즈 (64x64)
            if self._cv2:
                face_resized = self._cv2.resize(face_region, (64, 64))
            else:
                # PIL 대체 사용
                pil_img = Image.fromarray(face_region)
                pil_img = pil_img.resize((64, 64))
                face_resized = np.array(pil_img)

            features = []

            # === 색상 히스토그램 특징 (3채널 x 32빈 = 96개) ===
            for channel in range(3):
                hist, _ = np.histogram(face_resized[:, :, channel], bins=32, range=(0, 256))
                hist = hist.astype(float) / (hist.sum() + 1e-7)  # 정규화
                features.extend(hist)

            # === 채널별 통계 특징 (3채널 x 4개 = 12개) ===
            for channel in range(3):
                channel_data = face_resized[:, :, channel].flatten()
                features.extend([
                    np.mean(channel_data) / 255.0,              # 평균
                    np.std(channel_data) / 128.0,               # 표준편차
                    np.median(channel_data) / 255.0,            # 중앙값
                    (np.max(channel_data) - np.min(channel_data)) / 255.0,  # 범위
                ])

            # === 영역별 특징 (5영역 x 4개 = 20개, 총 128차원 맞춤) ===
            h, w = face_resized.shape[:2]
            regions = [
                face_resized[:h//2, :w//2],                # 좌상단
                face_resized[:h//2, w//2:],                # 우상단
                face_resized[h//2:, :w//2],                # 좌하단
                face_resized[h//2:, w//2:],                # 우하단
                face_resized[h//4:3*h//4, w//4:3*w//4],    # 중앙
            ]
            for region in regions:
                features.extend([
                    np.mean(region) / 255.0,                           # 영역 평균
                    np.std(region) / 128.0,                            # 영역 표준편차
                    np.median(region) / 255.0,                         # 영역 중앙값
                    np.mean(np.abs(np.diff(region.flatten()))) / 128.0,  # 변화량
                ])

            # 정확히 128차원으로 맞춤
            embedding = np.array(features[:128])
            if len(embedding) < 128:
                embedding = np.pad(embedding, (0, 128 - len(embedding)))

            return embedding

        except Exception as e:
            logger.error(f"기본 임베딩 계산 오류: {e}")
            return np.zeros(128)

    def get_all_face_embeddings(
        self, image: np.ndarray
    ) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
        """
        이미지에서 모든 얼굴의 임베딩 추출

        Args:
            image: RGB 이미지 (numpy 배열)

        Returns:
            [(임베딩, 위치), ...] 형태의 리스트
        """
        try:
            locations = self.detect_faces(image)
            results = []

            for loc in locations:
                top, right, bottom, left = loc
                face_region = image[top:bottom, left:right]
                embedding = self._compute_basic_embedding(face_region)
                results.append((embedding, loc))

            return results

        except Exception as e:
            logger.error(f"모든 얼굴 임베딩 추출 오류: {e}")
            return []

    def compare_faces(
        self, known_embedding: np.ndarray, unknown_embedding: np.ndarray
    ) -> float:
        """
        두 얼굴 임베딩 비교 (코사인 유사도)

        Args:
            known_embedding: 알려진 얼굴 임베딩
            unknown_embedding: 비교할 얼굴 임베딩

        Returns:
            유사도 점수 (0~1, 높을수록 유사)
        """
        # 코사인 유사도 계산
        dot_product = np.dot(known_embedding, unknown_embedding)
        norm_a = np.linalg.norm(known_embedding)
        norm_b = np.linalg.norm(unknown_embedding)

        if norm_a == 0 or norm_b == 0:
            return 0.0

        cosine_similarity = dot_product / (norm_a * norm_b)
        # [-1, 1] -> [0, 1] 범위로 변환
        similarity = (cosine_similarity + 1) / 2
        return float(similarity)

    @staticmethod
    def load_image(image_path: str) -> Optional[np.ndarray]:
        """
        파일에서 이미지 로드

        Args:
            image_path: 이미지 파일 경로

        Returns:
            RGB 이미지 (numpy 배열), 실패시 None
        """
        try:
            image = Image.open(image_path)
            if image.mode != "RGB":
                image = image.convert("RGB")
            return np.array(image)
        except Exception as e:
            logger.error(f"이미지 로드 오류: {e}")
            return None

    @staticmethod
    def pil_to_numpy(pil_image: Image.Image) -> np.ndarray:
        """
        PIL 이미지를 numpy 배열로 변환

        Args:
            pil_image: PIL Image 객체

        Returns:
            RGB numpy 배열
        """
        if pil_image.mode != "RGB":
            pil_image = pil_image.convert("RGB")
        return np.array(pil_image)

    @staticmethod
    def numpy_to_pil(np_image: np.ndarray) -> Image.Image:
        """
        numpy 배열을 PIL 이미지로 변환

        Args:
            np_image: numpy 배열 (RGB)

        Returns:
            PIL Image 객체
        """
        return Image.fromarray(np_image)
