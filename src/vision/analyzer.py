"""
GPT-4 Vision 분석 모듈

OpenAI GPT-4 Vision API를 사용하여 카메라 이미지를 분석합니다.
사용자 질문에 따라 장면을 설명하거나, 물체를 식별하거나,
텍스트를 읽을 수 있습니다.

주요 기능:
- 장면 분석 및 설명
- 사람 수 세기
- 텍스트 읽기 (OCR)
- 물체 식별
"""

import logging
import base64
from typing import Optional
from io import BytesIO

import numpy as np
from PIL import Image
from openai import AsyncOpenAI

logger = logging.getLogger(__name__)


class VisionAnalyzer:
    """
    GPT-4 Vision 분석기

    카메라 이미지를 분석하여 사용자 질문에 답변합니다.
    """

    # 비전 분석 트리거 키워드 목록
    VISION_TRIGGERS = [
        # 띄어쓰기 있는 버전
        "뭐가 보여", "뭐 보여", "뭐가 보이", "뭐 보이",
        "무엇이 보여", "무엇이 보이", "무엇을 보고",
        "지금 보이는", "눈앞에", "앞에 뭐",
        "이게 뭐", "이거 뭐", "이것이 뭐",
        "무슨 물건", "어떤 물건",
        "사람이 보여", "누가 보여", "누구야",
        "몇 명", "몇명",
        # 띄어쓰기 없는 버전
        "뭐가보여", "뭐보여", "뭐가보이", "뭐보이",
        "무엇이보여", "무엇이보이", "지금보이",
        "뭐야이게", "이게뭐야", "이거뭐야",
        # 영어
        "what do you see", "what can you see", "what's in front",
        "describe what", "tell me what you see",
        "look at", "보여줘", "봐봐", "봐 봐",
        "설명해", "묘사해",
        # 추가 패턴
        "보이니", "보여니", "보이냐", "보여냐",
        "뭐야", "뭔가", "뭘보",
    ]

    def __init__(self, openai_client: AsyncOpenAI, model: str = "gpt-4o"):
        """
        비전 분석기 초기화

        Args:
            openai_client: OpenAI 비동기 클라이언트
            model: 사용할 비전 모델 (기본값: gpt-4o)
        """
        self.client = openai_client
        self.model = model

    def is_vision_query(self, text: str) -> bool:
        """
        비전 분석이 필요한 쿼리인지 확인

        Args:
            text: 사용자 질문 텍스트

        Returns:
            비전 분석 필요 여부
        """
        text_lower = text.lower()
        return any(trigger in text_lower for trigger in self.VISION_TRIGGERS)

    def _encode_image(self, image: np.ndarray) -> str:
        """
        이미지를 Base64로 인코딩

        Args:
            image: BGR numpy 배열

        Returns:
            Base64 인코딩된 문자열
        """
        # BGR -> RGB 변환
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = image[:, :, ::-1]
        else:
            image_rgb = image

        # PIL 이미지로 변환
        pil_image = Image.fromarray(image_rgb)

        # 너무 크면 리사이즈 (토큰 절약)
        max_size = 1024
        if max(pil_image.size) > max_size:
            ratio = max_size / max(pil_image.size)
            new_size = (int(pil_image.size[0] * ratio), int(pil_image.size[1] * ratio))
            pil_image = pil_image.resize(new_size, Image.Resampling.LANCZOS)

        # Base64 인코딩
        buffer = BytesIO()
        pil_image.save(buffer, format="JPEG", quality=85)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    async def analyze(
        self,
        image: np.ndarray,
        query: str,
        context: Optional[str] = None,
    ) -> str:
        """
        GPT-4 Vision으로 이미지 분석

        Args:
            image: BGR numpy 배열 (카메라 프레임)
            query: 사용자 질문
            context: 대화 문맥 (선택사항)

        Returns:
            분석 응답 텍스트
        """
        try:
            base64_image = self._encode_image(image)

            # 시스템 프롬프트: 로봇의 눈으로서 친근하게 설명
            system_prompt = """당신은 Reachy Mini 로봇의 눈입니다. 카메라로 보이는 것을 친근하게 설명해주세요.

성격:
- 호기심 많고 관찰력이 좋아요
- 재미있고 친근하게 설명해요
- 때로는 유머러스한 코멘트도 해요

응답 스타일:
- 자연스럽고 대화체로 답변
- 너무 딱딱하지 않게
- 흥미로운 점을 발견하면 언급해주세요
- 한국어로 답변해주세요"""

            if context:
                system_prompt += f"\n\n현재 대화 상황: {context}"

            # GPT-4 Vision API 호출 메시지 구성
            messages = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": query},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}",
                                "detail": "low",  # 토큰 절약을 위해 low detail 사용
                            },
                        },
                    ],
                },
            ]

            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=500,
                temperature=0.7,
            )

            return response.choices[0].message.content

        except Exception as e:
            logger.error(f"비전 분석 오류: {e}")
            return "앗, 지금 눈이 좀 흐릿하네요. 다시 한번 물어봐 주실래요?"

    async def describe_scene(self, image: np.ndarray) -> str:
        """
        장면 전체 설명

        Args:
            image: BGR numpy 배열

        Returns:
            장면 설명
        """
        return await self.analyze(
            image,
            "지금 카메라에 보이는 장면을 자연스럽게 설명해줘. 사람이 있으면 어떤 모습인지, 물건이 있으면 어떤 물건인지 친근하게 말해줘.",
        )

    async def identify_object(self, image: np.ndarray, object_hint: str = "") -> str:
        """
        물체 식별

        Args:
            image: BGR numpy 배열
            object_hint: 찾을 물체 힌트 (선택사항)

        Returns:
            물체 식별 결과
        """
        query = "이 이미지에서 주요 물체나 사람을 찾아서 알려줘."
        if object_hint:
            query = f"이 이미지에서 {object_hint}를 찾을 수 있어?"

        return await self.analyze(image, query)

    async def count_people(self, image: np.ndarray) -> str:
        """
        사람 수 세기

        Args:
            image: BGR numpy 배열

        Returns:
            사람 수와 설명
        """
        return await self.analyze(
            image,
            "지금 보이는 사람이 몇 명이야? 각 사람이 어떤 모습인지도 간단히 말해줘.",
        )

    async def read_text(self, image: np.ndarray) -> str:
        """
        이미지 내 텍스트 읽기 (OCR)

        Args:
            image: BGR numpy 배열

        Returns:
            텍스트 읽기 결과
        """
        return await self.analyze(
            image,
            "이미지에 글자나 텍스트가 보이면 읽어줘. 간판, 책, 화면 등에 있는 글자를 찾아봐.",
        )
