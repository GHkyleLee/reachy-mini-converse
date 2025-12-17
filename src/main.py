"""
Reachy Mini AI Agent 메인 진입점

이 모듈은 애플리케이션의 시작점으로, 다음 작업을 수행합니다:
- 환경 변수 로드 (.env 파일)
- 데이터베이스 초기화 (PostgreSQL + pgvector)
- Gradio 웹 UI 실행

실행 방법:
    python -m src.main
"""

import asyncio
import logging
import sys
from pathlib import Path

# src 디렉토리를 Python 경로에 추가 (상대 임포트 지원)
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

# .env 파일에서 환경 변수 로드 (API 키 등)
load_dotenv()

from src.config import get_settings
from src.ui import create_app
from src.database import get_repository

# 로깅 설정: 시간, 모듈명, 로그 레벨, 메시지 형식
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


async def init_database():
    """
    데이터베이스 초기화

    PostgreSQL 데이터베이스에 연결하고 필요한 테이블을 생성합니다.
    pgvector 확장을 사용하여 얼굴 임베딩 벡터를 저장합니다.
    """
    settings = get_settings()
    db = get_repository(settings.database_url)
    await db.init_db()
    logger.info("데이터베이스 초기화 완료")


def main():
    """
    메인 진입점

    1. 데이터베이스 초기화 시도 (실패해도 앱은 계속 실행)
    2. Gradio 웹 UI 생성 및 실행
    """
    logger.info("Reachy Mini AI Agent 시작...")

    # 데이터베이스 초기화 시도
    try:
        asyncio.run(init_database())
    except Exception as e:
        logger.warning(f"데이터베이스 초기화 건너뜀: {e}")
        logger.info("PostgreSQL이 실행 중인지 확인하세요 (docker-compose up -d)")

    # Gradio 앱 생성 및 실행
    app = create_app()

    logger.info("Gradio 인터페이스 시작...")
    app.launch(
        server_name="0.0.0.0",  # 모든 네트워크 인터페이스에서 접근 허용
        server_port=7860,       # 웹 서버 포트
        share=False,            # Gradio 공유 링크 비활성화
        show_error=True,        # 에러 메시지 표시
    )


if __name__ == "__main__":
    main()
