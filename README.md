# Reachy Mini AI Agent

Reachy Mini 로봇을 위한 AI 기반 대화형 에이전트입니다. 얼굴 인식, 감정 분석, 음성 복제, 자연스러운 대화 기능을 제공합니다.

## 주요 기능

- **얼굴 인식 및 기억**: PostgreSQL + pgvector를 활용한 얼굴 임베딩 저장 및 사용자 인식
- **감정 분석**: GPT-4 Vision 기반 표정 분석 및 대화 텍스트 감정 분석
- **음성 복제**: ElevenLabs Instant Voice Clone API를 통한 사용자 음성 복제
- **자연스러운 대화**: OpenAI Whisper(STT) + ElevenLabs(TTS) 기반 실시간 음성 대화
- **감정 반응형 로봇**: 감지된 감정에 따라 로봇 동작과 음성 특성 자동 조절
- **시뮬레이션 모드**: 실제 Reachy Mini 하드웨어 없이 개발 및 테스트 가능

## 아키텍처

```
┌─────────────────────────────────────────────────────────────────┐
│                        Gradio 웹 UI                              │
└─────────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────────┐
│                       핵심 애플리케이션                           │
│   [STT/TTS] [대화 엔진] [얼굴 메모리] [감정 분석기]                │
└─────────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────────┐
│                      로봇 제어 레이어                             │
│   [동작 컨트롤러] [감정 표현] [MockReachyMini]                    │
└─────────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────────┐
│                    PostgreSQL + pgvector                         │
└─────────────────────────────────────────────────────────────────┘
```

## 빠른 시작

### 사전 요구사항

- Python 3.10 이상
- Docker & Docker Compose
- OpenAI API 키
- ElevenLabs API 키

### 설치 방법

1. 저장소 클론:
```bash
git clone https://github.com/GHkyleLee/reachy-mini-converse.git
cd reachy-mini-converse
```

2. 가상환경 생성 및 활성화:
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 또는
.\venv\Scripts\activate  # Windows
```

3. 의존성 설치:
```bash
pip install -e ".[dev]"
```

4. 환경 변수 설정:
```bash
cp .env.example .env
# .env 파일을 열어 API 키 입력
```

5. PostgreSQL + pgvector 실행:
```bash
docker-compose up -d
```

6. 애플리케이션 실행:
```bash
python -m src.main
```

7. 브라우저에서 http://localhost:7860 접속

## 환경 설정

`.env` 파일의 환경 변수:

| 변수명 | 설명 | 필수 |
|--------|------|------|
| `OPENAI_API_KEY` | OpenAI API 키 (GPT-4, Whisper용) | 예 |
| `ELEVENLABS_API_KEY` | ElevenLabs API 키 (TTS, 음성 복제용) | 예 |
| `DATABASE_URL` | PostgreSQL 연결 URL | 예 |
| `SIMULATION_MODE` | 실제 로봇 없이 시뮬레이션 모드로 실행 | 아니오 (기본값: true) |
| `FACE_RECOGNITION_THRESHOLD` | 얼굴 인식 유사도 임계값 | 아니오 (기본값: 0.6) |
| `DEFAULT_VOICE_ID` | 기본 ElevenLabs 음성 ID | 아니오 |

## 사용 방법

### 얼굴 등록
1. 카메라에 얼굴이 보이도록 위치
2. "이름" 필드에 이름 입력
3. "얼굴 등록" 버튼 클릭

### 음성 대화
1. 마이크 버튼을 클릭하여 음성 녹음
2. "음성으로 대화" 버튼 클릭
3. 로봇이 감정에 맞는 동작과 함께 음성으로 응답

### 음성 복제
1. 먼저 얼굴 등록 완료
2. 30초 이상의 깨끗한 음성 녹음
3. 음성 이름 입력
4. "목소리 복제" 버튼 클릭
5. 드롭다운에서 복제된 음성 선택

## 프로젝트 구조

```
reachy_mini_ai_agent/
├── src/
│   ├── main.py              # 진입점
│   ├── config.py            # 설정 관리
│   ├── ui/                  # Gradio 웹 인터페이스
│   ├── conversation/        # STT, TTS, 대화 엔진
│   ├── face/                # 얼굴 인식
│   ├── emotion/             # 감정 분석
│   ├── voice/               # 음성 복제
│   ├── robot/               # 로봇 제어
│   ├── vision/              # GPT-4 Vision 분석
│   └── database/            # 데이터베이스 모델
├── docs/                    # 문서
├── tests/                   # 테스트
├── docker-compose.yml       # PostgreSQL + pgvector
└── requirements.txt         # 의존성
```

## 테스트

```bash
pytest tests/ -v
```

## 기술 스택

- **AI/ML**: OpenAI GPT-4, GPT-4 Vision, Whisper
- **음성**: ElevenLabs TTS, 음성 복제
- **얼굴 인식**: face_recognition 라이브러리
- **데이터베이스**: PostgreSQL + pgvector
- **웹 UI**: Gradio
- **로봇**: Reachy Mini SDK

## 라이선스

Apache 2.0

## 참고 자료

- [pollen-robotics/reachy_mini_conversation_app](https://github.com/pollen-robotics/reachy_mini_conversation_app) - 참고 구현
- [ElevenLabs](https://elevenlabs.io/) - 음성 합성 및 복제
- [OpenAI](https://openai.com/) - GPT-4, GPT-4 Vision, Whisper
- [face_recognition](https://github.com/ageitgey/face_recognition) - 얼굴 인식
- [pgvector](https://github.com/pgvector/pgvector) - 벡터 유사도 검색
