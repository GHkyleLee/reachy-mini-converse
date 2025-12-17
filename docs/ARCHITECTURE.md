# Reachy Mini AI Agent - 아키텍처 정의서

## 1. 개요

Reachy Mini AI Agent는 Reachy Mini 로봇을 위한 AI 기반 대화형 에이전트 시스템입니다.
얼굴 인식, 감정 분석, 음성 대화, 비전 분석, 로봇 제어 기능을 통합하여 자연스러운 인간-로봇 상호작용을 제공합니다.

## 2. 시스템 아키텍처

```
┌─────────────────────────────────────────────────────────────────────┐
│                           사용자 인터페이스                           │
│                         (Gradio Web UI :7860)                       │
└────────────────────────────────┬────────────────────────────────────┘
                                 │
┌────────────────────────────────▼────────────────────────────────────┐
│                        GradioApp (UI Layer)                         │
│  - 카메라 스트리밍        - 텍스트/음성 입력                          │
│  - 대화 기록 표시          - 로봇 제어 버튼                           │
└───┬───────────┬───────────┬───────────┬───────────┬───────────┬─────┘
    │           │           │           │           │           │
┌───▼───┐ ┌─────▼─────┐ ┌───▼───┐ ┌─────▼─────┐ ┌───▼───┐ ┌─────▼─────┐
│ Agent │ │Conversation│ │ Vision│ │  Emotion  │ │  Face │ │   Robot   │
│(GPT-4)│ │   Engine   │ │Analyzer││  Analyzer │ │Memory │ │ Connector │
└───┬───┘ └─────┬─────┘ └───┬───┘ └─────┬─────┘ └───┬───┘ └─────┬─────┘
    │           │           │           │           │           │
    └─────────────────────────────────────────────────────────────┘
                                 │
┌────────────────────────────────▼────────────────────────────────────┐
│                        External Services                            │
│  ┌─────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────────────┐  │
│  │ OpenAI  │  │ElevenLabs│  │PostgreSQL│  │ Reachy Mini Daemon   │  │
│  │   API   │  │   API    │  │ + pgvector│  │     (gRPC :8000)     │  │
│  └─────────┘  └──────────┘  └──────────┘  └──────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

## 3. 모듈 구조

```
src/
├── main.py                 # 애플리케이션 진입점
├── config.py               # 환경 설정 (pydantic-settings)
│
├── agent/                  # AI 에이전트 (핵심)
│   ├── agent.py            # ReachyAgent - GPT-4 Tool Use 기반 에이전트
│   └── tools.py            # OpenAI Function Calling 도구 정의
│
├── conversation/           # 대화 처리
│   ├── engine.py           # ConversationEngine - 대화 관리
│   ├── stt.py              # SpeechToText - OpenAI Whisper 기반 음성 인식
│   └── tts.py              # TextToSpeech - ElevenLabs 기반 감정적 음성 합성
│
├── vision/                 # 비전 분석
│   └── analyzer.py         # VisionAnalyzer - GPT-4 Vision 기반 이미지 분석
│
├── emotion/                # 감정 분석
│   ├── face_analyzer.py    # FaceEmotionAnalyzer - 얼굴 표정 분석
│   ├── text_analyzer.py    # TextEmotionAnalyzer - 텍스트 감정 분석
│   └── combined.py         # CombinedEmotionAnalyzer - 통합 감정 분석
│
├── face/                   # 얼굴 인식
│   ├── recognition.py      # FaceRecognizer - OpenCV 기반 얼굴 감지
│   └── memory.py           # FaceMemoryManager - 얼굴 임베딩 저장/조회
│
├── voice/                  # 음성 복제
│   └── clone_manager.py    # VoiceCloneManager - ElevenLabs 음성 복제
│
├── robot/                  # 로봇 제어
│   ├── reachy_connector.py # ReachyConnector - Reachy Mini SDK 연동
│   ├── controller.py       # RobotController - 로봇 동작 추상화
│   ├── head_tracker.py     # HeadTracker - 얼굴 추적 기반 머리 제어
│   ├── action_parser.py    # 텍스트에서 동작 명령 파싱
│   ├── emotions.py         # 감정 표현 동작 정의
│   └── mock.py             # 시뮬레이션용 Mock 로봇
│
├── database/               # 데이터베이스
│   ├── models.py           # SQLAlchemy 모델 (User, FaceEmbedding, Conversation)
│   └── repository.py       # 데이터 접근 계층
│
└── ui/                     # 사용자 인터페이스
    └── gradio_app.py       # GradioApp - Gradio 웹 UI
```

## 4. 핵심 컴포넌트

### 4.1 ReachyAgent (에이전트 코어)

AI 에이전트의 핵심 클래스로, OpenAI GPT-4 Tool Use (Function Calling)를 활용합니다.

**주요 기능:**
- 한국어 대화 처리 (시스템 프롬프트로 강제)
- 로봇 동작 도구: dance, greet, nod, shake_head, express_emotion, look_at_direction
- 비전 도구: analyze_vision, count_people, read_text
- 음성 감정 도구: set_voice_emotion

**데이터 흐름:**
```
User Input → GPT-4 (with tools) → Tool Execution → GPT-4 (final response) → TTS → Output
```

### 4.2 ReachyConnector (로봇 제어)

Reachy Mini SDK를 통해 실제 로봇 또는 시뮬레이터를 제어합니다.

**제공 동작:**
- DanceMove: 리드미컬한 춤 동작
- GreetingMove: 인사 (고개 숙임)
- NodMove: 고개 끄덕임 (긍정)
- ShakeMove: 고개 젓기 (부정)
- HappyMove/SadMove/SurprisedMove: 감정 표현

**연결 방식:**
- gRPC를 통해 Reachy Mini Daemon (port 8000)과 통신
- ThreadPoolExecutor를 사용하여 비동기 환경에서 동기 SDK 호출 처리

### 4.3 VisionAnalyzer (비전 분석)

GPT-4 Vision API를 활용한 이미지 분석 모듈입니다.

**기능:**
- 장면 설명 (describe_scene)
- 객체 인식 (identify_object)
- 사람 수 세기 (count_people)
- 텍스트 읽기 (read_text)

### 4.4 TextToSpeech (감정적 TTS)

ElevenLabs API를 사용한 감정 기반 음성 합성입니다.

**감정별 음성 설정:**
| 감정 | Stability | Style | Speed |
|------|-----------|-------|-------|
| happy | 0.3 | 0.85 | 0.92 |
| excited | 0.25 | 0.95 | 0.95 |
| sad | 0.65 | 0.6 | 0.8 |
| neutral | 0.5 | 0.5 | 0.88 |

## 5. 데이터베이스 스키마

### ERD

```
┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐
│      users      │       │ face_embeddings │       │  conversations  │
├─────────────────┤       ├─────────────────┤       ├─────────────────┤
│ id (UUID) PK    │◄──────│ user_id FK      │       │ id (UUID) PK    │
│ name            │       │ id (UUID) PK    │       │ user_id FK      │
│ created_at      │       │ embedding (128) │       │ role            │
│ last_seen_at    │       │ created_at      │       │ content         │
└────────┬────────┘       └─────────────────┘       │ emotion         │
         │                                          │ created_at      │
         │                ┌─────────────────┐       └─────────────────┘
         └───────────────►│  cloned_voices  │
                          ├─────────────────┤
                          │ id (UUID) PK    │
                          │ user_id FK      │
                          │ voice_id        │
                          │ name            │
                          │ created_at      │
                          └─────────────────┘
```

- **Vector 저장**: pgvector 확장을 사용하여 128차원 얼굴 임베딩 저장
- **비동기 처리**: asyncpg 드라이버 사용

## 6. API 연동

### 6.1 OpenAI API
- **GPT-4/GPT-4o**: 대화 처리, Tool Use, 비전 분석
- **Whisper**: 음성-텍스트 변환 (STT)

### 6.2 ElevenLabs API
- **Text-to-Speech**: 다국어 음성 합성
- **Voice Cloning**: 사용자 음성 복제

### 6.3 Reachy Mini SDK
- **ReachyMini**: 로봇 제어 클래스
- **Move**: 동작 정의 베이스 클래스
- **gRPC**: 데몬과의 통신 프로토콜

## 7. 설정 관리

환경 변수 (`.env` 파일):

| 변수명 | 설명 | 기본값 |
|--------|------|--------|
| OPENAI_API_KEY | OpenAI API 키 | (필수) |
| ELEVENLABS_API_KEY | ElevenLabs API 키 | (필수) |
| DATABASE_URL | PostgreSQL 연결 문자열 | postgresql+asyncpg://... |
| SIMULATION_MODE | 시뮬레이션 모드 | true |
| DEFAULT_VOICE_ID | 기본 음성 ID | 21m00Tcm4TlvDq8ikWAM |
| FACE_RECOGNITION_THRESHOLD | 얼굴 인식 임계값 | 0.6 |

## 8. 보안 고려사항

1. **API 키 보호**: `.env` 파일에 저장, 버전 관리에서 제외
2. **입력 검증**: pydantic을 통한 타입 검증
3. **데이터베이스**: 비동기 연결 풀 사용, SQL 인젝션 방지
4. **네트워크**: localhost 바인딩 옵션 제공
