# Reachy Mini AI Agent - 프로젝트 명세서

## 1. 프로젝트 개요

Reachy Mini 로봇을 위한 AI 대화 에이전트. 얼굴 인식/기억, 감정 기반 동작, 실시간 음성 대화, 목소리 복제 기능을 제공한다.

### 참고 소스
- [pollen-robotics/reachy_mini_conversation_app](https://github.com/pollen-robotics/reachy_mini_conversation_app)

---

## 2. 핵심 기능

### 2.1 얼굴 인식 및 기억
- **방식**: 로컬 임베딩 + GPT 대화
- **구현**: `face_recognition` 라이브러리로 128차원 얼굴 임베딩 추출
- **저장**: PostgreSQL + pgvector로 벡터 유사도 검색
- **매칭**: 코사인 유사도 threshold 0.6 이상 시 동일인 판정
- **활용**: GPT 대화 시 사용자 이름, 이전 대화 맥락 제공

### 2.2 감정 분석
- **소스**: 사용자 얼굴 표정 + 대화 내용 (둘 다)
- **표정 분석**: GPT-4 Vision으로 카메라 프레임 분석
- **대화 분석**: GPT-4로 텍스트 감정 분류
- **결합**: 두 분석 결과를 종합해 최종 감정 상태 결정

### 2.3 감정별 로봇 동작
| 감정 | 동작 | 목소리 톤 |
|------|------|----------|
| happy | 고개 끄덕임, 약간 앞으로 | 밝고 빠른 |
| sad | 고개 기울임, 천천히 | 부드럽고 느린 |
| angry | 천천히 뒤로 | 차분하고 낮은 |
| surprised | 고개 들어올림 | 높고 빠른 |
| neutral | 기본 자세 | 일반 |

### 2.4 목소리 복제
- **서비스**: ElevenLabs Instant Voice Clone
- **프로세스**:
  1. 사용자가 "내 목소리로 말해줘" 요청
  2. Gradio UI에서 30초~1분 녹음
  3. ElevenLabs API로 음성 전송, voice_id 생성
  4. 생성된 voice_id를 DB에 저장
  5. 이후 TTS에서 해당 voice_id 사용

### 2.5 실시간 음성 대화
- **파이프라인**: 마이크 → Whisper STT → GPT-4 → ElevenLabs TTS → 스피커
- **인터페이스**: Gradio Web UI

---

## 3. 아키텍처

```
┌─────────────────────────────────────────────────────────────────┐
│                        Gradio Web UI                            │
│  [카메라 뷰] [대화 로그] [음성 녹음] [목소리 선택/복제]          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Core Application                            │
├─────────────────────────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ STT Module   │  │ Conversation │  │ TTS Module   │          │
│  │ (Whisper)    │──│   Engine     │──│ (ElevenLabs) │          │
│  └──────────────┘  │   (GPT-4)    │  └──────────────┘          │
│                    └──────────────┘                             │
│                           │                                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ Face Memory  │  │ Emotion      │  │ Voice Clone  │          │
│  │ Manager      │  │ Analyzer     │  │ Manager      │          │
│  │ (face_recog  │  │ (GPT Vision  │  │ (ElevenLabs  │          │
│  │  + pgvector) │  │  + Text)     │  │  Instant)    │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Robot Control Layer                          │
├─────────────────────────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ Motion       │  │ Emotion      │  │ Face         │          │
│  │ Controller   │  │ Expressions  │  │ Tracking     │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
│                    ↓ Simulation Mode ↓                          │
│  ┌─────────────────────────────────────────────────────────────┤
│  │ MockReachyMini (실제 하드웨어 없이 동작 로깅)                │
│  └─────────────────────────────────────────────────────────────┘
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    PostgreSQL + pgvector                        │
│  [users] [face_embeddings] [conversations] [cloned_voices]      │
└─────────────────────────────────────────────────────────────────┘
```

---

## 4. 기술 스택

| 레이어 | 기술 | 용도 |
|--------|------|------|
| **UI** | Gradio | 웹 인터페이스 |
| **STT** | OpenAI Whisper API | 음성 → 텍스트 |
| **LLM** | GPT-4 / GPT-4 Vision | 대화, 감정 분석 |
| **TTS** | ElevenLabs API | 텍스트 → 음성 |
| **얼굴 인식** | face_recognition | 128D 얼굴 임베딩 |
| **벡터 DB** | PostgreSQL + pgvector | 얼굴 유사도 검색 |
| **로봇 SDK** | reachy_sdk_mini (mock) | 로봇 제어 |
| **Language** | Python 3.12+ | - |

---

## 5. 프로젝트 구조

```
reachy_mini_ai_agent/
├── src/
│   ├── __init__.py
│   ├── main.py                 # 앱 진입점
│   ├── config.py               # 환경 변수, 설정
│   ├── ui/
│   │   ├── __init__.py
│   │   └── gradio_app.py       # Gradio UI 구성
│   ├── conversation/
│   │   ├── __init__.py
│   │   ├── engine.py           # GPT 대화 엔진
│   │   ├── stt.py              # Whisper STT
│   │   └── tts.py              # ElevenLabs TTS
│   ├── face/
│   │   ├── __init__.py
│   │   ├── recognition.py      # 얼굴 임베딩 추출
│   │   └── memory.py           # 얼굴 DB 관리
│   ├── emotion/
│   │   ├── __init__.py
│   │   ├── face_analyzer.py    # 표정 분석 (GPT Vision)
│   │   └── text_analyzer.py    # 대화 감정 분석
│   ├── voice/
│   │   ├── __init__.py
│   │   └── clone_manager.py    # ElevenLabs 음성 복제
│   ├── robot/
│   │   ├── __init__.py
│   │   ├── controller.py       # 로봇 동작 제어
│   │   ├── emotions.py         # 감정별 동작 매핑
│   │   └── mock.py             # 시뮬레이션 모드
│   └── database/
│       ├── __init__.py
│       ├── models.py           # SQLAlchemy 모델
│       └── repository.py       # DB 작업
├── profiles/                   # 성격 프로필
├── tests/
├── requirements.txt
├── docker-compose.yml          # PostgreSQL + pgvector
└── .env.example
```

---

## 6. 데이터베이스 스키마

### users
| 컬럼 | 타입 | 설명 |
|------|------|------|
| id | UUID | PK |
| name | VARCHAR | 사용자 이름 |
| created_at | TIMESTAMP | 생성 시간 |
| last_seen_at | TIMESTAMP | 마지막 인식 시간 |

### face_embeddings
| 컬럼 | 타입 | 설명 |
|------|------|------|
| id | UUID | PK |
| user_id | UUID | FK → users |
| embedding | VECTOR(128) | 얼굴 임베딩 |
| created_at | TIMESTAMP | 생성 시간 |

### conversations
| 컬럼 | 타입 | 설명 |
|------|------|------|
| id | UUID | PK |
| user_id | UUID | FK → users (nullable) |
| role | VARCHAR | user/assistant |
| content | TEXT | 대화 내용 |
| emotion | VARCHAR | 감정 상태 |
| created_at | TIMESTAMP | 생성 시간 |

### cloned_voices
| 컬럼 | 타입 | 설명 |
|------|------|------|
| id | UUID | PK |
| user_id | UUID | FK → users |
| voice_id | VARCHAR | ElevenLabs voice_id |
| name | VARCHAR | 목소리 이름 |
| created_at | TIMESTAMP | 생성 시간 |

---

## 7. API 키 요구사항

```env
# .env.example
OPENAI_API_KEY=sk-...          # GPT-4, GPT-4 Vision, Whisper
ELEVENLABS_API_KEY=...         # TTS, Voice Clone
DATABASE_URL=postgresql://...  # PostgreSQL 연결
```

---

## 8. 리스크 및 완화 방안

| 리스크 | 영향 | 완화 방안 |
|--------|------|----------|
| ElevenLabs Instant Clone 품질 | 목소리가 자연스럽지 않을 수 있음 | 녹음 가이드 제공, 최소 1분 이상 권장 |
| GPT Vision 얼굴 인식 정확도 | GPT는 개인 식별 거부할 수 있음 | 로컬 face_recognition으로 임베딩 처리 |
| 실시간 처리 지연 | STT → GPT → TTS 파이프라인 지연 | 스트리밍 응답, 비동기 처리 |
| API 비용 | GPT-4 Vision + ElevenLabs 비용 누적 | 캐싱, 요청 최적화, 저비용 모델 폴백 |

---

## 9. 구현 순서 (권장)

1. **프로젝트 세팅**: 구조 생성, 의존성 설치, Docker Compose
2. **데이터베이스**: PostgreSQL + pgvector 설정, 모델 정의
3. **얼굴 인식 모듈**: face_recognition 연동, 임베딩 저장/검색
4. **대화 엔진**: GPT-4 연동, 기본 대화 흐름
5. **STT/TTS**: Whisper + ElevenLabs 연동
6. **감정 분석**: GPT Vision 표정 분석, 텍스트 감정 분석
7. **목소리 복제**: ElevenLabs Instant Clone 연동
8. **로봇 제어**: MockReachyMini 구현, 감정별 동작
9. **Gradio UI**: 통합 인터페이스 구성
10. **테스트 및 최적화**

---

## 10. 참고 자료

- [ElevenLabs Instant Voice Cloning API](https://elevenlabs.io/docs/cookbooks/voices/instant-voice-cloning)
- [ElevenLabs Python SDK](https://github.com/elevenlabs/elevenlabs-python)
- [face_recognition 라이브러리](https://github.com/ageitgey/face_recognition)
- [pgvector PostgreSQL 확장](https://github.com/pgvector/pgvector)
- [OpenAI Whisper API](https://platform.openai.com/docs/guides/speech-to-text)
- [Gradio 문서](https://gradio.app/docs/)
