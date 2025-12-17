# Reachy Mini AI Agent - 시스템 다이어그램

## 1. 시스템 아키텍처

```mermaid
graph TB
    subgraph UI["사용자 인터페이스"]
        WebUI[("Gradio Web UI<br/>:7860")]
        Camera["웹캠"]
        Mic["마이크"]
        Speaker["스피커"]
    end

    subgraph Core["핵심 모듈"]
        Agent["ReachyAgent<br/>(GPT-4 Tool Use)"]
        Conv["ConversationEngine<br/>(대화 관리)"]
        Vision["VisionAnalyzer<br/>(GPT-4 Vision)"]
        Emotion["EmotionAnalyzer<br/>(감정 분석)"]
        Face["FaceRecognizer<br/>(얼굴 인식)"]
        Robot["RobotController<br/>(로봇 제어)"]
    end

    subgraph Voice["음성 처리"]
        STT["SpeechToText<br/>(Whisper)"]
        TTS["TextToSpeech<br/>(ElevenLabs)"]
    end

    subgraph External["외부 서비스"]
        OpenAI[("OpenAI API<br/>GPT-4, Whisper")]
        ElevenLabs[("ElevenLabs API<br/>TTS, Voice Clone")]
        Postgres[("PostgreSQL<br/>+ pgvector")]
        Daemon[("Reachy Mini Daemon<br/>gRPC :8000")]
    end

    subgraph Hardware["하드웨어"]
        ReachyMini["Reachy Mini Robot"]
        Simulator["MuJoCo Simulator"]
    end

    %% UI 연결
    WebUI --> Camera
    WebUI --> Mic
    WebUI --> Speaker
    WebUI --> Agent
    WebUI --> Robot

    %% Core 연결
    Agent --> Conv
    Agent --> Vision
    Agent --> TTS
    Agent --> Robot
    Conv --> STT
    Conv --> TTS
    Vision --> Camera
    Face --> Camera
    Face --> Emotion

    %% Voice 연결
    STT --> OpenAI
    TTS --> ElevenLabs

    %% External 연결
    Agent --> OpenAI
    Vision --> OpenAI
    Face --> Postgres
    Robot --> Daemon

    %% Hardware 연결
    Daemon --> ReachyMini
    Daemon --> Simulator

    %% 스타일
    classDef ui fill:#e1f5fe,stroke:#01579b
    classDef core fill:#f3e5f5,stroke:#4a148c
    classDef voice fill:#e8f5e9,stroke:#1b5e20
    classDef external fill:#fff3e0,stroke:#e65100
    classDef hardware fill:#fce4ec,stroke:#880e4f

    class WebUI,Camera,Mic,Speaker ui
    class Agent,Conv,Vision,Emotion,Face,Robot core
    class STT,TTS voice
    class OpenAI,ElevenLabs,Postgres,Daemon external
    class ReachyMini,Simulator hardware
```

## 2. 대화 처리 플로우

```mermaid
flowchart TD
    Start([사용자 입력]) --> InputType{입력 타입?}

    InputType -->|텍스트| TextInput[텍스트 메시지]
    InputType -->|음성| AudioInput[오디오 녹음]

    AudioInput --> STT[Whisper STT]
    STT --> TextInput

    TextInput --> Agent[ReachyAgent]
    Agent --> GPT4[GPT-4 API 호출]

    GPT4 --> ToolCheck{Tool 호출?}

    ToolCheck -->|Yes| ToolExec[Tool 실행]
    ToolExec --> ToolResult[결과 수집]
    ToolResult --> GPT4Final[GPT-4 최종 응답]

    ToolCheck -->|No| Response[응답 텍스트]
    GPT4Final --> Response

    Response --> EmotionSet[감정 설정]
    EmotionSet --> TTS[ElevenLabs TTS]
    TTS --> AudioOut[음성 출력]

    Response --> Display[화면 표시]
    AudioOut --> End([완료])
    Display --> End

    style Start fill:#c8e6c9
    style End fill:#ffcdd2
    style GPT4 fill:#bbdefb
    style GPT4Final fill:#bbdefb
    style TTS fill:#fff9c4
    style STT fill:#fff9c4
```

## 3. Tool Use 플로우

```mermaid
flowchart LR
    subgraph Input["입력"]
        User[사용자 메시지]
    end

    subgraph Agent["ReachyAgent"]
        Parse[메시지 분석]
        ToolSelect[Tool 선택]
    end

    subgraph Tools["가용 Tools"]
        direction TB
        RobotTools["로봇 동작<br/>dance, greet, nod,<br/>shake_head, express_emotion"]
        VisionTools["비전 분석<br/>analyze_vision,<br/>count_people, read_text"]
        VoiceTools["음성 감정<br/>set_voice_emotion"]
    end

    subgraph Execution["실행"]
        RobotExec[로봇 제어]
        VisionExec[카메라 분석]
        VoiceExec[TTS 감정 설정]
    end

    subgraph Output["출력"]
        Result[실행 결과]
        Response[최종 응답]
    end

    User --> Parse
    Parse --> ToolSelect
    ToolSelect --> RobotTools
    ToolSelect --> VisionTools
    ToolSelect --> VoiceTools

    RobotTools --> RobotExec
    VisionTools --> VisionExec
    VoiceTools --> VoiceExec

    RobotExec --> Result
    VisionExec --> Result
    VoiceExec --> Result

    Result --> Response
```

## 4. 감정 기반 TTS 플로우

```mermaid
flowchart TD
    subgraph Input["입력"]
        Text[응답 텍스트]
        Emotion[감정 상태]
    end

    subgraph Settings["감정별 설정"]
        Happy["Happy<br/>stability: 0.3<br/>style: 0.85<br/>speed: 0.92"]
        Sad["Sad<br/>stability: 0.65<br/>style: 0.6<br/>speed: 0.8"]
        Excited["Excited<br/>stability: 0.25<br/>style: 0.95<br/>speed: 0.95"]
        Neutral["Neutral<br/>stability: 0.5<br/>style: 0.5<br/>speed: 0.88"]
        Others["curious, loving,<br/>playful, angry,<br/>surprised..."]
    end

    subgraph TTS["ElevenLabs TTS"]
        API[Multilingual v2 API]
        Voice[선택된 음성]
    end

    subgraph Output["출력"]
        Audio[MP3 오디오]
        Play[스피커 재생]
    end

    Text --> API
    Emotion -->|happy| Happy
    Emotion -->|sad| Sad
    Emotion -->|excited| Excited
    Emotion -->|neutral| Neutral
    Emotion -->|other| Others

    Happy --> API
    Sad --> API
    Excited --> API
    Neutral --> API
    Others --> API

    Voice --> API
    API --> Audio
    Audio --> Play

    style Happy fill:#fff59d
    style Sad fill:#90caf9
    style Excited fill:#ffab91
    style Neutral fill:#e0e0e0
```

## 5. 얼굴 인식 플로우

```mermaid
flowchart TD
    subgraph Input["입력"]
        Camera[카메라 프레임]
    end

    subgraph Detection["얼굴 감지"]
        OpenCV[OpenCV<br/>Haar Cascade]
        FaceBox[얼굴 영역 추출]
    end

    subgraph Embedding["임베딩 생성"]
        Histogram[히스토그램 계산]
        Stats[통계 특징 추출]
        Vector[128차원 벡터]
    end

    subgraph Database["데이터베이스"]
        PgVector[(PostgreSQL<br/>pgvector)]
        Search[유사도 검색]
    end

    subgraph Result["결과"]
        Known{등록된 얼굴?}
        Recognized[인식됨<br/>사용자 정보 반환]
        Unknown[미등록<br/>새 사용자 등록]
    end

    Camera --> OpenCV
    OpenCV --> FaceBox
    FaceBox --> Histogram
    Histogram --> Stats
    Stats --> Vector

    Vector --> Search
    PgVector --> Search

    Search --> Known
    Known -->|Yes| Recognized
    Known -->|No| Unknown
    Unknown -->|등록| PgVector

    style PgVector fill:#e3f2fd
    style Vector fill:#f3e5f5
```

## 6. 로봇 제어 시퀀스

```mermaid
sequenceDiagram
    participant User as 사용자
    participant UI as Gradio UI
    participant Agent as ReachyAgent
    participant Robot as RobotController
    participant Daemon as Reachy Daemon
    participant HW as Robot/Simulator

    User->>UI: "춤춰봐!"
    UI->>Agent: chat("춤춰봐!")
    Agent->>Agent: GPT-4 Tool Use 분석
    Agent->>Agent: dance tool 선택
    Agent->>Robot: dance(duration=4)
    Robot->>Daemon: gRPC: play_move(DanceMove)
    Daemon->>HW: 모터 제어 명령
    HW-->>Daemon: 실행 완료
    Daemon-->>Robot: 성공 응답
    Robot-->>Agent: "춤을 4초 동안 춥니다!"
    Agent->>Agent: GPT-4 최종 응답 생성
    Agent-->>UI: "네! 신나는 춤 한번 춰볼게요!"
    UI-->>User: 텍스트 + TTS 음성
```

## 7. 전체 시스템 상호작용

```mermaid
flowchart TB
    subgraph User["사용자"]
        TextIn[텍스트 입력]
        VoiceIn[음성 입력]
        WebcamIn[웹캠]
    end

    subgraph Processing["처리 계층"]
        subgraph Conversation["대화 처리"]
            STT[음성→텍스트]
            Agent[AI 에이전트]
            TTS[텍스트→음성]
        end

        subgraph Analysis["분석"]
            Vision[비전 분석]
            Face[얼굴 인식]
            Emotion[감정 분석]
        end

        subgraph Control["제어"]
            Robot[로봇 제어]
            HeadTrack[Head Tracking]
        end
    end

    subgraph Output["출력"]
        TextOut[텍스트 응답]
        AudioOut[음성 응답]
        RobotAction[로봇 동작]
    end

    TextIn --> Agent
    VoiceIn --> STT --> Agent
    WebcamIn --> Vision
    WebcamIn --> Face
    WebcamIn --> HeadTrack

    Agent --> TTS --> AudioOut
    Agent --> TextOut
    Agent --> Robot --> RobotAction

    Vision --> Agent
    Face --> Agent
    Emotion --> TTS
    HeadTrack --> Robot

    style Agent fill:#e1bee7,stroke:#6a1b9a
    style TTS fill:#fff59d,stroke:#f57f17
    style Robot fill:#ffccbc,stroke:#bf360c
```

## 8. 데이터 모델 ERD

```mermaid
erDiagram
    USERS ||--o{ FACE_EMBEDDINGS : has
    USERS ||--o{ CONVERSATIONS : has
    USERS ||--o{ CLONED_VOICES : has

    USERS {
        uuid id PK
        string name
        timestamp created_at
        timestamp last_seen_at
    }

    FACE_EMBEDDINGS {
        uuid id PK
        uuid user_id FK
        vector_128 embedding
        timestamp created_at
    }

    CONVERSATIONS {
        uuid id PK
        uuid user_id FK
        string role
        text content
        string emotion
        timestamp created_at
    }

    CLONED_VOICES {
        uuid id PK
        uuid user_id FK
        string voice_id
        string name
        timestamp created_at
    }
```

## 9. 배포 아키텍처

```mermaid
graph TB
    subgraph Client["클라이언트"]
        Browser[웹 브라우저]
    end

    subgraph Server["서버"]
        subgraph App["애플리케이션 서버"]
            Gradio[Gradio App<br/>:7860]
            Python[Python Runtime]
        end

        subgraph Services["서비스"]
            Postgres[(PostgreSQL<br/>:5432)]
            Daemon[Reachy Daemon<br/>:8000]
        end
    end

    subgraph External["외부 API"]
        OpenAI[OpenAI API]
        ElevenLabs[ElevenLabs API]
    end

    subgraph Robot["로봇"]
        ReachyMini[Reachy Mini]
        MuJoCo[MuJoCo Sim]
    end

    Browser -->|HTTP| Gradio
    Gradio --> Python
    Python --> Postgres
    Python --> Daemon
    Python -->|HTTPS| OpenAI
    Python -->|HTTPS| ElevenLabs
    Daemon --> ReachyMini
    Daemon --> MuJoCo

    style Gradio fill:#bbdefb
    style Postgres fill:#c8e6c9
    style Daemon fill:#ffecb3
```

## 10. 상태 머신: 대화 상태

```mermaid
stateDiagram-v2
    [*] --> Idle: 시작

    Idle --> Listening: 입력 대기
    Listening --> Processing: 입력 수신

    Processing --> ToolExecution: Tool 호출 필요
    Processing --> Responding: 직접 응답

    ToolExecution --> RobotAction: 로봇 동작
    ToolExecution --> VisionAnalysis: 비전 분석
    ToolExecution --> VoiceSetting: 음성 감정 설정

    RobotAction --> Responding: 완료
    VisionAnalysis --> Responding: 완료
    VoiceSetting --> Responding: 완료

    Responding --> Speaking: TTS 생성
    Speaking --> Idle: 재생 완료

    Idle --> [*]: 종료
```
