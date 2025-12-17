# Reachy Mini AI Agent - 배포 및 빌드 가이드

## 1. 시스템 요구사항

### 1.1 하드웨어
- **CPU**: x86_64 또는 ARM64 (Apple Silicon 지원)
- **RAM**: 최소 8GB (16GB 권장)
- **저장공간**: 최소 5GB
- **웹캠**: USB 웹캠 또는 내장 카메라
- **마이크**: 음성 입력용 마이크
- **스피커**: 음성 출력용 스피커

### 1.2 소프트웨어
- **운영체제**: macOS, Linux, Windows (WSL2)
- **Python**: 3.10 이상 (3.10, 3.11, 3.12 지원)
- **PostgreSQL**: 14 이상 + pgvector 확장
- **Reachy Mini Daemon**: 로봇 제어용 데몬 (선택)

## 2. 사전 준비

### 2.1 API 키 발급

#### OpenAI API
1. [OpenAI Platform](https://platform.openai.com/)에서 계정 생성
2. API Keys 메뉴에서 새 키 생성
3. GPT-4 API 접근 권한 확인

#### ElevenLabs API
1. [ElevenLabs](https://elevenlabs.io/)에서 계정 생성
2. Profile > API Keys에서 키 발급
3. 무료 플랜: 10,000 문자/월

### 2.2 PostgreSQL 설치

#### macOS (Homebrew)
```bash
# PostgreSQL 설치
brew install postgresql@14

# pgvector 확장 설치
brew install pgvector

# PostgreSQL 시작
brew services start postgresql@14
```

#### Ubuntu/Debian
```bash
# PostgreSQL 설치
sudo apt update
sudo apt install postgresql postgresql-contrib

# pgvector 확장 설치
sudo apt install postgresql-14-pgvector

# PostgreSQL 시작
sudo systemctl start postgresql
```

#### Docker (권장)
```bash
# pgvector 포함된 PostgreSQL 실행
docker run -d \
  --name reachy-postgres \
  -e POSTGRES_USER=postgres \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=reachy_mini \
  -p 5432:5432 \
  pgvector/pgvector:pg14
```

### 2.3 데이터베이스 설정
```bash
# PostgreSQL 접속
psql -U postgres

# 데이터베이스 생성
CREATE DATABASE reachy_mini;

# pgvector 확장 활성화
\c reachy_mini
CREATE EXTENSION IF NOT EXISTS vector;
```

## 3. 설치

### 3.1 프로젝트 클론
```bash
git clone https://github.com/GHkyleLee/reachy-mini-converse.git
cd reachy-mini-converse
```

### 3.2 가상환경 생성
```bash
# Python 가상환경 생성
python3 -m venv venv

# 가상환경 활성화
# macOS/Linux
source venv/bin/activate
# Windows
.\venv\Scripts\activate
```

### 3.3 의존성 설치
```bash
# 기본 의존성 설치
pip install -e .

# 개발 의존성 포함 설치
pip install -e ".[dev]"
```

### 3.4 Reachy Mini SDK 설치 (선택)
```bash
# Reachy Mini SDK 설치 (로봇 제어 시 필요)
pip install reachy-mini

# MuJoCo 시뮬레이터 (선택)
pip install mujoco
```

## 4. 환경 설정

### 4.1 환경 변수 파일 생성
```bash
# 예제 파일 복사
cp .env.example .env

# 또는 직접 생성
touch .env
```

### 4.2 환경 변수 설정
`.env` 파일을 열고 다음 값들을 설정합니다:

```env
# OpenAI API (필수)
OPENAI_API_KEY=sk-your-openai-api-key

# ElevenLabs API (필수)
ELEVENLABS_API_KEY=your-elevenlabs-api-key

# Database (필수)
DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5432/reachy_mini

# App Settings
DEBUG=true
SIMULATION_MODE=true

# Face Recognition
FACE_RECOGNITION_THRESHOLD=0.6

# ElevenLabs Voice Settings
DEFAULT_VOICE_ID=21m00Tcm4TlvDq8ikWAM
VOICE_STABILITY=0.5
VOICE_SIMILARITY_BOOST=0.75
```

### 4.3 설정 옵션 설명

| 변수명 | 필수 | 설명 | 기본값 |
|--------|------|------|--------|
| `OPENAI_API_KEY` | ✅ | OpenAI API 키 | - |
| `ELEVENLABS_API_KEY` | ✅ | ElevenLabs API 키 | - |
| `DATABASE_URL` | ✅ | PostgreSQL 연결 문자열 | - |
| `DEBUG` | - | 디버그 모드 활성화 | `false` |
| `SIMULATION_MODE` | - | 시뮬레이션 모드 (로봇 없이 테스트) | `true` |
| `FACE_RECOGNITION_THRESHOLD` | - | 얼굴 인식 유사도 임계값 (0-1) | `0.6` |
| `DEFAULT_VOICE_ID` | - | 기본 TTS 음성 ID | `21m00Tcm4TlvDq8ikWAM` |
| `VOICE_STABILITY` | - | 음성 안정성 (0-1) | `0.5` |
| `VOICE_SIMILARITY_BOOST` | - | 음성 유사도 부스트 (0-1) | `0.75` |

## 5. 실행

### 5.1 기본 실행
```bash
# 가상환경 활성화
source venv/bin/activate

# 애플리케이션 실행
python -m src.main
```

### 5.2 CLI 명령어로 실행
```bash
# 패키지 설치 후 실행
reachy-mini
```

### 5.3 실행 확인
- 웹 브라우저에서 `http://localhost:7860` 접속
- "Starting Reachy Mini AI Agent..." 로그 확인

## 6. Reachy Mini 데몬 실행 (로봇 제어)

### 6.1 시뮬레이션 모드 (로봇 없이)
```bash
# 헤드리스 모드 (GUI 없이)
python -m reachy_mini.daemon.app.main --sim --headless

# GUI 포함 (MuJoCo 뷰어)
mjpython -m reachy_mini.daemon.app.main --sim

# localhost만 허용
python -m reachy_mini.daemon.app.main --sim --localhost-only
```

### 6.2 실제 로봇 연결
```bash
# 실제 로봇에 연결
python -m reachy_mini.daemon.app.main

# 특정 포트로 실행
python -m reachy_mini.daemon.app.main --port 8000
```

### 6.3 데몬 옵션

| 옵션 | 설명 |
|------|------|
| `--sim` | 시뮬레이션 모드 활성화 |
| `--headless` | GUI 없이 실행 |
| `--localhost-only` | localhost 연결만 허용 |
| `--port PORT` | gRPC 포트 지정 (기본: 8000) |

## 7. 프로덕션 배포

### 7.1 환경 변수 설정
```env
DEBUG=false
SIMULATION_MODE=false
```

### 7.2 서버 바인딩
기본적으로 `0.0.0.0:7860`에 바인딩됩니다. 변경하려면 `src/main.py`를 수정하세요:

```python
app.launch(
    server_name="0.0.0.0",  # 또는 특정 IP
    server_port=7860,        # 원하는 포트
    share=False,             # Gradio 공유 링크
)
```

### 7.3 systemd 서비스 (Linux)
```ini
# /etc/systemd/system/reachy-mini-agent.service
[Unit]
Description=Reachy Mini AI Agent
After=network.target postgresql.service

[Service]
Type=simple
User=your-user
WorkingDirectory=/path/to/reachy_mini_ai_agent
Environment=PATH=/path/to/reachy_mini_ai_agent/venv/bin
ExecStart=/path/to/reachy_mini_ai_agent/venv/bin/python -m src.main
Restart=always

[Install]
WantedBy=multi-user.target
```

```bash
# 서비스 등록 및 시작
sudo systemctl daemon-reload
sudo systemctl enable reachy-mini-agent
sudo systemctl start reachy-mini-agent
```

### 7.4 Docker 배포 (옵션)

#### Dockerfile 예시
```dockerfile
FROM python:3.11-slim

WORKDIR /app

# 시스템 의존성 설치
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 프로젝트 복사
COPY . .

# 의존성 설치
RUN pip install -e .

# 포트 노출
EXPOSE 7860

# 실행
CMD ["python", "-m", "src.main"]
```

#### docker-compose.yml 예시
```yaml
version: '3.8'

services:
  postgres:
    image: pgvector/pgvector:pg14
    environment:
      POSTGRES_USER: postgres
      POSTGRES_PASSWORD: postgres
      POSTGRES_DB: reachy_mini
    ports:
      - "5432:5432"
    volumes:
      - postgres_data:/var/lib/postgresql/data

  app:
    build: .
    ports:
      - "7860:7860"
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - ELEVENLABS_API_KEY=${ELEVENLABS_API_KEY}
      - DATABASE_URL=postgresql+asyncpg://postgres:postgres@postgres:5432/reachy_mini
    depends_on:
      - postgres

volumes:
  postgres_data:
```

## 8. 개발

### 8.1 개발 의존성 설치
```bash
pip install -e ".[dev]"
```

### 8.2 코드 스타일 검사
```bash
# Ruff 린터
ruff check src/

# Black 포맷터
black src/
```

### 8.3 테스트 실행
```bash
# 전체 테스트
pytest

# 특정 테스트
pytest tests/test_agent.py -v
```

## 9. 문제 해결

### 9.1 데이터베이스 연결 실패
```
Database initialization skipped: ...
```
- PostgreSQL이 실행 중인지 확인: `pg_isready`
- pgvector 확장이 설치되었는지 확인
- DATABASE_URL이 올바른지 확인

### 9.2 OpenAI API 오류
```
Error in chat: ...
```
- OPENAI_API_KEY가 올바른지 확인
- API 사용량 한도 확인
- 인터넷 연결 확인

### 9.3 ElevenLabs API 오류
```
Error synthesizing speech: ...
```
- ELEVENLABS_API_KEY가 올바른지 확인
- 월간 문자 제한 확인
- 유효한 voice_id 사용 확인

### 9.4 로봇 연결 실패
```
Reachy Mini 연결 실패
```
- Reachy Mini Daemon이 실행 중인지 확인
- gRPC 포트 8000이 열려있는지 확인: `lsof -i :8000`
- 시뮬레이션 모드로 먼저 테스트

### 9.5 웹캠/마이크 접근 실패
- 브라우저에서 카메라/마이크 권한 허용
- 다른 애플리케이션이 디바이스를 사용 중인지 확인
- HTTPS가 아닌 경우 localhost에서만 작동

## 10. 포트 사용

| 포트 | 서비스 | 설명 |
|------|--------|------|
| 7860 | Gradio Web UI | 메인 웹 인터페이스 |
| 8000 | Reachy Mini Daemon | 로봇 제어 gRPC 서버 |
| 5432 | PostgreSQL | 데이터베이스 |

## 11. 로그 확인

```bash
# 애플리케이션 로그 (stdout)
python -m src.main 2>&1 | tee app.log

# PostgreSQL 로그 (macOS)
tail -f /opt/homebrew/var/log/postgresql@14.log

# systemd 서비스 로그
journalctl -u reachy-mini-agent -f
```
