"""
Gradio 웹 UI 모듈

Reachy Mini AI Agent의 웹 기반 사용자 인터페이스입니다.
카메라, 마이크, 로봇 제어 기능을 통합하여 제공합니다.

주요 기능:
- 웹캠 기반 얼굴 인식 및 감정 분석
- 음성/텍스트 대화 인터페이스
- 실시간 로봇 제어 (동작, 표정)
- 목소리 선택 및 복제
- Head Tracking 얼굴 추적
"""

import logging
import asyncio
import time
from typing import Optional, Tuple, List
from dataclasses import dataclass, field

import gradio as gr
import numpy as np
from PIL import Image

from ..config import get_settings
from ..database import get_repository, User
from ..face import FaceMemoryManager
from ..emotion import CombinedEmotionAnalyzer, FaceEmotionAnalyzer, TextEmotionAnalyzer, Emotion
from ..conversation import ConversationEngine, SpeechToText, TextToSpeech, ConversationContext
from ..voice import VoiceCloneManager
from ..robot import RobotController, ReachyConnector, get_reachy_connector, REACHY_SDK_AVAILABLE
from ..robot.head_tracker import HeadTracker
from ..vision import VisionAnalyzer
from ..agent import ReachyAgent

logger = logging.getLogger(__name__)


@dataclass
class AppState:
    """
    애플리케이션 상태

    UI 전체에서 공유되는 상태 정보를 관리합니다.
    얼굴 인식, 감정 분석, 로봇 제어 등의 상태를 추적합니다.

    Attributes:
        current_user: 현재 인식된 사용자
        current_emotion: 현재 감정 상태
        current_voice_id: 현재 선택된 음성 ID
        conversation_context: 대화 문맥 정보
        is_recording: 녹음 중 여부
        robot_connected: 로봇 연결 상태
        head_tracking_enabled: 얼굴 추적 모드 활성화 여부
        last_greeted_user_id: 마지막으로 인사한 사용자 ID (중복 인사 방지)
        last_greeting_time: 마지막 인사 시간 (쿨다운 관리)
        last_face_recognition_time: 마지막 얼굴 인식 시간 (성능 최적화용)
        last_emotion_analysis_time: 마지막 감정 분석 시간 (성능 최적화용)
        registration_in_progress: 얼굴 등록 진행 중 플래그 (DB 충돌 방지)
    """

    current_user: Optional[User] = None
    current_emotion: str = "neutral"
    current_voice_id: Optional[str] = None
    conversation_context: ConversationContext = field(default_factory=ConversationContext)
    is_recording: bool = False
    robot_connected: bool = False
    head_tracking_enabled: bool = False
    last_greeted_user_id: Optional[str] = None
    last_greeting_time: float = 0.0
    last_face_recognition_time: float = 0.0
    last_emotion_analysis_time: float = 0.0
    registration_in_progress: bool = False


class GradioApp:
    """
    Gradio 웹 애플리케이션

    Reachy Mini AI Agent의 모든 기능을 통합하는 메인 애플리케이션 클래스입니다.
    얼굴 인식, 감정 분석, 대화, 로봇 제어, 비전 분석 등의 컴포넌트를 초기화하고 연결합니다.
    """

    def __init__(self):
        """
        애플리케이션 초기화

        모든 컴포넌트(DB, 얼굴 인식, 감정 분석, TTS/STT, 로봇, 에이전트)를 초기화합니다.
        """
        self.settings = get_settings()
        self.state = AppState()

        # === OpenAI 클라이언트 초기화 ===
        from openai import AsyncOpenAI
        self.openai_client = AsyncOpenAI(api_key=self.settings.openai_api_key)

        # === 데이터베이스 및 얼굴 메모리 초기화 ===
        self.db = get_repository(self.settings.database_url)
        self.face_memory = FaceMemoryManager(
            self.db, threshold=self.settings.face_recognition_threshold
        )

        # === 감정 분석기 초기화 (얼굴 + 텍스트 통합) ===
        face_analyzer = FaceEmotionAnalyzer(self.openai_client)
        text_analyzer = TextEmotionAnalyzer(self.openai_client)
        self.emotion_analyzer = CombinedEmotionAnalyzer(face_analyzer, text_analyzer)

        # === 대화 컴포넌트 초기화 (STT, TTS, 대화 엔진) ===
        self.conversation = ConversationEngine(self.openai_client)
        self.stt = SpeechToText(self.openai_client)
        self.tts = TextToSpeech(
            api_key=self.settings.elevenlabs_api_key,
            default_voice_id=self.settings.default_voice_id,
        )

        # === 목소리 복제 관리자 ===
        self.voice_clone = VoiceCloneManager(
            api_key=self.settings.elevenlabs_api_key,
            db_repository=self.db,
        )

        # === 로봇 컨트롤러 (폴백용 모의 컨트롤러) ===
        self.robot = RobotController(simulation_mode=self.settings.simulation_mode)

        # === Reachy Mini 커넥터 (실제 로봇/시뮬레이터) ===
        self.reachy: Optional[ReachyConnector] = None
        if REACHY_SDK_AVAILABLE:
            self.reachy = get_reachy_connector(use_sim=True)

        # === Head Tracker (얼굴 추적 모드) ===
        self.head_tracker: Optional[HeadTracker] = None
        self._tracking_frame: Optional[np.ndarray] = None

        # === GPT-4 Vision 분석기 ===
        self.vision_analyzer = VisionAnalyzer(self.openai_client)
        self._current_camera_frame: Optional[np.ndarray] = None

        # === AI 에이전트 (Tool Use 기반) ===
        self.agent = ReachyAgent(self.openai_client)
        self._setup_agent_handlers()

    def _setup_agent_handlers(self):
        """
        AI 에이전트 핸들러 설정

        에이전트가 Tool Use로 호출할 수 있는 핸들러들을 등록합니다:
        - 로봇 동작 핸들러 (춤, 인사, 끄덕임, 감정 표현 등)
        - 비전 분석 핸들러 (GPT-4 Vision)
        - 카메라 프레임 제공 함수
        - TTS 감정 설정 핸들러
        """
        # === 로봇 동작 핸들러 ===
        def robot_handler(action: str, **kwargs):
            logger.info(f"Agent executing robot action: {action} with {kwargs}")
            if action == "dance":
                if self.reachy and self.state.robot_connected:
                    self.reachy.dance(duration=kwargs.get("duration", 4.0))
                else:
                    logger.info(f"[Mock] dance: {kwargs}")
            elif action == "greet":
                if self.reachy and self.state.robot_connected:
                    self.reachy.greet()
                else:
                    logger.info("[Mock] greet")
            elif action == "nod":
                if self.reachy and self.state.robot_connected:
                    self.reachy.nod(count=kwargs.get("count", 2))
                else:
                    logger.info(f"[Mock] nod: {kwargs}")
            elif action == "shake_head":
                if self.reachy and self.state.robot_connected:
                    self.reachy.shake_head(count=kwargs.get("count", 2))
                else:
                    logger.info(f"[Mock] shake_head: {kwargs}")
            elif action == "express_emotion":
                emotion = kwargs.get("emotion", "neutral")
                if self.reachy and self.state.robot_connected:
                    self.reachy.express_emotion(emotion)
                else:
                    logger.info(f"[Mock] express_emotion: {emotion}")
            elif action == "set_head_pose":
                if self.reachy and self.state.robot_connected:
                    self.reachy.set_head_pose(
                        roll=kwargs.get("roll", 0),
                        pitch=kwargs.get("pitch", 0),
                        yaw=kwargs.get("yaw", 0),
                    )
                else:
                    logger.info(f"[Mock] set_head_pose: {kwargs}")

        # === 비전 분석 핸들러 (GPT-4 Vision) ===
        async def vision_handler(frame: np.ndarray, query: str) -> str:
            return await self.vision_analyzer.analyze(frame, query)

        # === 카메라 프레임 제공 함수 ===
        def get_camera_frame() -> Optional[np.ndarray]:
            return self._current_camera_frame

        # === TTS 감정 설정 핸들러 ===
        def tts_emotion_handler(emotion: str):
            logger.info(f"Setting TTS emotion to: {emotion}")
            self.tts.set_emotion(emotion)

        # === 에이전트에 핸들러 등록 ===
        self.agent.set_robot_handler(robot_handler)
        self.agent.set_vision_handler(vision_handler)
        self.agent.set_camera_frame_getter(get_camera_frame)
        self.agent.set_tts_emotion_handler(tts_emotion_handler)

    def connect_robot(self) -> str:
        """
        Reachy Mini 데몬에 연결

        Returns:
            연결 결과 메시지
        """
        if not REACHY_SDK_AVAILABLE:
            return "Reachy Mini SDK가 설치되지 않았습니다. 시뮬레이션 모드로 동작합니다."

        if self.reachy is None:
            self.reachy = get_reachy_connector(use_sim=True)

        if self.reachy.connect():
            self.state.robot_connected = True
            return "Reachy Mini에 연결되었습니다!"
        else:
            return "Reachy Mini 연결 실패. 데몬이 실행 중인지 확인하세요."

    def disconnect_robot(self) -> str:
        """
        Reachy Mini 연결 해제

        Returns:
            해제 결과 메시지
        """
        if self.reachy:
            self.reachy.disconnect()
            self.state.robot_connected = False
        return "Reachy Mini 연결이 해제되었습니다."

    def execute_action(self, action: str) -> str:
        """
        로봇 동작 실행

        Args:
            action: 동작 이름 (dance, greet, nod 등)

        Returns:
            실행 결과 메시지
        """
        if not self.state.robot_connected or not self.reachy:
            # Fallback to mock
            logger.info(f"[Mock] Executing action: {action}")
            return f"[시뮬레이션] {action} 동작 실행"

        try:
            action_map = {
                "dance": self.reachy.dance,
                "greet": self.reachy.greet,
                "greeting": self.reachy.greet,
                "bow": self.reachy.greet,
                "hello": self.reachy.greet,
                "nod": self.reachy.nod,
                "yes": self.reachy.nod,
                "shake": self.reachy.shake_head,
                "no": self.reachy.shake_head,
                "happy": lambda: self.reachy.express_emotion("happy"),
                "sad": lambda: self.reachy.express_emotion("sad"),
                "surprised": lambda: self.reachy.express_emotion("surprised"),
                "wake_up": self.reachy.wake_up,
                "sleep": self.reachy.go_to_sleep,
                "reset": self.reachy.reset,
            }

            action_func = action_map.get(action.lower())
            if action_func:
                action_func()
                return f"{action} 동작 실행 완료!"
            else:
                return f"알 수 없는 동작: {action}"

        except Exception as e:
            logger.error(f"Error executing action: {e}")
            return f"동작 실행 오류: {str(e)}"

    async def process_frame(
        self, frame: Optional[np.ndarray]
    ) -> Tuple[str, str, str]:
        """
        카메라 프레임 처리

        웹캠에서 들어온 프레임을 분석하여:
        1. 얼굴 인식 및 사용자 식별
        2. 감정 분석
        3. 자동 인사 (인식된 사용자에게)
        4. Head Tracking용 프레임 저장

        Args:
            frame: 카메라 프레임 (numpy 배열)

        Returns:
            Tuple[사용자 상태, 감정 상태, 로봇 동작 메시지]
        """
        if frame is None:
            return "카메라 없음", "알 수 없음", ""

        # ALWAYS store current frame for vision queries (even if other processing fails)
        self._current_camera_frame = frame.copy()

        user_status = "카메라 활성화됨"
        emotion_status = self.state.current_emotion  # Use cached emotion
        robot_action = ""

        current_time = time.time()

        # Skip face recognition if registration is in progress (prevents DB conflicts)
        if self.state.registration_in_progress:
            # Return cached values during registration
            if self.state.current_user:
                user_status = f"👤 {self.state.current_user.name}"
            else:
                user_status = "등록 중... 잠시만 기다려주세요"
            emotion_status = self._format_emotion(self.state.current_emotion)

            # Still process head tracking during registration
            if self.state.head_tracking_enabled and self.head_tracker:
                overlay_frame = self.head_tracker.process_external_frame(frame)
                if overlay_frame is not None:
                    self._tracking_frame = overlay_frame

            return user_status, emotion_status, robot_action

        # Throttle face recognition (every 1 second instead of every frame)
        face_recognition_interval = 1.0
        should_run_face_recognition = (
            current_time - self.state.last_face_recognition_time >= face_recognition_interval
        )

        if should_run_face_recognition:
            self.state.last_face_recognition_time = current_time

            try:
                # Try to identify person from face
                result = await self.face_memory.identify(frame)
                if result:
                    user, similarity = result
                    self.state.current_user = user
                    user_status = f"👤 {user.name} (유사도: {similarity:.0%})"
                    logger.debug(f"Recognized user: {user.name}")

                    # Auto-greet recognized user (once per 60 seconds per user)
                    user_id_str = str(user.id)
                    greeting_cooldown = 60.0  # 60 seconds between greetings for same user

                    should_greet = (
                        self.state.last_greeted_user_id != user_id_str or
                        (current_time - self.state.last_greeting_time) > greeting_cooldown
                    )

                    if should_greet:
                        self.state.last_greeted_user_id = user_id_str
                        self.state.last_greeting_time = current_time
                        robot_action = f"👋 {user.name}님 반갑습니다!"
                        logger.info(f"Auto-greeting user: {user.name}")

                        # Robot greeting action (non-blocking)
                        if self.state.robot_connected and self.reachy:
                            try:
                                self.reachy.greet()
                            except Exception as e:
                                logger.debug(f"Robot greeting failed: {e}")

                    # Emotion analysis (throttled - every 3 seconds)
                    emotion_analysis_interval = 3.0
                    should_analyze_emotion = (
                        current_time - self.state.last_emotion_analysis_time >= emotion_analysis_interval
                    )

                    if should_analyze_emotion:
                        self.state.last_emotion_analysis_time = current_time
                        try:
                            # Use face emotion analyzer for quick feedback
                            emotion_result = await self.emotion_analyzer.analyze_face(frame)
                            if emotion_result and emotion_result.emotion != "unknown":
                                self.state.current_emotion = emotion_result.emotion
                                emotion_status = self._format_emotion(emotion_result.emotion, emotion_result.confidence)
                        except Exception as e:
                            logger.debug(f"Emotion analysis failed: {e}")
                else:
                    # Check if face is detected but not recognized
                    if self.face_memory.detect_face(frame):
                        user_status = "🔍 얼굴 감지됨 (미등록)"
                    else:
                        user_status = "카메라 활성화됨"
                    self.state.current_user = None
            except Exception as e:
                # DB errors shouldn't block UI - just log and continue
                logger.debug(f"Face recognition skipped: {e}")
        else:
            # Return cached values between recognition intervals
            if self.state.current_user:
                user_status = f"👤 {self.state.current_user.name}"
            emotion_status = self._format_emotion(self.state.current_emotion)

        # Process head tracking if enabled (using external camera mode)
        if self.state.head_tracking_enabled and self.head_tracker:
            overlay_frame = self.head_tracker.process_external_frame(frame)
            if overlay_frame is not None:
                self._tracking_frame = overlay_frame

        return user_status, emotion_status, robot_action

    def _format_emotion(self, emotion: str, confidence: float = 0.0) -> str:
        """
        감정 표시 포맷팅

        감정 이름에 이모지와 신뢰도를 추가합니다.

        Args:
            emotion: 감정 이름
            confidence: 신뢰도 (0~1)

        Returns:
            포맷팅된 감정 문자열 (예: "😊 happy (85%)")
        """
        emotion_icons = {
            "happy": "😊",
            "sad": "😢",
            "angry": "😠",
            "surprised": "😲",
            "fearful": "😰",
            "disgusted": "🤢",
            "neutral": "😐",
            "unknown": "❓",
        }
        icon = emotion_icons.get(emotion, "😐")
        if confidence > 0:
            return f"{icon} {emotion} ({confidence:.0%})"
        return f"{icon} {emotion}"

    async def register_face(
        self, frame: Optional[np.ndarray], name: str
    ) -> str:
        """
        새 얼굴 등록

        카메라 프레임에서 얼굴을 감지하여 데이터베이스에 등록합니다.
        등록 중에는 process_frame의 DB 접근을 막아 충돌을 방지합니다.

        Args:
            frame: 카메라 프레임
            name: 등록할 사용자 이름

        Returns:
            등록 결과 메시지
        """
        if frame is None:
            return "카메라 프레임이 없습니다."

        if not name or not name.strip():
            return "이름을 입력해주세요."

        # Set flag to prevent DB conflicts with process_frame
        self.state.registration_in_progress = True

        try:
            result = await self.face_memory.identify_or_register(frame, name.strip())
            if result:
                if result.is_new:
                    # Update current user
                    self.state.current_user = result.user
                    # 인사 동작 실행
                    if self.state.robot_connected and self.reachy:
                        self.reachy.greet()
                    return f"새 사용자 '{result.user.name}' 등록 완료!"
                else:
                    # Update current user for existing user too
                    self.state.current_user = result.user
                    return f"이미 등록된 사용자: {result.user.name}"
            return "얼굴을 인식할 수 없습니다."
        except Exception as e:
            logger.error(f"Error registering face: {e}")
            return f"오류 발생: {str(e)}"
        finally:
            # Always clear the flag, even on error
            self.state.registration_in_progress = False

    async def process_voice(
        self, audio: Optional[Tuple[int, np.ndarray]]
    ) -> Tuple[str, str, Optional[bytes], str]:
        """
        음성 입력 처리

        AI 에이전트를 사용하여 음성 입력을 처리합니다:
        1. STT로 음성 -> 텍스트 변환
        2. AI 에이전트로 응답 생성 (Tool Use 포함)
        3. TTS로 응답 -> 음성 변환

        Args:
            audio: (샘플레이트, numpy 배열) 튜플

        Returns:
            Tuple[인식된 텍스트, AI 응답, 응답 오디오, 동작 상태]
        """
        if audio is None:
            return "", "", None, ""

        sample_rate, audio_data = audio
        action_status = ""

        try:
            # Speech to text
            transcription = await self.stt.transcribe(
                audio_data.astype(np.float32) / 32768.0,
                sample_rate=sample_rate,
            )

            if not transcription:
                return "", "음성을 인식할 수 없습니다.", None, ""

            # Use AI Agent for processing (handles both vision and robot actions)
            response, tool_results = await self.agent.chat(transcription)

            # Build action status from tool results
            if tool_results:
                action_status = " | ".join([f"{r.tool_name}: {r.result}" for r in tool_results])

            # Text to speech
            voice_id = self.state.current_voice_id or self.settings.default_voice_id
            audio_response = await self.tts.synthesize(response, voice_id=voice_id)

            return transcription, response, audio_response, action_status

        except Exception as e:
            logger.error(f"Error processing voice: {e}")
            return "", f"오류 발생: {str(e)}", None, ""

    async def process_text(self, text: str) -> Tuple[str, Optional[bytes], str]:
        """
        텍스트 입력 처리

        AI 에이전트를 사용하여 텍스트 입력을 처리합니다.
        로봇 동작, 비전 분석 등의 Tool Use가 자동으로 처리됩니다.

        Args:
            text: 사용자 입력 텍스트

        Returns:
            Tuple[AI 응답, 응답 오디오, 동작 상태]
        """
        if not text or not text.strip():
            return "", None, ""

        action_status = ""

        try:
            # Use AI Agent for processing (handles both vision and robot actions)
            response, tool_results = await self.agent.chat(text)

            # Build action status from tool results
            if tool_results:
                action_status = " | ".join([f"{r.tool_name}: {r.result}" for r in tool_results])

            # TTS
            voice_id = self.state.current_voice_id or self.settings.default_voice_id
            audio_response = await self.tts.synthesize(response, voice_id=voice_id)

            return response, audio_response, action_status

        except Exception as e:
            logger.error(f"Error processing text: {e}")
            return f"오류 발생: {str(e)}", None, ""

    async def clone_voice(
        self, audio: Optional[Tuple[int, np.ndarray]], voice_name: str
    ) -> str:
        """
        목소리 복제

        녹음된 오디오를 사용하여 사용자의 목소리를 복제합니다.
        ElevenLabs Voice Cloning API를 사용합니다.

        Args:
            audio: (샘플레이트, numpy 배열) 튜플
            voice_name: 복제할 목소리 이름

        Returns:
            복제 결과 메시지
        """
        if audio is None:
            return "녹음된 오디오가 없습니다."

        if not self.state.current_user:
            return "먼저 얼굴을 등록해주세요."

        sample_rate, audio_data = audio

        try:
            result = await self.voice_clone.clone_voice(
                user_id=self.state.current_user.id,
                audio_data=audio_data.astype(np.float32) / 32768.0,
                sample_rate=sample_rate,
                voice_name=voice_name or f"{self.state.current_user.name}의 목소리",
            )

            if result.success:
                self.state.current_voice_id = result.voice_id
                return f"목소리 복제 성공: {result.voice_name}"
            else:
                return f"목소리 복제 실패: {result.error}"

        except Exception as e:
            logger.error(f"Error cloning voice: {e}")
            return f"오류 발생: {str(e)}"

    def get_voices_with_info(self) -> list:
        """
        사용 가능한 목소리 목록 조회

        Returns:
            추천 VoiceInfo 객체 리스트
        """
        return self.tts.get_recommended_voices()

    def set_voice(self, voice_id: str) -> str:
        """
        현재 목소리 설정

        Args:
            voice_id: ElevenLabs 음성 ID

        Returns:
            변경 결과 메시지
        """
        if voice_id:
            self.state.current_voice_id = voice_id
            self.tts.set_voice(voice_id)
            # Find voice name
            voices = self.tts.get_recommended_voices()
            voice_name = next((v.name for v in voices if v.voice_id == voice_id), voice_id)
            return f"목소리 변경: {voice_name}"
        return ""

    def get_voice_description(self, voice_id: str) -> str:
        """
        목소리 설명 조회

        Args:
            voice_id: ElevenLabs 음성 ID

        Returns:
            목소리 설명 문자열 (이름, 설명, 언어 포함)
        """
        if not voice_id:
            return ""
        voices = self.tts.get_recommended_voices()
        voice = next((v for v in voices if v.voice_id == voice_id), None)
        if voice:
            return f"🎤 {voice.name}\n📝 {voice.description}\n🌐 {voice.language}"
        return ""

    async def preview_voice(self, voice_id: str) -> Optional[bytes]:
        """
        목소리 미리듣기

        선택한 목소리로 샘플 문장을 합성하여 반환합니다.

        Args:
            voice_id: 미리들을 음성 ID

        Returns:
            오디오 바이트 또는 None
        """
        if not voice_id:
            return None
        try:
            return await self.tts.preview_voice(voice_id)
        except Exception as e:
            logger.error(f"Error previewing voice: {e}")
            return None

    def set_emotion(self, emotion: str) -> str:
        """
        TTS 감정 수동 설정

        AI가 자동으로 설정하지만 수동으로도 변경 가능합니다.

        Args:
            emotion: 감정 이름 (happy, sad, excited 등)

        Returns:
            설정 결과 메시지
        """
        if emotion:
            self.tts.set_emotion(emotion)
            emotion_names = {
                "happy": "기쁨",
                "excited": "신남",
                "sad": "슬픔",
                "angry": "화남",
                "surprised": "놀람",
                "curious": "호기심",
                "loving": "다정함",
                "playful": "장난",
                "neutral": "중립",
            }
            return f"감정 설정: {emotion_names.get(emotion, emotion)}"
        return ""

    def get_robot_status(self) -> str:
        """
        로봇 연결 상태 조회

        Returns:
            연결 상태 메시지
        """
        if self.state.robot_connected:
            return "Reachy Mini 연결됨"
        elif REACHY_SDK_AVAILABLE:
            return "Reachy Mini 연결 안됨 (연결 버튼을 누르세요)"
        else:
            return "시뮬레이션 모드 (SDK 미설치)"

    def clear_conversation(self):
        """
        대화 기록 초기화

        AI 에이전트와 대화 엔진의 기록을 모두 지웁니다.
        """
        self.conversation.clear_history(self.state.conversation_context)
        self.agent.clear_history()  # Also clear agent history
        return "대화 기록이 초기화되었습니다."

    def start_head_tracking(self) -> str:
        """
        Head Tracking 모드 시작

        카메라에서 얼굴을 감지하여 로봇 머리가 따라가도록 합니다.
        Gradio 웹캠과 충돌하지 않도록 외부 카메라 모드를 사용합니다.

        Returns:
            시작 결과 메시지
        """
        if not self.state.robot_connected or not self.reachy:
            return "먼저 로봇에 연결하세요."

        if self.state.head_tracking_enabled:
            return "Head tracking이 이미 실행 중입니다."

        try:
            # Use external camera mode to avoid conflict with Gradio webcam
            self.head_tracker = HeadTracker(
                smoothing_factor=0.3,
                dead_zone=0.08,
                max_yaw=35.0,
                max_pitch=25.0,
                use_external_camera=True,  # Use frames from Gradio webcam
            )

            # Set robot control callback
            self.head_tracker.set_robot_callback(self.reachy.set_head_tracking)

            if self.head_tracker.start():
                self.state.head_tracking_enabled = True
                return "Head tracking 시작! 카메라에 얼굴이 보이면 로봇이 따라갑니다."
            else:
                return "Head tracking 시작 실패."

        except Exception as e:
            logger.error(f"Error starting head tracking: {e}")
            return f"오류: {str(e)}"

    def stop_head_tracking(self) -> str:
        """
        Head Tracking 모드 중지

        얼굴 추적을 중지하고 로봇 머리를 초기 위치로 복귀시킵니다.

        Returns:
            중지 결과 메시지
        """
        if not self.state.head_tracking_enabled:
            return "Head tracking이 실행 중이 아닙니다."

        if self.head_tracker:
            self.head_tracker.stop()
            self.head_tracker = None

        self.state.head_tracking_enabled = False
        self._tracking_frame = None

        # Reset robot head to center
        if self.reachy and self.state.robot_connected:
            self.reachy.reset()

        return "Head tracking 중지됨. 로봇이 초기 위치로 돌아갑니다."

    def get_tracking_frame(self) -> Optional[np.ndarray]:
        """
        현재 추적 프레임 조회

        Head Tracking 미리보기를 위한 오버레이 프레임을 반환합니다.

        Returns:
            추적 오버레이가 적용된 프레임 또는 None
        """
        return self._tracking_frame

    def get_tracking_status(self) -> str:
        """
        Head Tracking 상태 조회

        현재 추적 상태와 로봇 머리 각도를 반환합니다.

        Returns:
            추적 상태 문자열 (예: "추적중 | Yaw: 10.5° Pitch: 5.2°")
        """
        if not self.state.head_tracking_enabled:
            return "비활성"

        if self.head_tracker and self.head_tracker.is_tracking:
            yaw, pitch = self.head_tracker.get_current_angles()
            return f"추적중 | Yaw: {yaw:.1f}° Pitch: {pitch:.1f}°"
        else:
            return "얼굴 찾는 중..."


def create_app() -> gr.Blocks:
    """
    Gradio 앱 생성 및 구성

    Gradio Blocks 앱을 생성하고 UI 컴포넌트와 이벤트 핸들러를 구성합니다.

    UI 구성:
    - 왼쪽: 카메라 & 얼굴 인식
    - 가운데: 대화 (텍스트/음성)
    - 오른쪽: 로봇 제어 & 설정

    Returns:
        gr.Blocks: 구성된 Gradio 앱 인스턴스
    """
    app = GradioApp()

    with gr.Blocks(title="Reachy Mini AI Agent") as demo:
        gr.Markdown("# Reachy Mini AI Agent")
        gr.Markdown("얼굴 인식, 감정 분석, 음성 대화, 실제 로봇 제어 기능")

        with gr.Row():
            # Left column - Camera and Face Recognition
            with gr.Column(scale=1):
                gr.Markdown("## 카메라 & 얼굴 인식")
                camera = gr.Image(
                    label="카메라",
                    sources=["webcam"],
                    streaming=True,
                    type="numpy",
                )
                user_status = gr.Textbox(label="사용자 상태", interactive=False)
                emotion_status = gr.Textbox(label="감정 상태", interactive=False)

                with gr.Row():
                    name_input = gr.Textbox(
                        label="이름",
                        placeholder="새 사용자 이름 입력",
                    )
                    register_btn = gr.Button("얼굴 등록", variant="primary")
                register_result = gr.Textbox(label="등록 결과", interactive=False)

            # Middle column - Conversation
            with gr.Column(scale=1):
                gr.Markdown("## 대화")

                chatbot = gr.Chatbot(label="대화 기록", height=250)

                # 입력 방식 선택 (탭)
                with gr.Tabs():
                    # 텍스트 입력 탭 (기본)
                    with gr.Tab("⌨️ 텍스트"):
                        text_input = gr.Textbox(
                            label="메시지 입력",
                            placeholder="메시지를 입력하고 Enter를 누르세요...",
                            lines=2,
                        )
                        text_btn = gr.Button("전송", variant="primary")

                    # 음성 입력 탭
                    with gr.Tab("🎤 음성"):
                        conversation_status = gr.Textbox(
                            label="상태",
                            value="🟢 대기중 - 녹음 후 전송 버튼을 누르세요",
                            interactive=False,
                            lines=1,
                        )
                        audio_input = gr.Audio(
                            label="🎙️ 녹음하기",
                            sources=["microphone"],
                            type="numpy",
                            streaming=False,
                        )
                        voice_send_btn = gr.Button("🚀 음성 전송", variant="primary")
                        transcription = gr.Textbox(
                            label="인식된 텍스트",
                            interactive=False,
                            lines=1,
                        )

                # 공통 출력 영역
                audio_output = gr.Audio(
                    label="🔊 응답 음성",
                    autoplay=True,
                )

                with gr.Row():
                    clear_btn = gr.Button("🗑️ 대화 초기화", size="sm")

                action_result = gr.Textbox(
                    label="실행 결과",
                    interactive=False,
                    lines=1,
                )

            # Right column - Robot Control
            with gr.Column(scale=1):
                gr.Markdown("## 로봇 제어")

                robot_status = gr.Textbox(
                    label="로봇 상태",
                    value=app.get_robot_status(),
                    interactive=False,
                )

                with gr.Row():
                    connect_btn = gr.Button("로봇 연결", variant="primary")
                    disconnect_btn = gr.Button("연결 해제")

                gr.Markdown("### 얼굴 추적 (Head Tracking)")
                tracking_status = gr.Textbox(
                    label="추적 상태",
                    value="비활성",
                    interactive=False,
                )
                tracking_preview = gr.Image(
                    label="추적 미리보기",
                    height=200,
                )
                with gr.Row():
                    start_tracking_btn = gr.Button("추적 시작 👁️", variant="primary")
                    stop_tracking_btn = gr.Button("추적 중지")

                gr.Markdown("### 동작 버튼")
                with gr.Row():
                    dance_btn = gr.Button("춤추기 💃")
                    greet_btn = gr.Button("인사 🙇")
                with gr.Row():
                    nod_btn = gr.Button("끄덕 (네)")
                    shake_btn = gr.Button("젓기 (아니)")
                with gr.Row():
                    happy_btn = gr.Button("기쁨 😊")
                    sad_btn = gr.Button("슬픔 😢")
                with gr.Row():
                    surprised_btn = gr.Button("놀람 😮")
                    reset_btn = gr.Button("리셋")

                gr.Markdown("### 목소리 설정")
                voice_dropdown = gr.Dropdown(
                    label="목소리 선택",
                    choices=[],
                    interactive=True,
                    info="감정 표현이 풍부한 목소리를 선택하세요",
                )
                voice_description = gr.Textbox(
                    label="목소리 설명",
                    interactive=False,
                    lines=2,
                )
                with gr.Row():
                    preview_voice_btn = gr.Button("미리듣기 🔊", variant="secondary")
                    refresh_voices_btn = gr.Button("새로고침")
                voice_preview_audio = gr.Audio(
                    label="미리듣기",
                    autoplay=True,
                    visible=True,
                )

                gr.Markdown("### 감정 설정 (수동)")
                emotion_dropdown = gr.Dropdown(
                    label="음성 감정",
                    choices=[
                        ("😊 기쁨 (Happy)", "happy"),
                        ("🎉 신남 (Excited)", "excited"),
                        ("😢 슬픔 (Sad)", "sad"),
                        ("😠 화남 (Angry)", "angry"),
                        ("😲 놀람 (Surprised)", "surprised"),
                        ("🤔 호기심 (Curious)", "curious"),
                        ("💕 다정함 (Loving)", "loving"),
                        ("😜 장난 (Playful)", "playful"),
                        ("😐 중립 (Neutral)", "neutral"),
                    ],
                    value="neutral",
                    interactive=True,
                    info="AI가 자동 선택하지만 수동으로 변경 가능",
                )

                gr.Markdown("### 목소리 복제")
                clone_audio = gr.Audio(
                    label="샘플 녹음 (30초 이상)",
                    sources=["microphone"],
                    type="numpy",
                )
                clone_name = gr.Textbox(label="목소리 이름", placeholder="이름 입력")
                clone_btn = gr.Button("목소리 복제")
                clone_result = gr.Textbox(label="복제 결과", interactive=False)

        # Event handlers
        async def process_frame_wrapper(frame):
            user, emotion, action = await app.process_frame(frame)
            return user, emotion, action

        async def register_face_wrapper(frame, name):
            result = await app.register_face(frame, name)
            return result

        async def process_voice_wrapper(audio, history):
            """음성 입력 처리 - 버튼 클릭시 호출"""
            if audio is None:
                return (
                    "⚠️ 먼저 녹음해주세요",
                    "",
                    history,
                    None,
                    ""
                )

            # 처리 시작
            try:
                trans, resp, audio_resp, action_stat = await app.process_voice(audio)

                if resp:
                    history = history or []
                    history.append({"role": "user", "content": trans})
                    history.append({"role": "assistant", "content": resp})
                    status = "🟢 대화 완료 - 다시 녹음하세요"
                else:
                    status = "⚠️ 음성을 인식하지 못했어요"
                    trans = ""

                return status, trans, history, audio_resp, action_stat
            except Exception as e:
                logger.error(f"Error in voice processing: {e}")
                return "❌ 오류 발생", "", history, None, str(e)

        async def process_text_wrapper(text, history):
            if not text.strip():
                return "", history, None, ""
            resp, audio_resp, action_stat = await app.process_text(text)
            if resp:
                history = history or []
                history.append({"role": "user", "content": text})
                history.append({"role": "assistant", "content": resp})
            return "", history, audio_resp, action_stat

        def get_voices_wrapper():
            voices = app.get_voices_with_info()
            choices = [(f"{v.name} - {v.description[:20]}...", v.voice_id) for v in voices]
            return gr.Dropdown(choices=choices)

        def update_voice_description(voice_id):
            return app.get_voice_description(voice_id)

        async def preview_voice_wrapper(voice_id):
            if not voice_id:
                return None
            audio_bytes = await app.preview_voice(voice_id)
            return audio_bytes

        def set_emotion_wrapper(emotion):
            return app.set_emotion(emotion)

        async def clone_voice_wrapper(audio, name):
            result = await app.clone_voice(audio, name)
            return result

        # Connect events
        camera.stream(
            process_frame_wrapper,
            inputs=[camera],
            outputs=[user_status, emotion_status, action_result],
        )

        register_btn.click(
            register_face_wrapper,
            inputs=[camera, name_input],
            outputs=[register_result],
        )

        # 음성 입력 - 버튼 클릭으로 처리
        voice_send_btn.click(
            process_voice_wrapper,
            inputs=[audio_input, chatbot],
            outputs=[conversation_status, transcription, chatbot, audio_output, action_result],
        )

        # 텍스트 입력
        text_btn.click(
            process_text_wrapper,
            inputs=[text_input, chatbot],
            outputs=[text_input, chatbot, audio_output, action_result],
        )

        text_input.submit(
            process_text_wrapper,
            inputs=[text_input, chatbot],
            outputs=[text_input, chatbot, audio_output, action_result],
        )

        # Robot control events
        connect_btn.click(
            lambda: (app.connect_robot(), app.get_robot_status()),
            outputs=[action_result, robot_status],
        )

        disconnect_btn.click(
            lambda: (app.disconnect_robot(), app.get_robot_status()),
            outputs=[action_result, robot_status],
        )

        # Head tracking events
        def update_tracking():
            frame = app.get_tracking_frame()
            status = app.get_tracking_status()
            return frame, status

        start_tracking_btn.click(
            app.start_head_tracking,
            outputs=[action_result],
        )

        stop_tracking_btn.click(
            app.stop_head_tracking,
            outputs=[action_result],
        )

        # Timer to update tracking preview (낮은 빈도로 성능 개선)
        tracking_timer = gr.Timer(0.5)  # 2Hz update
        tracking_timer.tick(
            update_tracking,
            outputs=[tracking_preview, tracking_status],
        )

        # Action buttons
        dance_btn.click(lambda: app.execute_action("dance"), outputs=[action_result])
        greet_btn.click(lambda: app.execute_action("greet"), outputs=[action_result])
        nod_btn.click(lambda: app.execute_action("nod"), outputs=[action_result])
        shake_btn.click(lambda: app.execute_action("shake"), outputs=[action_result])
        happy_btn.click(lambda: app.execute_action("happy"), outputs=[action_result])
        sad_btn.click(lambda: app.execute_action("sad"), outputs=[action_result])
        surprised_btn.click(lambda: app.execute_action("surprised"), outputs=[action_result])
        reset_btn.click(lambda: app.execute_action("reset"), outputs=[action_result])

        # Voice events
        refresh_voices_btn.click(get_voices_wrapper, outputs=[voice_dropdown])

        voice_dropdown.change(
            lambda x: (app.set_voice(x), app.get_voice_description(x)),
            inputs=[voice_dropdown],
            outputs=[action_result, voice_description],
        )

        preview_voice_btn.click(
            preview_voice_wrapper,
            inputs=[voice_dropdown],
            outputs=[voice_preview_audio],
        )

        emotion_dropdown.change(
            set_emotion_wrapper,
            inputs=[emotion_dropdown],
            outputs=[action_result],
        )

        clone_btn.click(
            clone_voice_wrapper,
            inputs=[clone_audio, clone_name],
            outputs=[clone_result],
        )

        clear_btn.click(
            lambda: (app.clear_conversation(), []),
            outputs=[action_result, chatbot],
        )

        # Load voices on startup
        demo.load(get_voices_wrapper, outputs=[voice_dropdown])

    return demo
