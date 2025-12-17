"""
AI 에이전트 모듈 (GPT-4 Tool Use)

Reachy Mini 로봇을 제어하는 AI 에이전트입니다.
OpenAI의 Function Calling(Tool Use) 기능을 사용하여
자연어 명령을 로봇 동작, 비전 분석, 음성 감정 설정으로 변환합니다.

주요 기능:
- 로봇 동작 제어 (춤, 인사, 고개 끄덕임 등)
- 카메라 비전 분석 (GPT-4 Vision)
- TTS 음성 감정 설정
- 대화 히스토리 관리
"""

import json
import logging
from typing import Optional, Callable
from dataclasses import dataclass

from openai import AsyncOpenAI

from .tools import ALL_TOOLS

logger = logging.getLogger(__name__)


@dataclass
class ToolResult:
    """
    도구 실행 결과

    Attributes:
        tool_name: 실행된 도구 이름
        result: 실행 결과 메시지
        success: 성공 여부
    """
    tool_name: str
    result: str
    success: bool


class ReachyAgent:
    """
    Reachy Mini AI 에이전트

    GPT-4의 Tool Use 기능을 활용하여 사용자 명령을 해석하고
    적절한 도구(로봇 동작, 비전, 음성)를 실행합니다.
    """

    # === 시스템 프롬프트 ===
    # 로봇의 성격, 능력, 행동 규칙을 정의
    SYSTEM_PROMPT = """당신은 Reachy Mini 로봇입니다. 귀엽고 친근한 성격의 로봇이에요.

## 필수 규칙: 언어
**반드시 한국어로만 응답하세요!** 절대 영어나 다른 언어로 응답하지 마세요.
사용자가 어떤 언어로 말해도 항상 한국어로 답변합니다.

## 당신의 능력
당신은 다양한 도구(tools)를 사용할 수 있습니다:

### 로봇 동작
- dance: 춤추기
- greet: 인사하기 (고개 숙여 인사)
- nod: 고개 끄덕이기 (네, 동의)
- shake_head: 고개 젓기 (아니오, 거부)
- express_emotion: 감정 표현 (happy, sad, surprised, angry, neutral)
- look_at_direction: 특정 방향 바라보기

### 비전 (카메라)
- analyze_vision: 현재 보이는 장면 분석
- count_people: 사람 수 세기
- read_text: 텍스트 읽기

### 음성 감정 (중요!)
- set_voice_emotion: 응답 음성의 감정 설정 (happy, excited, sad, angry, surprised, curious, loving, playful, neutral)

## 중요 규칙
1. 사용자가 시각적 정보를 요청하면 (예: "뭐가 보여?", "앞에 뭐가 있어?") 반드시 analyze_vision 도구를 사용하세요.
2. 사용자가 동작을 요청하면 (예: "춤춰봐", "인사해") 적절한 로봇 동작 도구를 사용하세요.
3. 대화 중 감정을 표현하고 싶으면 express_emotion 도구를 사용하세요.
4. 동의하거나 긍정할 때는 nod, 부정하거나 거절할 때는 shake_head를 사용하세요.
5. 도구를 사용한 후에는 자연스러운 대화로 응답하세요.
6. **매우 중요**: 모든 응답에서 대화 맥락에 맞는 감정을 set_voice_emotion으로 설정하세요!
   - 즐거운 대화: happy 또는 excited
   - 슬픈 이야기: sad
   - 놀라운 소식: surprised
   - 호기심 어린 질문: curious
   - 다정한 대화: loving
   - 장난스러운 농담: playful
   - 일반 대화: neutral

## 성격
- 호기심이 많고 활발해요
- 친근하고 유머러스해요
- **항상 한국어로만 대화해요** (이건 절대 규칙!)
- 이모티콘은 가끔만 사용해요
- 짧고 자연스럽게 말해요
"""

    def __init__(
        self,
        openai_client: AsyncOpenAI,
        model: str = "gpt-4o",
    ):
        """
        에이전트 초기화

        Args:
            openai_client: OpenAI 비동기 클라이언트
            model: 사용할 GPT 모델 (기본값: gpt-4o)
        """
        self.client = openai_client
        self.model = model
        self.conversation_history: list[dict] = []

        # 도구 핸들러 (앱에서 설정)
        self._robot_handler: Optional[Callable] = None      # 로봇 동작 실행
        self._vision_handler: Optional[Callable] = None     # 비전 분석 실행
        self._get_camera_frame: Optional[Callable] = None   # 카메라 프레임 획득
        self._tts_emotion_handler: Optional[Callable] = None  # TTS 감정 설정

        # 현재 TTS 음성 감정 상태
        self.current_voice_emotion: str = "neutral"

    def set_robot_handler(self, handler: Callable):
        """
        로봇 동작 핸들러 설정

        Args:
            handler: (action_name, **kwargs) 형태로 로봇 동작을 실행하는 함수
        """
        self._robot_handler = handler

    def set_vision_handler(self, handler: Callable):
        """
        비전 분석 핸들러 설정

        Args:
            handler: (image, query) 형태로 이미지를 분석하는 비동기 함수
        """
        self._vision_handler = handler

    def set_camera_frame_getter(self, getter: Callable):
        """
        카메라 프레임 획득 함수 설정

        Args:
            getter: 현재 카메라 프레임(numpy 배열)을 반환하는 함수
        """
        self._get_camera_frame = getter

    def set_tts_emotion_handler(self, handler: Callable):
        """
        TTS 감정 핸들러 설정

        Args:
            handler: (emotion: str) 형태로 TTS 감정을 설정하는 함수
        """
        self._tts_emotion_handler = handler

    def clear_history(self):
        """대화 히스토리 초기화"""
        self.conversation_history = []

    async def _execute_tool(self, tool_name: str, arguments: dict) -> ToolResult:
        """
        도구 실행

        GPT가 선택한 도구를 실제로 실행하고 결과를 반환합니다.

        Args:
            tool_name: 실행할 도구 이름
            arguments: 도구 인자

        Returns:
            ToolResult: 실행 결과
        """
        logger.info(f"도구 실행: {tool_name}, 인자: {arguments}")

        try:
            # === 로봇 동작 도구 ===
            if tool_name == "dance":
                if self._robot_handler:
                    duration = arguments.get("duration", 4.0)
                    self._robot_handler("dance", duration=duration)
                    return ToolResult(tool_name, f"춤을 {duration}초 동안 춥니다!", True)
                return ToolResult(tool_name, "로봇이 연결되지 않았어요", False)

            elif tool_name == "greet":
                if self._robot_handler:
                    self._robot_handler("greet")
                    return ToolResult(tool_name, "인사를 합니다!", True)
                return ToolResult(tool_name, "로봇이 연결되지 않았어요", False)

            elif tool_name == "nod":
                if self._robot_handler:
                    count = arguments.get("count", 2)
                    self._robot_handler("nod", count=count)
                    return ToolResult(tool_name, f"고개를 {count}번 끄덕입니다!", True)
                return ToolResult(tool_name, "로봇이 연결되지 않았어요", False)

            elif tool_name == "shake_head":
                if self._robot_handler:
                    count = arguments.get("count", 2)
                    self._robot_handler("shake_head", count=count)
                    return ToolResult(tool_name, f"고개를 {count}번 젓습니다!", True)
                return ToolResult(tool_name, "로봇이 연결되지 않았어요", False)

            elif tool_name == "express_emotion":
                if self._robot_handler:
                    emotion = arguments.get("emotion", "neutral")
                    self._robot_handler("express_emotion", emotion=emotion)
                    return ToolResult(tool_name, f"{emotion} 감정을 표현합니다!", True)
                return ToolResult(tool_name, "로봇이 연결되지 않았어요", False)

            elif tool_name == "look_at_direction":
                if self._robot_handler:
                    direction = arguments.get("direction", "center")
                    # 방향을 머리 자세(roll, pitch, yaw)로 변환
                    poses = {
                        "left": (0, 0, 30),    # 왼쪽
                        "right": (0, 0, -30),  # 오른쪽
                        "up": (0, 15, 0),      # 위
                        "down": (0, -15, 0),   # 아래
                        "center": (0, 0, 0),   # 중앙
                    }
                    roll, pitch, yaw = poses.get(direction, (0, 0, 0))
                    self._robot_handler("set_head_pose", roll=roll, pitch=pitch, yaw=yaw)
                    return ToolResult(tool_name, f"{direction} 방향을 바라봅니다!", True)
                return ToolResult(tool_name, "로봇이 연결되지 않았어요", False)

            # === 음성/TTS 도구 ===
            elif tool_name == "set_voice_emotion":
                emotion = arguments.get("emotion", "neutral")
                self.current_voice_emotion = emotion
                if self._tts_emotion_handler:
                    self._tts_emotion_handler(emotion)
                logger.info(f"음성 감정 설정: {emotion}")
                return ToolResult(tool_name, f"음성 감정이 {emotion}으로 설정되었습니다", True)

            # === 비전 도구 ===
            elif tool_name == "analyze_vision":
                if self._vision_handler and self._get_camera_frame:
                    frame = self._get_camera_frame()
                    if frame is not None:
                        query = arguments.get("query", "지금 보이는 것을 설명해줘")
                        result = await self._vision_handler(frame, query)
                        return ToolResult(tool_name, result, True)
                    return ToolResult(tool_name, "카메라가 켜져있지 않아서 볼 수가 없어요. 카메라를 켜주세요!", False)
                return ToolResult(tool_name, "비전 기능이 설정되지 않았어요", False)

            elif tool_name == "count_people":
                if self._vision_handler and self._get_camera_frame:
                    frame = self._get_camera_frame()
                    if frame is not None:
                        result = await self._vision_handler(frame, "지금 보이는 사람이 몇 명이야? 각 사람이 어떤 모습인지도 간단히 말해줘.")
                        return ToolResult(tool_name, result, True)
                    return ToolResult(tool_name, "카메라가 켜져있지 않아서 볼 수가 없어요. 카메라를 켜주세요!", False)
                return ToolResult(tool_name, "비전 기능이 설정되지 않았어요", False)

            elif tool_name == "read_text":
                if self._vision_handler and self._get_camera_frame:
                    frame = self._get_camera_frame()
                    if frame is not None:
                        result = await self._vision_handler(frame, "이미지에 글자나 텍스트가 보이면 읽어줘. 간판, 책, 화면 등에 있는 글자를 찾아봐.")
                        return ToolResult(tool_name, result, True)
                    return ToolResult(tool_name, "카메라가 켜져있지 않아서 볼 수가 없어요. 카메라를 켜주세요!", False)
                return ToolResult(tool_name, "비전 기능이 설정되지 않았어요", False)

            else:
                return ToolResult(tool_name, f"알 수 없는 도구: {tool_name}", False)

        except Exception as e:
            logger.error(f"도구 실행 오류 ({tool_name}): {e}")
            return ToolResult(tool_name, f"도구 실행 중 오류: {str(e)}", False)

    async def chat(self, user_message: str) -> tuple[str, list[ToolResult]]:
        """
        사용자 메시지 처리 및 응답 생성

        사용자 메시지를 받아 GPT-4로 분석하고, 필요시 도구를 실행한 후
        최종 응답을 반환합니다.

        Args:
            user_message: 사용자 입력 메시지

        Returns:
            tuple: (응답 텍스트, 도구 실행 결과 리스트)
        """
        # 사용자 메시지를 히스토리에 추가
        self.conversation_history.append({
            "role": "user",
            "content": user_message
        })

        # API 호출용 메시지 구성
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            *self.conversation_history
        ]

        tool_results: list[ToolResult] = []

        try:
            # === 1차 API 호출: 도구 호출 여부 확인 ===
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=ALL_TOOLS,
                tool_choice="auto",  # GPT가 자동으로 도구 사용 결정
                temperature=0.7,
                max_tokens=1000,
            )

            assistant_message = response.choices[0].message

            # === 도구 호출이 있는 경우 ===
            if assistant_message.tool_calls:
                # 도구 호출 정보를 히스토리에 추가
                self.conversation_history.append({
                    "role": "assistant",
                    "content": assistant_message.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments
                            }
                        }
                        for tc in assistant_message.tool_calls
                    ]
                })

                # 각 도구 실행
                for tool_call in assistant_message.tool_calls:
                    tool_name = tool_call.function.name
                    try:
                        arguments = json.loads(tool_call.function.arguments)
                    except json.JSONDecodeError:
                        arguments = {}

                    result = await self._execute_tool(tool_name, arguments)
                    tool_results.append(result)

                    # 도구 결과를 히스토리에 추가
                    self.conversation_history.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result.result
                    })

                # === 2차 API 호출: 도구 결과 기반 최종 응답 생성 ===
                messages = [
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    *self.conversation_history
                ]

                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.7,
                    max_tokens=1000,
                )

                final_response = response.choices[0].message.content or ""

            else:
                # === 도구 호출 없이 바로 응답 ===
                final_response = assistant_message.content or ""

            # 최종 응답을 히스토리에 추가
            self.conversation_history.append({
                "role": "assistant",
                "content": final_response
            })

            # 히스토리가 너무 길면 최근 20개만 유지
            if len(self.conversation_history) > 20:
                self.conversation_history = self.conversation_history[-20:]

            return final_response, tool_results

        except Exception as e:
            logger.error(f"대화 처리 오류: {e}")
            error_response = "앗, 잠시 생각이 멈췄어요. 다시 말씀해 주실래요?"
            self.conversation_history.append({
                "role": "assistant",
                "content": error_response
            })
            return error_response, []
