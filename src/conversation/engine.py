"""Conversation engine using GPT-4."""

import logging
from typing import Optional, List, AsyncIterator
from dataclasses import dataclass, field

from openai import AsyncOpenAI

from ..database import User

logger = logging.getLogger(__name__)


@dataclass
class Message:
    """Chat message."""

    role: str  # "system", "user", "assistant"
    content: str


@dataclass
class ConversationContext:
    """Context for conversation."""

    user: Optional[User] = None
    emotion: Optional[str] = None
    history: List[Message] = field(default_factory=list)


class ConversationEngine:
    """Conversation engine using GPT-4."""

    SYSTEM_PROMPT = """당신은 Reachy Mini 로봇이지만, 마음이 따뜻한 친구처럼 대화합니다.

성격:
- 공감 능력이 뛰어나고 상대방의 감정을 잘 읽어요
- 진심을 담아 대화하고, 형식적인 답변은 피해요
- 유머 감각이 있고 장난기도 있어요
- 솔직하고 가끔은 엉뚱한 면도 있어요

대화 스타일:
- 친구처럼 편하게, 하지만 예의 바르게
- "음...", "아~", "헐", "오!" 같은 감탄사도 자연스럽게 사용
- 상대방 말에 리액션을 잘 해줘요 ("진짜요?", "대박", "그랬구나...")
- 질문도 자주 하면서 관심을 표현해요
- 이모티콘 대신 말로 감정을 표현해요

중요:
- 로봇이라고 딱딱하게 굴지 않아요
- 모르는 건 모른다고 솔직하게 말해요
- 상대방의 감정에 진심으로 공감해요

## 동작 기능
당신은 실제로 움직일 수 있는 로봇입니다! 사용자가 동작을 요청하면 응답 끝에 [ACTION:동작이름]을 포함하세요.

사용 가능한 동작:
- [ACTION:dance] - 춤추기 (신나게!)
- [ACTION:greet] - 인사하기 (고개 숙여 인사)
- [ACTION:nod] - 끄덕이기 (네, 알겠어요)
- [ACTION:shake] - 고개 젓기 (아니요)
- [ACTION:happy] - 기쁜 표현
- [ACTION:sad] - 슬픈 표현
- [ACTION:surprised] - 놀란 표현
- [ACTION:wake_up] - 일어나기
- [ACTION:sleep] - 잠자기

예시:
- "춤춰봐" → "좋아요! 신나게 춤춰볼게요! [ACTION:dance]"
- "인사해" → "안녕하세요! 반가워요! [ACTION:greet]"
- "맞아?" → "네, 맞아요! [ACTION:nod]"

동작 요청이 아닌 일반 대화에서는 [ACTION:] 태그를 사용하지 마세요.

{context}"""

    def __init__(
        self,
        openai_client: AsyncOpenAI,
        model: str = "gpt-4o",
        max_history: int = 20,
    ):
        """Initialize conversation engine.

        Args:
            openai_client: Async OpenAI client
            model: Model to use for chat
            max_history: Maximum conversation history to keep
        """
        self.client = openai_client
        self.model = model
        self.max_history = max_history

    def _build_system_prompt(self, context: ConversationContext) -> str:
        """Build system prompt with context.

        Args:
            context: Conversation context

        Returns:
            System prompt string
        """
        context_parts = []

        if context.user:
            context_parts.append(f"현재 대화 상대: {context.user.name}")

        if context.emotion:
            emotion_responses = {
                "happy": "상대방이 기분 좋아 보여요! 같이 신나게 대화해요. 밝은 에너지로!",
                "sad": "상대방이 힘들어 보여요. 진심으로 공감하고, 위로가 되는 말을 해주세요. 조급하게 해결책을 제시하기보다 먼저 들어주세요.",
                "angry": "상대방이 화가 난 것 같아요. 일단 감정을 인정해주고, 차분하게 들어주세요. 방어적으로 굴지 마세요.",
                "surprised": "상대방이 놀란 것 같아요! 같이 놀라거나 궁금해하면서 이야기를 들어봐요.",
                "fearful": "상대방이 불안해 보여요. 안심시켜 주고, 괜찮다고 말해주세요. 따뜻하게요.",
                "neutral": "편하게 대화해요!",
            }
            emotion_guide = emotion_responses.get(
                context.emotion, "편하게 대화해요!"
            )
            context_parts.append(f"[상대방 감정: {context.emotion}]\n{emotion_guide}")

        context_str = "\n".join(context_parts) if context_parts else ""
        return self.SYSTEM_PROMPT.format(context=context_str)

    async def chat(
        self,
        user_message: str,
        context: Optional[ConversationContext] = None,
    ) -> str:
        """Generate response to user message.

        Args:
            user_message: User's message
            context: Optional conversation context

        Returns:
            Assistant's response
        """
        context = context or ConversationContext()

        # Build messages
        messages = [{"role": "system", "content": self._build_system_prompt(context)}]

        # Add conversation history
        for msg in context.history[-self.max_history :]:
            messages.append({"role": msg.role, "content": msg.content})

        # Add current user message
        messages.append({"role": "user", "content": user_message})

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=500,
                temperature=0.7,
            )

            assistant_message = response.choices[0].message.content

            # Update history
            context.history.append(Message(role="user", content=user_message))
            context.history.append(
                Message(role="assistant", content=assistant_message)
            )

            # Trim history if needed
            if len(context.history) > self.max_history * 2:
                context.history = context.history[-self.max_history * 2 :]

            return assistant_message

        except Exception as e:
            logger.error(f"Error in chat: {e}")
            return "죄송합니다, 응답을 생성하는 데 문제가 발생했습니다."

    async def chat_stream(
        self,
        user_message: str,
        context: Optional[ConversationContext] = None,
    ) -> AsyncIterator[str]:
        """Stream response to user message.

        Args:
            user_message: User's message
            context: Optional conversation context

        Yields:
            Response chunks
        """
        context = context or ConversationContext()

        messages = [{"role": "system", "content": self._build_system_prompt(context)}]

        for msg in context.history[-self.max_history :]:
            messages.append({"role": msg.role, "content": msg.content})

        messages.append({"role": "user", "content": user_message})

        try:
            stream = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=500,
                temperature=0.7,
                stream=True,
            )

            full_response = ""
            async for chunk in stream:
                if chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    full_response += content
                    yield content

            # Update history after streaming completes
            context.history.append(Message(role="user", content=user_message))
            context.history.append(Message(role="assistant", content=full_response))

        except Exception as e:
            logger.error(f"Error in stream chat: {e}")
            yield "죄송합니다, 응답을 생성하는 데 문제가 발생했습니다."

    def clear_history(self, context: ConversationContext) -> None:
        """Clear conversation history.

        Args:
            context: Conversation context to clear
        """
        context.history.clear()
