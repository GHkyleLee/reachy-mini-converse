"""Parse action commands from conversation text."""

import re
import logging
from typing import Optional, Tuple, List
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ActionCommand:
    """Parsed action command."""
    action: str
    params: dict


# 동작 키워드 매핑 (한국어 + 영어)
ACTION_KEYWORDS = {
    # 춤
    "dance": ["춤", "춤춰", "춤추다", "댄스", "dance", "dancing", "춤을 춰", "춤 춰봐", "춤춰봐"],
    # 인사
    "greet": ["인사", "인사해", "안녕", "hello", "hi", "greet", "greeting", "bow", "인사해봐", "인사 해"],
    # 끄덕임 (네)
    "nod": ["끄덕", "끄덕여", "네", "응", "yes", "nod", "nodding", "끄덕끄덕", "끄덕여봐"],
    # 고개 젓기 (아니)
    "shake": ["고개 저어", "아니", "싫어", "no", "shake", "젓다", "고개젓", "저어", "고개를 저어"],
    # 일어나기
    "wake_up": ["일어나", "wake up", "깨어나", "기상", "일어나봐"],
    # 잠자기
    "sleep": ["자", "잠", "sleep", "잠자", "잠들어", "자봐"],
    # 기쁨
    "happy": ["기뻐", "행복", "신나", "happy", "joy", "기뻐해", "신나게"],
    # 슬픔
    "sad": ["슬퍼", "우울", "sad", "슬퍼해", "슬픈"],
    # 놀람
    "surprised": ["놀라", "깜짝", "surprised", "놀랐", "놀라봐"],
    # 리셋
    "reset": ["리셋", "reset", "초기화", "원위치"],
}


def parse_action_from_text(text: str) -> Optional[ActionCommand]:
    """Parse action command from text.

    Args:
        text: Input text to parse

    Returns:
        ActionCommand if action found, None otherwise
    """
    text_lower = text.lower()

    for action, keywords in ACTION_KEYWORDS.items():
        for keyword in keywords:
            if keyword in text_lower:
                logger.info(f"Detected action: {action} (keyword: {keyword})")
                return ActionCommand(action=action, params={})

    return None


def parse_actions_from_text(text: str) -> List[ActionCommand]:
    """Parse multiple action commands from text.

    Args:
        text: Input text to parse

    Returns:
        List of ActionCommands
    """
    actions = []
    text_lower = text.lower()

    for action, keywords in ACTION_KEYWORDS.items():
        for keyword in keywords:
            if keyword in text_lower:
                actions.append(ActionCommand(action=action, params={}))
                break  # 같은 액션은 한 번만

    return actions


# GPT가 동작을 트리거하도록 하는 시스템 프롬프트 추가
ACTION_SYSTEM_PROMPT = """
당신은 동작을 수행할 수 있는 로봇입니다. 사용자가 특정 동작을 요청하면 응답에 [ACTION:동작이름]을 포함하세요.

사용 가능한 동작:
- [ACTION:dance] - 춤추기
- [ACTION:greet] - 인사하기 (고개 숙이기)
- [ACTION:nod] - 끄덕이기 (네)
- [ACTION:shake] - 고개 젓기 (아니오)
- [ACTION:happy] - 기쁜 표현
- [ACTION:sad] - 슬픈 표현
- [ACTION:surprised] - 놀란 표현
- [ACTION:wake_up] - 일어나기
- [ACTION:sleep] - 잠자기

예시:
- 사용자: "춤춰봐"
- 응답: "네! 신나게 춤춰볼게요! [ACTION:dance]"

- 사용자: "인사해"
- 응답: "안녕하세요! 반갑습니다! [ACTION:greet]"

동작 요청이 아닌 일반 대화에서는 [ACTION:] 태그를 사용하지 마세요.
"""


def extract_action_tags(text: str) -> Tuple[str, List[str]]:
    """Extract [ACTION:xxx] tags from text.

    Args:
        text: Text containing action tags

    Returns:
        Tuple of (text without tags, list of actions)
    """
    pattern = r'\[ACTION:(\w+)\]'
    actions = re.findall(pattern, text)

    # 태그 제거
    clean_text = re.sub(pattern, '', text).strip()

    return clean_text, actions
