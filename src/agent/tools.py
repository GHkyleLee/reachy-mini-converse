"""
OpenAI Function Calling 도구 정의

GPT-4가 사용할 수 있는 도구(함수)들을 정의합니다.
각 도구는 OpenAI API의 Function Calling 스펙에 맞춰 정의됩니다.

도구 카테고리:
1. ROBOT_TOOLS: 로봇 동작 제어 (춤, 인사, 고개 움직임 등)
2. VOICE_TOOLS: TTS 음성 감정 설정
3. VISION_TOOLS: 카메라 비전 분석
"""

# === 로봇 동작 도구 ===
ROBOT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "dance",
            "description": "로봇이 춤을 춥니다. 신나는 음악이나 즐거운 상황에서 사용하세요.",
            "parameters": {
                "type": "object",
                "properties": {
                    "duration": {
                        "type": "number",
                        "description": "춤추는 시간(초). 기본값 4초.",
                        "default": 4.0
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "greet",
            "description": "로봇이 인사합니다 (고개 숙여 인사). 처음 만났을 때나 환영할 때 사용하세요.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "nod",
            "description": "로봇이 고개를 끄덕입니다 (네, 동의). 긍정적인 반응이나 동의할 때 사용하세요.",
            "parameters": {
                "type": "object",
                "properties": {
                    "count": {
                        "type": "integer",
                        "description": "끄덕이는 횟수. 기본값 2회.",
                        "default": 2
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "shake_head",
            "description": "로봇이 고개를 젓습니다 (아니오, 거부). 부정적인 반응이나 거절할 때 사용하세요.",
            "parameters": {
                "type": "object",
                "properties": {
                    "count": {
                        "type": "integer",
                        "description": "고개 젓는 횟수. 기본값 2회.",
                        "default": 2
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "express_emotion",
            "description": "로봇이 감정을 표현합니다. 대화 내용에 맞는 감정을 표현할 때 사용하세요.",
            "parameters": {
                "type": "object",
                "properties": {
                    "emotion": {
                        "type": "string",
                        "enum": ["happy", "sad", "surprised", "angry", "neutral"],
                        "description": "표현할 감정: happy(기쁨), sad(슬픔), surprised(놀람), angry(화남), neutral(중립)"
                    }
                },
                "required": ["emotion"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "look_at_direction",
            "description": "로봇이 특정 방향을 바라봅니다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {
                        "type": "string",
                        "enum": ["left", "right", "up", "down", "center"],
                        "description": "바라볼 방향: left(왼쪽), right(오른쪽), up(위), down(아래), center(중앙)"
                    }
                },
                "required": ["direction"]
            }
        }
    }
]

# === 음성/TTS 도구 ===
VOICE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "set_voice_emotion",
            "description": "응답의 음성 감정을 설정합니다. 대화 내용에 맞는 감정으로 TTS 목소리를 변경합니다. 매번 응답할 때 대화 맥락에 맞는 감정을 설정하세요.",
            "parameters": {
                "type": "object",
                "properties": {
                    "emotion": {
                        "type": "string",
                        "enum": ["happy", "excited", "sad", "angry", "surprised", "fearful", "curious", "loving", "playful", "neutral"],
                        "description": "설정할 감정: happy(기쁨), excited(신남), sad(슬픔), angry(화남), surprised(놀람), fearful(불안), curious(호기심), loving(다정함), playful(장난스러움), neutral(중립)"
                    }
                },
                "required": ["emotion"]
            }
        }
    },
]

# === 비전 도구 ===
VISION_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "analyze_vision",
            "description": "카메라로 현재 보이는 장면을 분석합니다. 사용자가 '뭐가 보여?', '앞에 뭐가 있어?', '지금 뭐 보여?' 등 시각적 정보를 요청할 때 사용하세요.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "사용자의 질문 또는 분석 요청 내용"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "count_people",
            "description": "카메라에 보이는 사람 수를 셉니다. '몇 명이야?', '사람이 몇 명 보여?' 등의 질문에 사용하세요.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_text",
            "description": "카메라에 보이는 텍스트를 읽습니다. 간판, 책, 화면 등의 글자를 읽을 때 사용하세요.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    }
]

# === 전체 도구 목록 ===
# 모든 도구를 하나의 리스트로 결합
ALL_TOOLS = ROBOT_TOOLS + VOICE_TOOLS + VISION_TOOLS
