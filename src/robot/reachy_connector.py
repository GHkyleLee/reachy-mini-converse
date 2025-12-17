"""
Reachy Mini SDK 커넥터 모듈

Reachy Mini 로봇 또는 MuJoCo 시뮬레이터와의 연결을 관리합니다.
다양한 동작(춤, 인사, 고개 끄덕임 등)을 제공하고 Head Tracking을 지원합니다.

주요 기능:
- 로봇/시뮬레이터 연결 관리
- 사전 정의된 동작 재생 (Move 클래스들)
- 머리 자세 제어 및 Head Tracking
- 안테나 제어
"""

import logging
import math
from typing import Optional, Callable
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial.transform import Rotation as R

logger = logging.getLogger(__name__)

# reachy_mini SDK 임포트 시도
try:
    from reachy_mini import ReachyMini
    from reachy_mini.motion.move import Move
    REACHY_SDK_AVAILABLE = True
except ImportError:
    REACHY_SDK_AVAILABLE = False
    logger.warning("reachy_mini SDK 없음. 실제 로봇 제어를 위해 설치 필요")
    ReachyMini = None
    Move = None


@dataclass
class HeadPose:
    """
    머리 자세 (오일러 각도, 도 단위)

    Attributes:
        roll: 좌우 기울임 (옆으로 기울이기)
        pitch: 위아래 (끄덕임)
        yaw: 좌우 회전 (고개 젓기)
    """
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0


# === 로봇 동작 정의 클래스들 ===
# 각 클래스는 Move를 상속받아 evaluate() 메서드로 시간에 따른 포즈를 반환

class DanceMove(Move):
    """
    춤추기 동작

    리드미컬한 머리 움직임과 안테나 흔들기로 춤을 표현합니다.
    """

    def __init__(self, duration: float = 4.0):
        self._duration = duration

    @property
    def duration(self) -> float:
        return self._duration

    def evaluate(self, t: float):
        """시간 t에서의 춤 동작 계산"""
        freq = 2.0  # 2Hz 리듬

        # 머리: 좌우 흔들기 + 끄덕임
        roll = 15 * math.sin(2 * math.pi * freq * t)
        pitch = 10 * math.sin(2 * math.pi * freq * 2 * t)
        yaw = 20 * math.sin(2 * math.pi * freq * 0.5 * t)

        # 4x4 변환 행렬 생성
        rot = R.from_euler('xyz', [roll, pitch, yaw], degrees=True)
        head_pose = np.eye(4)
        head_pose[:3, :3] = rot.as_matrix()

        # 안테나: 교대로 움직임 (라디안)
        left_antenna = 0.5 * math.sin(2 * math.pi * freq * t)
        right_antenna = 0.5 * math.sin(2 * math.pi * freq * t + math.pi)
        antennas = np.array([right_antenna, left_antenna])

        return head_pose, antennas, None


class GreetingMove(Move):
    """
    인사 동작

    고개를 숙여 인사하고 다시 올립니다.
    """

    def __init__(self, duration: float = 2.0):
        self._duration = duration

    @property
    def duration(self) -> float:
        return self._duration

    def evaluate(self, t: float):
        """시간 t에서의 인사 동작 계산"""
        progress = t / self._duration

        # 고개 숙이기 -> 유지 -> 올리기
        if progress < 0.3:
            pitch = -25 * (progress / 0.3)
        elif progress < 0.7:
            pitch = -25
        else:
            pitch = -25 * (1 - (progress - 0.7) / 0.3)

        # 살짝 좌우 흔들기
        roll = 5 * math.sin(2 * math.pi * 2 * t)

        rot = R.from_euler('xyz', [roll, pitch, 0], degrees=True)
        head_pose = np.eye(4)
        head_pose[:3, :3] = rot.as_matrix()

        # 인사할 때 안테나 살짝 올리기
        antenna_angle = 0.3 if progress < 0.7 else 0.0
        antennas = np.array([antenna_angle, antenna_angle])

        return head_pose, antennas, None


class NodMove(Move):
    """
    고개 끄덕임 동작 (긍정/동의)
    """

    def __init__(self, count: int = 2, duration: float = 1.0):
        self._duration = duration
        self._count = count

    @property
    def duration(self) -> float:
        return self._duration

    def evaluate(self, t: float):
        """시간 t에서의 끄덕임 동작 계산"""
        freq = self._count / self._duration
        pitch = -15 * math.sin(2 * math.pi * freq * t)

        rot = R.from_euler('xyz', [0, pitch, 0], degrees=True)
        head_pose = np.eye(4)
        head_pose[:3, :3] = rot.as_matrix()

        return head_pose, None, None


class ShakeMove(Move):
    """
    고개 젓기 동작 (부정/거절)
    """

    def __init__(self, count: int = 2, duration: float = 1.0):
        self._duration = duration
        self._count = count

    @property
    def duration(self) -> float:
        return self._duration

    def evaluate(self, t: float):
        """시간 t에서의 고개 젓기 동작 계산"""
        freq = self._count / self._duration
        yaw = 25 * math.sin(2 * math.pi * freq * t)

        rot = R.from_euler('xyz', [0, 0, yaw], degrees=True)
        head_pose = np.eye(4)
        head_pose[:3, :3] = rot.as_matrix()

        return head_pose, None, None


class HappyMove(Move):
    """
    행복/기쁨 표현 동작

    빠른 끄덕임과 안테나 흔들기로 기쁨을 표현합니다.
    """

    def __init__(self, duration: float = 2.0):
        self._duration = duration

    @property
    def duration(self) -> float:
        return self._duration

    def evaluate(self, t: float):
        """시간 t에서의 행복 동작 계산"""
        freq = 4.0  # 빠른 리듬

        pitch = -10 * abs(math.sin(2 * math.pi * freq * t))
        roll = 8 * math.sin(2 * math.pi * freq * 0.5 * t)

        rot = R.from_euler('xyz', [roll, pitch, 0], degrees=True)
        head_pose = np.eye(4)
        head_pose[:3, :3] = rot.as_matrix()

        # 안테나 빠르게 흔들기
        left = 0.4 * math.sin(2 * math.pi * freq * t)
        right = 0.4 * math.sin(2 * math.pi * freq * t + math.pi)
        antennas = np.array([right, left])

        return head_pose, antennas, None


class SadMove(Move):
    """
    슬픔 표현 동작

    고개를 숙이고 천천히 좌우로 움직입니다.
    """

    def __init__(self, duration: float = 2.0):
        self._duration = duration

    @property
    def duration(self) -> float:
        return self._duration

    def evaluate(self, t: float):
        """시간 t에서의 슬픔 동작 계산"""
        progress = t / self._duration

        # 고개 숙이기
        pitch = -20 * min(progress * 2, 1.0)
        # 천천히 좌우
        roll = 10 * math.sin(2 * math.pi * 0.5 * t)

        rot = R.from_euler('xyz', [roll, pitch, 0], degrees=True)
        head_pose = np.eye(4)
        head_pose[:3, :3] = rot.as_matrix()

        # 안테나 축 처지게
        antennas = np.array([-0.5, -0.5])

        return head_pose, antennas, None


class SurprisedMove(Move):
    """
    놀람 표현 동작

    빠르게 고개를 들고 안테나를 쫑긋 세웁니다.
    """

    def __init__(self, duration: float = 1.5):
        self._duration = duration

    @property
    def duration(self) -> float:
        return self._duration

    def evaluate(self, t: float):
        """시간 t에서의 놀람 동작 계산"""
        progress = t / self._duration

        # 빠르게 고개 들기 -> 유지 -> 내리기
        if progress < 0.2:
            pitch = 15 * (progress / 0.2)
        elif progress < 0.5:
            pitch = 15
        else:
            pitch = 15 * (1 - (progress - 0.5) / 0.5)

        rot = R.from_euler('xyz', [0, pitch, 0], degrees=True)
        head_pose = np.eye(4)
        head_pose[:3, :3] = rot.as_matrix()

        # 안테나 쫑긋
        antenna_angle = 0.7 if progress < 0.5 else 0.3
        antennas = np.array([antenna_angle, antenna_angle])

        return head_pose, antennas, None


class ReachyConnector:
    """
    Reachy Mini 커넥터

    실제 로봇 또는 MuJoCo 시뮬레이터와의 연결을 관리하고
    다양한 동작 명령을 처리합니다.
    """

    def __init__(self, use_sim: bool = True, localhost_only: bool = True):
        """
        커넥터 초기화

        Args:
            use_sim: 시뮬레이터 사용 여부
            localhost_only: localhost 데몬에만 연결할지 여부
        """
        self.use_sim = use_sim
        self.localhost_only = localhost_only
        self.robot: Optional[ReachyMini] = None
        self.connected = False
        self._action_callbacks: list[Callable] = []

        # 사용 가능한 동작 매핑
        self.moves = {
            "dance": DanceMove,
            "greeting": GreetingMove,
            "bow": GreetingMove,
            "hello": GreetingMove,
            "nod": NodMove,
            "yes": NodMove,
            "shake": ShakeMove,
            "no": ShakeMove,
            "happy": HappyMove,
            "sad": SadMove,
            "surprised": SurprisedMove,
        }

        # 비동기 컨텍스트에서 동기 로봇 명령 실행을 위한 스레드 풀
        self._executor = ThreadPoolExecutor(max_workers=1)

    def connect(self) -> bool:
        """
        Reachy Mini 데몬에 연결

        Returns:
            연결 성공 여부
        """
        if not REACHY_SDK_AVAILABLE:
            logger.error("reachy_mini SDK 사용 불가")
            return False

        try:
            self.robot = ReachyMini(
                localhost_only=self.localhost_only,
                spawn_daemon=False,      # 이미 실행 중인 데몬에 연결
                use_sim=self.use_sim,
                timeout=5.0,
                media_backend="no_media",  # 미디어 없이 연결
            )
            self.connected = True
            logger.info("Reachy Mini 데몬 연결 성공")
            return True
        except Exception as e:
            logger.error(f"Reachy Mini 연결 실패: {e}")
            self.connected = False
            return False

    def disconnect(self):
        """Reachy Mini 연결 해제"""
        if self.robot:
            try:
                del self.robot
                self.robot = None
            except:
                pass
        self.connected = False
        logger.info("Reachy Mini 연결 해제됨")

    def _log_action(self, action: str, **kwargs):
        """동작 로그 기록 및 콜백 알림"""
        logger.info(f"[ReachyMini] {action}: {kwargs}")
        for callback in self._action_callbacks:
            try:
                callback(action, kwargs)
            except Exception as e:
                logger.error(f"동작 콜백 오류: {e}")

    def add_action_callback(self, callback: Callable):
        """동작 콜백 추가"""
        self._action_callbacks.append(callback)

    def wake_up(self):
        """로봇 깨우기"""
        if not self.connected or not self.robot:
            logger.warning("로봇에 연결되지 않음")
            return

        self._log_action("wake_up")
        self.robot.wake_up()

    def go_to_sleep(self):
        """로봇 재우기"""
        if not self.connected or not self.robot:
            logger.warning("로봇에 연결되지 않음")
            return

        self._log_action("go_to_sleep")
        self.robot.goto_sleep()

    def _play_move_sync(self, move_name: str, **kwargs):
        """동작 재생 (동기, 별도 스레드에서 실행)"""
        if not self.connected or not self.robot:
            logger.warning("로봇에 연결되지 않음")
            return

        move_class = self.moves.get(move_name.lower())
        if not move_class:
            logger.warning(f"알 수 없는 동작: {move_name}")
            return

        self._log_action("play_move", move=move_name, **kwargs)
        move = move_class(**kwargs)
        self.robot.play_move(move, initial_goto_duration=0.5)

    def play_move(self, move_name: str, **kwargs):
        """
        사전 정의된 동작 재생 (스레드 안전, 비동기 컨텍스트용)

        Args:
            move_name: 동작 이름 (dance, greeting, nod, shake 등)
            **kwargs: 동작 추가 인자
        """
        # async_to_sync 충돌 방지를 위해 별도 스레드에서 실행
        self._executor.submit(self._play_move_sync, move_name, **kwargs)

    def dance(self, duration: float = 4.0):
        """춤추기"""
        self.play_move("dance", duration=duration)

    def greet(self):
        """인사하기"""
        self.play_move("greeting", duration=2.0)

    def nod(self, count: int = 2):
        """고개 끄덕이기 (긍정)"""
        self.play_move("nod", count=count, duration=1.0)

    def shake_head(self, count: int = 2):
        """고개 젓기 (부정)"""
        self.play_move("shake", count=count, duration=1.0)

    def express_emotion(self, emotion: str):
        """
        감정 표현

        Args:
            emotion: 감정 종류 (happy, sad, surprised 등)
        """
        emotion_moves = {
            "happy": "happy",
            "sad": "sad",
            "surprised": "surprised",
            "angry": "shake",      # 화날 때 고개 젓기
            "fearful": "sad",
            "neutral": "nod",
        }

        move_name = emotion_moves.get(emotion, "nod")
        self.play_move(move_name)

    def look_at(self, x: float, y: float, z: float, duration: float = 1.0):
        """
        3D 공간의 특정 지점 바라보기

        Args:
            x, y, z: 좌표 (미터, 로봇 기준 좌표계)
            duration: 이동 시간
        """
        if not self.connected or not self.robot:
            logger.warning("로봇에 연결되지 않음")
            return

        self._log_action("look_at", x=x, y=y, z=z, duration=duration)
        self.robot.look_at_world(x, y, z, duration=duration)

    def set_head_pose(self, roll: float = 0, pitch: float = 0, yaw: float = 0, duration: float = 0.5):
        """
        머리 자세 설정 (오일러 각도)

        Args:
            roll: 롤 각도 (도, 좌우 기울임)
            pitch: 피치 각도 (도, 위아래)
            yaw: 요 각도 (도, 좌우 회전)
            duration: 이동 시간
        """
        if not self.connected or not self.robot:
            logger.warning("로봇에 연결되지 않음")
            return

        self._log_action("set_head_pose", roll=roll, pitch=pitch, yaw=yaw)

        rot = R.from_euler('xyz', [roll, pitch, yaw], degrees=True)
        head_pose = np.eye(4)
        head_pose[:3, :3] = rot.as_matrix()

        self.robot.goto_target(head_pose, duration=duration)

    def set_antennas(self, left: float = 0, right: float = 0, duration: float = 0.3):
        """
        안테나 위치 설정

        Args:
            left: 왼쪽 안테나 각도 (라디안)
            right: 오른쪽 안테나 각도 (라디안)
            duration: 이동 시간
        """
        if not self.connected or not self.robot:
            logger.warning("로봇에 연결되지 않음")
            return

        self._log_action("set_antennas", left=left, right=right)
        self.robot.goto_target(antennas=[right, left], duration=duration)

    def reset(self):
        """초기 자세로 리셋"""
        if not self.connected or not self.robot:
            return

        self._log_action("reset")
        init_pose = np.eye(4)
        self.robot.goto_target(init_pose, antennas=[0.0, 0.0], duration=1.0)

    def set_head_tracking(self, yaw: float, pitch: float):
        """
        Head Tracking용 머리 자세 설정 (빠르고 논블로킹)

        얼굴 추적 시 호출되어 머리가 사용자를 따라갑니다.

        Args:
            yaw: 요 각도 (도, 좌우)
            pitch: 피치 각도 (도, 위아래)
        """
        if not self.connected or not self.robot:
            return

        # 블로킹 방지를 위해 별도 스레드에서 실행
        self._executor.submit(self._set_head_tracking_sync, yaw, pitch)

    def _set_head_tracking_sync(self, yaw: float, pitch: float):
        """Head Tracking 동기 메서드 (내부용)"""
        try:
            rot = R.from_euler('xyz', [0, pitch, yaw], degrees=True)
            head_pose = np.eye(4)
            head_pose[:3, :3] = rot.as_matrix()
            # 빠른 반응을 위해 짧은 duration
            self.robot.goto_target(head_pose, duration=0.1)
        except Exception as e:
            logger.error(f"Head Tracking 오류: {e}")


# === 전역 커넥터 인스턴스 ===
_connector: Optional[ReachyConnector] = None


def get_reachy_connector(use_sim: bool = True) -> ReachyConnector:
    """
    Reachy 커넥터 싱글톤 획득

    Args:
        use_sim: 시뮬레이터 사용 여부

    Returns:
        ReachyConnector 인스턴스
    """
    global _connector
    if _connector is None:
        _connector = ReachyConnector(use_sim=use_sim)
    return _connector
