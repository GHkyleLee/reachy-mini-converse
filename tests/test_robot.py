"""Tests for robot module."""

import pytest
import asyncio
from src.robot import MockReachyMini, RobotController, EmotionExecutor, EMOTION_BEHAVIORS


@pytest.fixture
def mock_robot():
    """Create a mock robot instance."""
    return MockReachyMini()


@pytest.fixture
def robot_controller():
    """Create a robot controller in simulation mode."""
    return RobotController(simulation_mode=True)


class TestMockReachyMini:
    """Tests for MockReachyMini."""

    @pytest.mark.asyncio
    async def test_move_head(self, mock_robot):
        """Test head movement."""
        await mock_robot.move_head(roll=10, pitch=20, yaw=30)
        assert mock_robot.head.roll == 10
        assert mock_robot.head.pitch == 20
        assert mock_robot.head.yaw == 30

    @pytest.mark.asyncio
    async def test_nod(self, mock_robot):
        """Test nodding motion."""
        await mock_robot.nod(count=2)
        log = mock_robot.get_action_log()
        assert any("nod" in entry for entry in log)

    @pytest.mark.asyncio
    async def test_shake(self, mock_robot):
        """Test head shake."""
        await mock_robot.shake(count=2)
        log = mock_robot.get_action_log()
        assert any("shake" in entry for entry in log)

    @pytest.mark.asyncio
    async def test_reset_position(self, mock_robot):
        """Test position reset."""
        await mock_robot.move_head(roll=45, pitch=45, yaw=45)
        await mock_robot.reset_position()
        assert mock_robot.head.roll == 0
        assert mock_robot.head.pitch == 0
        assert mock_robot.head.yaw == 0


class TestEmotionBehaviors:
    """Tests for emotion behaviors."""

    def test_all_emotions_defined(self):
        """Test that all emotions have behaviors defined."""
        expected_emotions = ["happy", "sad", "angry", "surprised", "fearful", "disgusted", "neutral"]
        for emotion in expected_emotions:
            assert emotion in EMOTION_BEHAVIORS

    @pytest.mark.asyncio
    async def test_emotion_executor(self, mock_robot):
        """Test emotion executor."""
        executor = EmotionExecutor(mock_robot)
        await executor.execute_emotion("happy")
        log = mock_robot.get_action_log()
        assert len(log) > 0


class TestRobotController:
    """Tests for RobotController."""

    @pytest.mark.asyncio
    async def test_express_emotion(self, robot_controller):
        """Test emotion expression."""
        await robot_controller.express_emotion("happy")
        log = robot_controller.get_action_log()
        assert len(log) > 0

    @pytest.mark.asyncio
    async def test_greeting_behavior(self, robot_controller):
        """Test greeting behavior."""
        await robot_controller.greeting_behavior()
        log = robot_controller.get_action_log()
        assert any("nod" in entry for entry in log)

    def test_get_voice_settings(self, robot_controller):
        """Test voice settings for emotions."""
        stability, similarity = robot_controller.get_voice_settings("happy")
        assert 0 <= stability <= 1
        assert 0 <= similarity <= 1
