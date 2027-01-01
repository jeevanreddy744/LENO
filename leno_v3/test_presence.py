"""Replay intermittent detections with an injected clock."""
import asyncio
import json
from unittest.mock import Mock, patch
import unittest

from .engine import Engine, Observation
from .perception import Stability
from .test_engine import FakeModel


class PresenceReplay(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.now = 0
        self.events = []
        self.engine = Engine(FakeModel(), emit=self.events.append, clock=lambda: self.now,
                             proactive=True)
        self.addAsyncCleanup(self.engine.close)
        self.filter = Stability()
        self.guest = Observation("1")

    async def frames(self, observation, count):
        for _ in range(count):
            self.now += .15
            await self.filter.feed(self.engine, observation)
            await self.engine.tick()
            await self.engine.wait_idle()

    async def test_guest_turns_away_while_decoding(self):
        await self.frames(self.guest, 14)
        await self.engine.submit("My name is Ravi")
        await self.engine.wait_idle()
        session = self.engine.session_id
        for _ in range(30):
            await self.frames(None, 7)
            await self.frames(self.guest, 4)
        self.assertEqual(self.engine.session_id, session)
        self.assertEqual(self.engine.name, "Ravi")
        self.assertEqual(self.engine.turn, 2)
        self.assertEqual(sum(e["type"] == "presence" for e in self.events), 1)

    async def test_real_departure(self):
        await self.frames(self.guest, 3)
        await self.frames(None, 16)
        self.assertIsNone(self.engine.observation)

    async def test_owner_does_not_get_guest_grace(self):
        await self.frames(Observation("1", "owner"), 3)
        await self.frames(None, 3)
        self.assertIsNone(self.engine.observation)

    async def test_replacement_during_gap(self):
        await self.frames(self.guest, 3)
        await self.frames(None, 2)
        await self.frames(Observation("2"), 1)
        self.assertIsNone(self.engine.observation)

    async def test_do_not_greet_an_empty_view(self):
        await self.frames(self.guest, 3)
        await self.frames(None, 11)
        self.assertEqual(self.engine.turn, 0)
        await self.frames(self.guest, 2)
        self.assertEqual(self.engine.turn, 1)

    async def test_group_even_during_gap(self):
        await self.frames(self.guest, 3)
        await self.frames(None, 2)
        await self.filter.feed(self.engine, None, ambiguous=True)
        self.assertIsNone(self.engine.observation)

    def last_context(self):
        prompt = self.engine.model.messages[-1][0]["content"]
        return json.loads(prompt.split("\nBackground data: ", 1)[1])

    async def test_missing_face_hides_owner_and_expression_without_reset(self):
        owner = Observation("1", "owner", "happy")
        await self.frames(owner, 3)
        session = self.engine.session_id
        await self.frames(None, 1)
        await self.engine.submit("Hi")
        await self.engine.wait_idle()
        self.assertEqual(self.last_context()["person"], "unverified")
        self.assertEqual(self.last_context()["visible_expression_hint"], "unknown")
        self.assertEqual(self.engine.session_id, session)
        await self.frames(owner, 1)
        await self.engine.submit("Hello")
        await self.engine.wait_idle()
        self.assertEqual(self.last_context()["person"], "owner")

    async def test_changed_hint_on_guest_return(self):
        await self.frames(Observation("1", expression="happy"), 3)
        await self.frames(None, 2)
        await self.frames(Observation("1", expression="neutral"), 1)
        await self.engine.submit("Hello")
        await self.engine.wait_idle()
        self.assertEqual(self.last_context()["visible_expression_hint"], "neutral")

    async def test_face_lost_during_lookup(self):
        started, resume = asyncio.Event(), asyncio.Event()

        async def lookup(text):
            started.set()
            await resume.wait()

        self.engine.tool = lookup
        await self.frames(Observation("1", expression="happy"), 3)
        await self.engine.submit("Explain the forecast")
        await asyncio.wait_for(started.wait(), 1)
        await self.filter.feed(self.engine, None)
        resume.set()
        await self.engine.wait_idle()
        self.assertEqual(self.last_context()["visible_expression_hint"], "unknown")

    def test_camera_does_not_replay_hint_after_miss(self):
        import numpy as np
        from .sensors import Camera

        camera = Camera.__new__(Camera)
        camera.cv2 = Mock()
        camera.cv2.cvtColor.return_value = np.zeros((320, 640))
        camera.cap = Mock()
        camera.cap.read.return_value = True, np.zeros((320, 640, 3))
        camera.frame_enabled = False
        camera.expressions = True
        camera.recognizer = camera.last_box = None
        camera.track = 0
        camera.deepface = Mock()
        camera.deepface.analyze.return_value = {
            "dominant_emotion": "happy", "emotion": {"happy": 90}}
        camera.detector = Mock()
        face = [(50, 60, 100, 100)]
        camera.detector.detectMultiScale.side_effect = [face, [], face]
        with patch("leno_v3.sensors.time.monotonic", return_value=10):
            original = camera.sample()
            self.assertEqual(original.expression, "happy")
            self.assertIsNone(camera.sample())
            returned = camera.sample()
        self.assertEqual(returned.track, original.track)
        self.assertEqual(returned.expression, "unknown")
        camera.deepface.analyze.assert_called_once()
