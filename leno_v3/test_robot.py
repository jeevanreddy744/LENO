"""Transport, streaming, and sensor regression checks. No models or hardware needed."""
import asyncio
import base64
import io
import json
import unittest
from unittest.mock import patch

from .__main__ import RobotSpeaker, robot_protocol
from .engine import Engine, Observation
from .perception import Stability
from .delivery import first_boundary
from .test_engine import FakeModel


class Streaming(FakeModel):
    async def tokens(self, messages, model=None):
        self.messages.append(messages)
        yield "This is the first sentence. The"
        await self.gate.wait()
        yield " second sentence."


class RobotTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.now = 10
        self.events = []
        self.model = Streaming()
        self.engine = Engine(self.model, emit=self.events.append, stream=True,
                             vision_model="vision", clock=lambda: self.now)
        self.addAsyncCleanup(self.engine.close)

    def speech(self):
        return [e["text"] for e in self.events if e["type"] == "speech"]

    async def test_speak_before_generation_ends(self):
        self.model.gate.clear()
        await self.engine.submit("Explain")
        for _ in range(10):
            await asyncio.sleep(0)
            if self.speech():
                break
        self.assertEqual(self.speech(), ["This is the first sentence."])
        self.assertFalse(self.engine.history)
        self.model.gate.set()
        await self.engine.wait_idle()
        self.assertEqual(" ".join(self.speech()), self.engine.history[-1]["content"])

    async def test_interrupt_partial_output(self):
        self.model.gate.clear()
        await self.engine.submit("Explain")
        await asyncio.sleep(.01)
        await self.engine.interrupt()
        self.assertEqual(len(self.speech()), 1)
        self.assertFalse(self.engine.history)

    async def test_decimal_abbreviation(self):
        self.assertIsNone(first_boundary("My value is 12.45 plus 2."))
        self.assertIsNone(first_boundary("Please ask Dr. Rao"))
        self.assertEqual(first_boundary("I measured 12.5. Now"), 16)

    async def test_camera_scene_only_on_request(self):
        self.engine.frame.update(b"image", self.now)
        await self.engine.submit("Hi!")
        await self.engine.wait_idle()
        self.assertNotIn("images", self.model.messages[-1][-1])
        await self.engine.submit("What am I holding?")
        await self.engine.wait_idle()
        self.assertEqual(self.model.messages[-1][-1]["images"], [base64.b64encode(b"image").decode()])
        self.assertNotIn("images", str(self.engine.history))

    async def test_stale_view(self):
        self.engine.frame.update(b"image", self.now)
        self.now += 2
        await self.engine.submit("Describe the room")
        await self.engine.wait_idle()
        self.assertIn("fresh camera", self.speech()[0])
        self.assertFalse(self.model.messages)

    async def test_stable_camera_then_group(self):
        stable = Stability()
        obs = Observation("visitor", "guest", "happy", "left")
        for _ in range(2):
            await stable.feed(self.engine, obs)
        self.assertIsNone(self.engine.observation)
        await stable.feed(self.engine, obs)
        self.assertEqual(self.engine.observation, obs)
        self.assertEqual(self.events[-1]["position"], "left")
        await stable.feed(self.engine, None, ambiguous=True)
        self.assertIsNone(self.engine.observation)

    async def test_ack_sequence(self):
        speaker = RobotSpeaker(True)
        self.engine.speaker = speaker
        await self.engine.submit("Hello")
        await asyncio.sleep(.01)
        self.assertFalse(speaker.done(2))
        self.assertTrue(speaker.done(1))
        await asyncio.sleep(.01)
        self.assertFalse(speaker.done(1))
        self.assertTrue(speaker.done(2))
        await asyncio.wait_for(self.engine.wait_idle(), 1)
        self.assertEqual(self.events[-1]["state"], "idle")

    async def test_disconnected_robot(self):
        speaker = RobotSpeaker()
        self.engine.speaker = speaker
        await self.engine.submit("Hello")
        await asyncio.sleep(.01)
        with patch("sys.stdin", io.StringIO("")):
            await asyncio.wait_for(robot_protocol(self.engine, speaker), .5)
        self.assertEqual(self.engine.state, "idle")
        self.assertIsNone(speaker.pending)

    async def test_invalid_input_recovery(self):
        lines = ['oops', '{"type":"observe","track":42}', '{"type":"utterance","text":[]}',
                 '{"type":"status"}', '{"type":"shutdown"}']
        with patch("sys.stdin", io.StringIO("\n".join(lines)+"\n")):
            await robot_protocol(self.engine, RobotSpeaker())
        self.assertEqual([e["type"] for e in self.events], ["error"]*3+["status"])


class ProtocolRecovery(unittest.IsolatedAsyncioTestCase):
    async def test_reject_invalid_events_and_continue(self):
        from unittest.mock import Mock
        engine = Mock(state="idle")
        bad = ['{"type":"status","type":"shutdown"}', '[' * 1400 + ']' * 1400]
        bad.extend(json.dumps({"type":"utterance","text":x}) for x in (42, "  ", "\ud800"))
        data = bad + ['{"type":"status"}', '{"type":"shutdown"}']
        with patch("sys.stdin", io.StringIO("\n".join(data)+"\n")):
            await robot_protocol(engine, RobotSpeaker())
        self.assertEqual([call.args[0] for call in engine.event.call_args_list],
                         ["error"] * len(bad) + ["status"])
        engine.submit.assert_not_called()
