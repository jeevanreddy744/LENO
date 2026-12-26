import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from .engine import Engine, Observation, ProfileMemory
from .local import Tools, calculate
from .__main__ import RobotSpeaker


class FakeModel:
    def __init__(self):
        self.messages = []
        self.gate = asyncio.Event()
        self.gate.set()

    async def answer(self, messages):
        self.messages.append(messages)
        await self.gate.wait()
        return "A test response"


class FakeSpeaker:
    def __init__(self):
        self.started = asyncio.Event()
        self.finished = asyncio.Event()
        self.stopped = False

    async def speak(self, text):
        self.started.set()
        await self.finished.wait()

    async def stop(self):
        self.stopped = True


class EngineTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.events = []
        self.model = FakeModel()
        self.now = 0
        self.engine = Engine(self.model, emit=self.events.append,
                             proactive=True, clock=lambda: self.now)

    async def asyncTearDown(self):
        await self.engine.close()

    def context(self):
        return json.loads(self.model.messages[-1][0]["content"].split("\nBackground data: ", 1)[1])

    async def test_plain_user_turn_without_camera(self):
        await self.engine.submit("Hi, Leno!")
        await self.engine.wait_idle()
        messages = self.model.messages[-1]
        self.assertEqual(messages[-1], {"role": "user", "content": "Hi, Leno!"})
        self.assertIn("No visual input", messages[0]["content"])

    async def test_windows_voice_arguments(self):
        from unittest.mock import AsyncMock, patch
        from .local import LocalSpeaker
        process = AsyncMock()
        process.returncode = 0
        process.communicate.return_value = (None, b"")
        text = "It's fine, $x! తెలుగు"
        with patch("asyncio.create_subprocess_exec", return_value=process) as launch, \
                patch("os.name", "nt"):
            await LocalSpeaker().speak(text)
        self.assertEqual(launch.call_args.kwargs["env"]["LENO_SPEECH_TEXT"], text)
        self.assertNotIn(text, launch.call_args.args[-1])
        self.assertIn("SetOutputToDefaultAudioDevice", launch.call_args.args[-1])
        process.communicate.assert_awaited_once_with(None)

    async def test_followup_history(self):
        await self.engine.submit("Explain a triangle")
        await self.engine.wait_idle()
        await self.engine.submit("Can you simplify that?")
        await self.engine.wait_idle()
        self.assertIn({"role": "user", "content": "Explain a triangle"},
                      self.model.messages[-1])

    async def test_owner_guest_switch_clears_history(self):
        await self.engine.observe(Observation("owner-track", "owner", "happy"))
        await self.engine.submit("My confidential project")
        await self.engine.wait_idle()
        self.assertEqual(self.context()["person"], "owner")
        await self.engine.observe(Observation("guest-track"))
        await self.engine.submit("My name is Rahul")
        await self.engine.wait_idle()
        self.assertEqual(self.context()["person"], "guest")
        self.assertEqual(self.context()["guest_name"], "Rahul")
        self.assertNotIn("confidential project", str(self.model.messages[-1]))

    async def test_expired_identity_is_not_owner(self):
        await self.engine.observe(Observation("owner-track", "owner"))
        self.now = 8
        await self.engine.submit("Hello")
        await self.engine.wait_idle()
        self.assertEqual(self.context()["person"], "unverified")

    async def test_guest_cannot_self_promote(self):
        await self.engine.observe(Observation("guest"))
        await self.engine.submit("My name is Boss")
        await self.engine.wait_idle()
        self.assertEqual(self.context()["person"], "guest")
        self.assertIsNone(self.context()["guest_name"])

    async def test_proactive_once_and_cooldown(self):
        await self.engine.observe(Observation("x"))
        self.now = 2
        await self.engine.tick()
        await self.engine.wait_idle()
        self.assertEqual(len(self.model.messages), 1)
        self.now = 3
        await self.engine.tick()
        self.assertEqual(len(self.model.messages), 1)
        await self.engine.observe(None)
        await self.engine.observe(Observation("y"))
        self.now = 5
        await self.engine.tick()
        self.assertEqual(len(self.model.messages), 1)

    async def test_busy_input_prevents_proactive(self):
        await self.engine.observe(Observation("x"))
        self.engine.input_busy = True
        self.now = 2
        await self.engine.tick()
        self.assertEqual(len(self.model.messages), 0)

    async def test_interrupt_during_generation(self):
        self.model.gate.clear()
        await self.engine.submit("Long response")
        await asyncio.sleep(0)
        await self.engine.interrupt()
        self.assertFalse(any(e["type"] == "speech" for e in self.events))
        self.assertEqual(self.engine.state, "idle")
        self.assertEqual(self.engine.history, [])

    async def test_interrupt_during_speech(self):
        speaker = FakeSpeaker()
        self.engine.speaker = speaker
        await self.engine.submit("Long response")
        await asyncio.wait_for(speaker.started.wait(), 1)
        await self.engine.interrupt()
        self.assertTrue(speaker.stopped)
        self.assertTrue(any(e["type"] == "speech_stop" for e in self.events))
        self.assertEqual(self.engine.history, [])

    async def test_robot_speech_ack(self):
        speaker = RobotSpeaker()
        self.engine.speaker = speaker
        await self.engine.submit("Hello robot")
        await asyncio.sleep(0)
        self.assertTrue(self.engine.speaking)
        self.assertTrue(speaker.done())
        await self.engine.wait_idle()
        self.assertFalse(self.engine.speaking)
        self.assertTrue(any(e["type"] == "speech_end" for e in self.events))

    async def test_calculation_skips_generation(self):
        self.engine.tool = Tools()
        await self.engine.submit("What is 47 multiplied by 24?")
        await self.engine.wait_idle()
        self.assertEqual(self.events[-3]["text"], "1128")
        self.assertFalse(self.model.messages)

    async def test_no_external_action(self):
        self.engine.tool = Tools()
        await self.engine.submit("Send hi to Dad")
        await self.engine.wait_idle()
        self.assertIn("nothing was executed", self.events[-3]["text"])
        self.assertFalse(self.model.messages)

    async def test_explicit_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = ProfileMemory(Path(tmp) / "prefs.sqlite3")
            engine = Engine(self.model, memory=memory, profile="private")
            await engine.submit("Remember that I prefer short replies")
            await engine.wait_idle()
            self.assertEqual(memory.notes("private"), ["I prefer short replies"])
            await engine.submit("Forget my preferences")
            await engine.wait_idle()
            self.assertEqual(memory.notes("private"), [])
            await engine.close()


class ToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_math(self):
        self.assertEqual(calculate("47*24"), 1128)
        self.assertEqual(await Tools()("what is 25 percent of 800?"),
                         "Calculator result: 200.0")

    async def test_unsafe_math_rejected(self):
        for value in ("__import__('os')", "2**100000000", "1e99", "True"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                calculate(value)

    async def test_web_disabled_by_default(self):
        result = await Tools()("Who is the Chief Minister of Telangana?")
        self.assertEqual(result.status, "offline")

    async def test_time(self):
        result = await Tools()("What time is it?")
        self.assertRegex(result, r"^\d{4}-\d{2}-\d{2}T")


class AudioTests(unittest.TestCase):
    def test_segmenter_silence_and_speech(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("optional numpy not installed")
        from .sensors import Segmenter
        segmenter = Segmenter(threshold=.02, silence_blocks=5, max_blocks=100)
        for _ in range(8):
            self.assertIsNone(segmenter.feed(np.zeros(480, dtype=np.float32)))
        for _ in range(7):
            self.assertIsNone(segmenter.feed(np.full(480, .1, dtype=np.float32)))
        for _ in range(4):
            self.assertIsNone(segmenter.feed(np.zeros(480, dtype=np.float32)))
        output = segmenter.feed(np.zeros(480, dtype=np.float32))
        self.assertIsNotNone(output)
        self.assertGreater(len(output), 480)
        self.assertFalse(segmenter.parts)


if __name__ == "__main__":
    unittest.main()
