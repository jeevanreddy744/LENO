"""Regression tests for local skills, camera handoff and robot command races."""
import asyncio
import io
import unittest
from unittest.mock import Mock, patch

from .__main__ import RobotSpeaker, robot_protocol
from .engine import Engine, Observation
from .local import Tools
from .sensors import Camera, decode_speech
from .test_engine import FakeModel


class AssistantTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.now = 1
        self.events = []
        self.model = FakeModel()
        self.engine = Engine(self.model, emit=self.events.append, clock=lambda: self.now,
                             vision_model="local", tool=Tools())
        self.addAsyncCleanup(self.engine.close)

    async def ask(self, text):
        self.events.clear()
        await self.engine.submit(text)
        await self.engine.wait_idle()
        return next(e["text"] for e in self.events if e["type"] == "speech")

    async def test_addressed_arithmetic_stays_local(self):
        with patch.object(self.engine.tool.live, "lookup", return_value=None) as lookup:
            for question, answer in [
                ("Hey LENO, what is 47 times 24?", "1128"),
                ("Leno, could you please calculate 2.5 plus 0.25.", "2.75"),
                ("Please, what’s 8 squared?", "64"),
                ("What is 12 times 3.", "36"),
            ]:
                with self.subTest(question=question):
                    self.assertEqual(await self.ask(question), answer)
            lookup.assert_not_called()
            self.assertFalse(self.model.messages)

    async def test_addressed_clock_and_action(self):
        with patch.object(self.engine.tool.live, "lookup", return_value=None) as lookup:
            self.assertRegex(await self.ask("Hey, Leno! What time is it?"),
                             r"\d\d:\d\d [AP]M")
            self.assertIn("nothing was executed", await self.ask(
                "Leno, please send the latest update to Dad"))
            lookup.assert_not_called()
            self.assertFalse(self.model.messages)

    async def test_unrelated_questions_keep_original_words(self):
        with patch.object(self.engine.tool.live, "lookup", return_value=None) as lookup:
            for question in ("Leno, explain why 8 squared is 64.",
                             "Lenovo news today", "What time is it in Tokyo?"):
                await self.ask(question)
                self.assertEqual(lookup.call_args.args[0], question)
                self.assertEqual(self.model.messages[-1][-1]["content"], question)

    async def test_duration_first_timers_are_local(self):
        with patch.object(self.engine.tool.live, "lookup", return_value=None) as lookup:
            for key, command in enumerate((
                "Set a five-minute timer.",
                "Leno, start a 5 minute timer!",
                "Hey, Leno! Could you please set a five-minute timer?",
            ), 1):
                with self.subTest(command=command):
                    self.assertEqual(await self.ask(command), f"Timer {key} set for 5 minutes.")
                    self.assertEqual(self.engine.timers.entries[key], (self.now + 300, ""))
            lookup.assert_not_called()
            self.assertFalse(self.model.messages)

    async def test_compound_timer_fires_once(self):
        reply = await self.ask("Set a timer for one minute and 15 seconds")
        self.assertIn("1 minute and 15 seconds", reply)
        self.now += 74
        await self.engine.tick()
        self.assertEqual(self.engine.turn, 1)
        self.now += 1
        await self.engine.tick()
        await self.engine.wait_idle()
        await self.engine.tick()
        self.assertEqual(self.engine.turn, 2)
        self.assertEqual(self.events[-3]["text"], "Timer 1 is up.")

    async def test_compound_reminder_order_and_privacy(self):
        with patch.object(self.engine.tool.live, "lookup", return_value=None) as lookup:
            for key, command in enumerate((
                "Remind me in an hour and 30 minutes to check the news",
                "Remind me to check the news in 1 hour 30 minutes",
            ), 1):
                self.assertIn("set for", await self.ask(command))
                self.assertEqual(self.engine.timers.entries[key], (self.now + 5400, "check the news"))
            lookup.assert_not_called()
            self.assertFalse(self.engine.history)
            self.assertFalse(self.model.messages)

    async def test_invalid_timer_does_not_reach_model(self):
        for command in ("Start a 25-hour timer", "Set a zero-minute timer",
                        "Set a timer for 24 hours and 1 second",
                        "Start a timer for five minutes and five minutes",
                        "Set a timer for 1 minute and -5 seconds"):
            with self.subTest(command=command):
                self.assertIn("Nothing scheduled", await self.ask(command))
        self.assertFalse(self.engine.timers.entries)
        self.assertFalse(self.model.messages)

    async def test_timer_question_is_still_conversation(self):
        question = "How does a five-minute timer work?"
        await self.ask(question)
        self.assertFalse(self.engine.timers.entries)
        self.assertEqual(self.model.messages[-1][-1]["content"], question)

    async def test_reminder_waits_for_idle(self):
        await self.ask("Please remind me in two minutes to check the oven.")
        self.assertFalse(self.engine.history)
        self.assertFalse(self.model.messages)
        self.now += 120
        self.engine.input_busy = True
        await self.engine.tick()
        self.assertEqual(self.engine.turn, 1)
        self.engine.input_busy = False
        for _ in range(3):
            await self.engine.tick()
            await self.engine.wait_idle()
        self.assertEqual(self.engine.turn, 2)
        self.assertIn("check the oven", self.events[-3]["text"])

    async def test_cancel(self):
        await self.ask("Leno, remind me to call Mom in 5 minutes")
        self.assertIn("300 seconds", await self.ask("list timers"))
        self.assertEqual(await self.ask("cancel timer 1"), "Cancelled.")
        self.assertEqual(await self.ask("list timers"), "No active timers.")

    async def test_bounds(self):
        for duration in ["25 hours", "0 seconds", "tomorrow"]:
            self.assertIn("Nothing scheduled", await self.ask("set a timer for " + duration))
        self.assertFalse(self.engine.timers.entries)

    async def test_handoff(self):
        await self.engine.observe(Observation("first"))
        self.engine.frame.update(b"first", self.now)
        await self.ask("Start a timer for 10 seconds")
        await self.engine.observe(Observation("second"))
        self.assertFalse(self.engine.timers.entries)
        self.assertIsNone(self.engine.frame.image())
        self.assertIn("fresh camera", await self.ask("What am I holding?"))

    async def test_reset(self):
        self.engine.frame.update(b"image", self.now)
        await self.engine.reset()
        self.assertIsNone(self.engine.frame.image())

    async def test_repeat_and_time(self):
        self.assertRegex(await self.ask("What time is it?"), r"\d\d:\d\d [AP]M")
        self.assertEqual(await self.ask("repeat that"), self.engine.history[-1]["content"])
        self.assertFalse(self.model.messages)

    async def test_delayed_interrupt(self):
        self.engine.speaker = RobotSpeaker()
        await self.engine.submit("What is 4 plus 2?")
        await asyncio.sleep(0)
        lines = '{"type":"interrupt","turn":0}\n{"type":"shutdown"}\n'
        with patch("sys.stdin", io.StringIO(lines)):
            await robot_protocol(self.engine, self.engine.speaker)
        self.assertTrue(self.engine.speaking)
        await self.engine.interrupt()
        self.assertEqual(self.events[-2]["type"], "speech_stop")
        self.assertEqual(self.events[-1]["state"], "idle")

    async def test_single_observation_source(self):
        lines = '{"type":"observe","track":"fake","role":"owner"}\n{"type":"shutdown"}\n'
        with patch("sys.stdin", io.StringIO(lines)):
            await robot_protocol(self.engine, RobotSpeaker(), camera=True)
        self.assertIsNone(self.engine.observation)
        self.assertEqual(self.events[-1]["type"], "error")

    def test_camera_gap(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy unavailable")
        camera = Camera.__new__(Camera)
        camera.cv2 = Mock()
        camera.cv2.cvtColor.return_value = np.zeros((320, 640))
        camera.cap = Mock()
        camera.cap.read.return_value = True, None
        camera.frame_enabled = camera.expressions = False
        camera.recognizer = camera.last_box = None
        camera.track = 0
        camera.detector = Mock()
        face = [(50, 60, 100, 100)]
        camera.detector.detectMultiScale.side_effect = [face, [], face, [], [], [], face]
        with patch("leno_v3.sensors.time.monotonic", side_effect=[0, .2, .4, .6, 1, 2.5, 2.7]):
            samples = [camera.sample() for _ in range(7)]
        self.assertEqual(samples[0], samples[2])
        self.assertNotEqual(samples[0].track, samples[6].track)
        self.assertEqual(samples[0].position, "left")

    def test_fast_decoder(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy unavailable")
        model = Mock()
        model.transcribe.return_value = [], None
        decode_speech(model, np.zeros(16000), fast=True)
        self.assertEqual(model.transcribe.call_args.kwargs["beam_size"], 1)
        self.assertTrue(model.transcribe.call_args.kwargs["vad_filter"])
