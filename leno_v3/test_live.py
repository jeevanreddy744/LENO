"""Offline, deterministic regression tests for the live conversation layer."""
import asyncio
import unittest
from unittest.mock import patch
from .engine import Engine, Observation
from .live import Evidence, retrieve, sources, weather
from .local import Tools
from .test_engine import FakeModel


def sample(query):
    return Evidence(query, [dict(title="Festival programme", publisher="example.org",
                                 date="2026-12-24", url="https://example.org/calendar",
                                 summary="Three public performances.")])


class LiveTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.model = FakeModel()
        self.tools = Tools(True)
        self.events = []
        self.engine = Engine(self.model, emit=self.events.append, tool=self.tools)
        self.lookup = patch("leno_v3.live.retrieve", side_effect=sample).start()
        self.addCleanup(patch.stopall)
        self.addAsyncCleanup(self.engine.close)

    async def say(self, text):
        await self.engine.submit(text)
        await self.engine.wait_idle()
        return self.engine.history[-1]["content"]

    async def test_hyderabad_followup(self):
        await self.say("I want to know about the current affairs in Hyderabad.")
        await self.say("Are there any major events going on?")
        await self.say("I mean culture.")
        self.assertEqual(self.lookup.call_args.args[0], "Hyderabad cultural events")
        self.assertIn("Festival programme", self.model.messages[-1][-1]["content"])
        self.assertTrue(any(e["type"] == "sources" and e["items"] for e in self.events))

    async def test_followup_reuses_recent_evidence(self):
        await self.say("Current political trends in Telangan assembly.")
        await self.say("Oh, what is happening?")
        await self.say("Yes.")
        await self.say("Tell me more.")
        self.assertIn("Telangana assembly", self.lookup.call_args.args[0])
        self.assertEqual(self.lookup.call_count, 1)

    async def test_identity_change_drops_topic(self):
        await self.engine.observe(Observation("a"))
        await self.say("Latest cricket scores")
        await self.engine.observe(Observation("b"))
        await self.say("Tell me more")
        self.assertEqual(self.lookup.call_count, 1)
        self.assertNotIn("Festival programme", str(self.model.messages[-1]))

    async def test_reset_and_switch(self):
        await self.say("News in Hyderabad")
        await self.say("Explain triangles")
        await self.say("More details")
        self.assertEqual(self.lookup.call_count, 1)
        await self.engine.reset()
        self.assertFalse(self.tools.live.topic)

    async def test_private(self):
        await self.say("Search for my password today")
        self.lookup.assert_not_called()
        self.assertFalse(self.model.messages)

    async def test_failure(self):
        self.lookup.side_effect = TimeoutError()
        self.assertIn("couldn't reach", await self.say("Latest elections news"))
        self.assertFalse(self.model.messages)

    async def test_headlines_on_refusal(self):
        async def decline(messages):
            return "I don't have real-time information."
        self.model.answer = decline
        self.assertIn("Festival programme", await self.say("news today"))

    async def test_invalid_and_duplicate_urls(self):
        good = sample("x").rows[0]
        rows = sources([[dict(good, url="javascript:foo"), good, good,
                         dict(good, url="https://elsewhere.example")]], "festival")
        self.assertEqual(len(rows), 1)

    async def test_one_provider_fails(self):
        def provider(kind, query, period):
            if kind == "news":
                raise RuntimeError()
            return sample(query).rows
        with patch("leno_v3.live.search_provider", side_effect=provider):
            evidence = await retrieve("festival news")
        self.assertEqual(evidence.status, "ok")

    async def test_weather_keeps_day_when_asking_for_city(self):
        with patch("leno_v3.live.weather", side_effect=lambda city, day: sample(city)) as forecast:
            self.assertIn("Which city", await self.say("What's the weather tomorrow?"))
            forecast.assert_not_called()
            await self.say("New Delhi.")
            forecast.assert_awaited_once_with("New Delhi", True)
            await self.say("What about Hyderabad?")
            forecast.assert_awaited_with("Hyderabad", True)
            await self.say("And today?")
            forecast.assert_awaited_with("Hyderabad", False)
        self.lookup.assert_not_called()

    async def test_weather_day_before_city_and_override(self):
        with patch("leno_v3.live.weather", side_effect=lambda city, day: sample(city)) as forecast:
            await self.say("Weather tomorrow in Hyderabad")
            forecast.assert_awaited_once_with("Hyderabad", True)
            await self.say("What about Mumbai today?")
            forecast.assert_awaited_with("Mumbai", False)
            await self.say("And tomorrow?")
            forecast.assert_awaited_with("Mumbai", True)
        self.lookup.assert_not_called()

    async def test_city_reply_can_override_pending_day(self):
        with patch("leno_v3.live.weather", side_effect=lambda city, day: sample(city)) as forecast:
            await self.say("Weather tomorrow")
            await self.say("Hyderabad today")
            forecast.assert_awaited_once_with("Hyderabad", False)
            await self.say("Latest news today")
            self.lookup.assert_called_once_with("Latest news today")

    async def test_weather_pending_day_can_change_or_cancel(self):
        with patch("leno_v3.live.weather") as forecast:
            await self.say("Weather")
            self.assertIn("Which city", await self.say("And tomorrow?"))
            await self.say("Never mind.")
            await self.say("Hyderabad")
            forecast.assert_not_called()
            self.lookup.assert_not_called()

    async def test_pending_weather_respects_privacy_and_reset(self):
        with patch("leno_v3.live.weather") as forecast:
            await self.say("Weather tomorrow")
            await self.say("My location")
            self.assertFalse(self.tools.live.topic)
            await self.say("Weather tomorrow")
            await self.engine.reset()
            await self.say("Mumbai")
            forecast.assert_not_called()
            self.lookup.assert_not_called()

    async def test_weather_response(self):
        import httpx
        client = httpx.AsyncClient
        def response(request):
            if "geocoding" in request.url.host:
                payload = {"results": [dict(name="Hyderabad", country="India",
                                           latitude=17, longitude=78)]}
            else:
                payload = dict(current=dict(time="2026-12-26T12:45", temperature_2m=27,
                                            wind_speed_10m=8),
                               daily=dict(time=["2026-12-26", "2026-12-27"],
                                          temperature_2m_min=[18, 19], temperature_2m_max=[28, 29],
                                          precipitation_probability_max=[2, 4]))
            return httpx.Response(200, json=payload)
        with patch("httpx.AsyncClient", side_effect=lambda **kw: client(
                transport=httpx.MockTransport(response), **kw)):
            self.assertIn("27 degrees", await self.say("Weather in Hyderabad"))
            self.assertIn("19 to 29", await self.say("Tomorrow?"))
        self.lookup.assert_not_called()

    async def test_interrupt(self):
        started = asyncio.Event()
        async def slow(query):
            started.set()
            await asyncio.Event().wait()
        self.lookup.side_effect = slow
        await self.engine.submit("Latest news")
        await asyncio.wait_for(started.wait(), 1)
        await self.engine.interrupt()
        self.assertFalse(self.engine.history)
        self.assertFalse(self.tools.live.topic)


class VoiceRegressionTests(unittest.IsolatedAsyncioTestCase):
    async def test_misheard_assembly(self):
        from .sensors import normalize_spoken_query
        q = "I want to know the current political trends in the Tangana-Ley state of assembly."
        self.assertIn("Telangana Assembly", normalize_spoken_query(q))
        self.assertEqual(normalize_spoken_query("What is the water supply in Telangana?"),
                         "What is the water supply in Telangana?")
        q = "Can you provide water to the latest political trends in Telangana?"
        self.assertEqual(normalize_spoken_query(q), "latest political trends in Telangana?")

    async def test_speech_during_search(self):
        from .sensors import mic_available
        engine = Engine(FakeModel())
        self.assertTrue(mic_available(engine, False, 0))
        await engine.submit("News in Hyderabad")
        self.assertFalse(mic_available(engine, False, engine.turn))
        self.assertTrue(mic_available(engine, True, engine.turn))
        await engine.wait_idle()
        self.assertFalse(mic_available(engine, False, 0))
        await engine.close()

    async def test_require_region(self):
        items = [dict(title="Tamil Nadu MLAs debate assembly pay", url="https://a.example"),
                 dict(title="Telangana Assembly debates policy", url="https://b.example",
                      date="2026-12-23T12:00:00+00:00")]
        rows = sources([items], "latest political trends in Telangana")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["date"], "2026-12-23")

    async def test_manual_mode(self):
        import numpy as np
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        from .sensors import manual_microphone
        speaker = FakeModel()
        engine = Engine(speaker)
        sd = MagicMock()
        def stream(**kwargs):
            kwargs["callback"](np.ones((480, 1)), 480, None, None)
            return MagicMock()
        sd.InputStream.side_effect = stream
        whisper = MagicMock()
        whisper.transcribe.return_value = ([SimpleNamespace(text="Background", avg_logprob=-2,
                                                             no_speech_prob=.85),
                                            SimpleNamespace(text="Hi LENO", avg_logprob=-.3,
                                                            no_speech_prob=.1)], None)
        with patch("builtins.input", side_effect=["", "", "/quit"]):
            await manual_microphone(engine, whisper, sd, None)
        self.assertEqual(engine.history[0]["content"], "Hi LENO")
        self.assertEqual(sd.InputStream.call_count, 1)
        self.assertFalse(engine.input_busy)
        await engine.close()

    async def replay_interrupt(self, words, *, advance=False):
        """Feed synthetic PCM and a fixed transcript into the real mic loop."""
        import sys
        import threading
        import numpy as np
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        from .sensors import microphone
        from .test_engine import FakeSpeaker

        heard = asyncio.Event()
        speaker = FakeSpeaker()
        engine = Engine(FakeModel(), speaker,
                        emit=lambda e: heard.set() if e["type"] == "transcript" else None)
        self.addAsyncCleanup(engine.close)
        await engine.submit("Tell me a story")
        await asyncio.wait_for(speaker.started.wait(), 1)
        sd, whisper = MagicMock(), MagicMock()
        def stream(**kwargs):
            for amplitude in [0.2] * 12 + [0] * 22:
                block = np.full((480, 1), amplitude, dtype=np.float32)
                kwargs["callback"](block, 480, None, None)
            return MagicMock()
        sd.InputStream.side_effect = stream
        result = SimpleNamespace(text=words, avg_logprob=-.1, no_speech_prob=.05)
        decoding, release = asyncio.Event(), threading.Event()
        loop = asyncio.get_running_loop()
        def decode(*args, **kwargs):
            loop.call_soon_threadsafe(decoding.set)
            release.wait(3)
            return [result], None
        whisper.WhisperModel.return_value.transcribe.side_effect = decode
        with patch.dict(sys.modules, sounddevice=sd, faster_whisper=whisper):
            worker = asyncio.create_task(microphone(engine, headphones=True))
            try:
                await asyncio.wait_for(decoding.wait(), 2)
                if advance:
                    speaker.started.clear()
                    await engine.submit("A newer request")
                    await asyncio.wait_for(speaker.started.wait(), 1)
                speaker.started.clear()
                release.set()
                await asyncio.wait_for(heard.wait(), 2)
                async with asyncio.timeout(2):
                    while engine.input_busy:
                        await asyncio.sleep(.001)
            finally:
                release.set()
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)
        return engine

    async def test_addressed_stop_does_not_start_another_reply(self):
        engine = await self.replay_interrupt("Hey, LENO! Please stop talking.")
        self.assertEqual(engine.turn, 1)
        self.assertEqual(engine.state, "idle")
        self.assertFalse(engine.history)

    async def test_delayed_stop_cannot_cancel_newer_speech(self):
        engine = await self.replay_interrupt("Stop.", advance=True)
        self.assertEqual(engine.turn, 2)
        self.assertTrue(engine.speaking)

    async def test_stop_inside_question_is_not_an_interrupt_command(self):
        engine = await self.replay_interrupt("Leno, how can I stop talking so fast?")
        self.assertEqual(engine.turn, 2)
        await asyncio.wait_for(engine.speaker.started.wait(), 1)
        self.assertEqual(engine.model.messages[-1][-1]["content"],
                         "Leno, how can I stop talking so fast?")
