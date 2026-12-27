"""Replay intermittent detections with an injected clock."""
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
