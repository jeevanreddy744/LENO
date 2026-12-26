"""Small, transient visual context shared by the camera and conversation loop."""
import base64
import re
import time


def scene_question(text):
    return bool(re.search(
        r"\b(?:what (?:am i (?:holding|wearing|showing)|(?:do|can) you see|"
        r"(?:is|are) (?:in front of (?:me|you)|on (?:my|the) (?:desk|table)))|"
        r"what colou?r (?:is|are) (?:my|this|these|the)|"
        r"describe (?:the |my |this )?(?:scene|room|surroundings|view)|"
        r"look (?:at (?:this|my)|through (?:the |your )?camera)|"
        r"read (?:this|the sign|the label))\b", text, re.I))


class Frame:
    """Single replaceable JPEG. Accessed on the asyncio loop only."""
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.clear()

    def clear(self):
        self.jpeg = None
        self.captured = None

    def update(self, jpeg, captured):
        if jpeg and len(jpeg) <= 512_000:
            self.jpeg, self.captured = jpeg, captured
        else:
            self.clear()

    def image(self):
        if not self.jpeg or not 0 <= self.clock() - self.captured <= 1.5:
            self.clear()
            return None
        return base64.b64encode(self.jpeg).decode("ascii")


class Stability:
    """Require repeated observations and immediately separate different visitors."""
    def __init__(self):
        self.active = self.candidate = None
        self.count = self.misses = 0

    async def feed(self, engine, observation, ambiguous=False):
        if observation is None:
            self.misses += 1
            self.count, self.candidate = 0, None
            if ambiguous or self.misses >= 3:
                if self.active is not None:
                    await engine.observe(None)
                self.active = None
            return
        key = (observation.track, observation.role)
        if self.active is not None and key != self.active:
            await engine.observe(None)
            self.active = None
        self.misses = 0
        self.count = self.count + 1 if key == self.candidate else 1
        self.candidate = key
        if self.count >= 3:
            self.active = key
            await engine.observe(observation)
