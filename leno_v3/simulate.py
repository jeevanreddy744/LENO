"""Exercise the robot speech/gesture event contract with a local model."""
import asyncio
import json

from .engine import Engine, Observation
from .local import OllamaModel, Tools


async def main():
    model = OllamaModel()
    engine = Engine(model, emit=lambda event: print(json.dumps(event), flush=True),
                    tool=Tools())
    try:
        await model.start()
        await engine.observe(Observation("demo-person", "guest", "happy"))
        await engine.submit("Hi, my name is Rahul. Can you explain Pythagoras simply?")
        await engine.wait_idle()
        await engine.submit("Could you give me a different example?")
        await engine.wait_idle()
        await engine.observe(None)
    finally:
        await engine.close()
        await model.close()


if __name__ == "__main__":
    asyncio.run(main())
