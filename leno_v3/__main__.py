"""LENO V3 command-line entry point and JSON-lines robot protocol."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .engine import Engine, Observation, ProfileMemory, SilentSpeaker
from .local import LocalSpeaker, OllamaModel, Tools


class RobotSpeaker:
    """Wait for the robot's explicit speech_done event; no motors controlled."""
    def __init__(self, stream=False):
        self.stream = stream
        self.part = 1
        self.pending: asyncio.Future | None = None

    async def speak(self, text):
        self.pending = asyncio.get_running_loop().create_future()
        try:
            await asyncio.wait_for(self.pending, timeout=90)
        finally:
            self.pending = None

    def done(self, part=None):
        if self.stream and (type(part) is not int or part != self.part):
            return False
        if self.pending and not self.pending.done():
            self.pending.set_result(None)
            return True
        return False

    async def stop(self):
        if self.pending and not self.pending.done():
            self.pending.cancel()


def unique_fields(pairs):
    event = {}
    for key, value in pairs:
        if key in event:
            raise ValueError("Duplicate event field")
        event[key] = value
    return event


async def robot_protocol(engine, speaker, camera=False):
    """Trusted local parent process only. One JSON request per line."""
    while True:
        line = await asyncio.to_thread(sys.stdin.readline, 16385)
        if not line:
            await engine.interrupt()
            return
        if len(line) > 16384 or not line.endswith("\n"):
            engine.event("error", message="Input line too long or incomplete")
            return
        try:
            event = json.loads(line, object_pairs_hook=unique_fields)
            if not isinstance(event, dict):
                raise ValueError("Expected JSON object")
            kind = event.get("type")
            if kind == "utterance":
                text = event["text"]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("Expected non-empty utterance")
                text.encode("utf-8")
                await engine.submit(text)
            elif kind == "observe":
                if camera:
                    raise ValueError("Local camera is the active observation source")
                if type(event.get("present", True)) is not bool:
                    raise ValueError("Expected boolean presence")
                await engine.observe(Observation(
                    event["track"], event.get("role", "guest"),
                    event.get("expression", "unknown"), event.get("position", "unknown")) if event.get("present", True)
                    else None)
            elif kind == "interrupt":
                turn = event.get("turn", engine.turn)
                if type(turn) is not int:
                    raise ValueError("Expected integer turn")
                if turn == engine.turn:
                    await engine.interrupt()
            elif kind == "speech_done":
                if type(event.get("turn")) is int and event["turn"] == engine.turn:
                    speaker.done(event.get("part"))
            elif kind == "status":
                engine.event("status", state=engine.state)
            elif kind == "reset":
                await engine.reset()
            elif kind == "shutdown":
                return
            else:
                raise ValueError("Unknown event type")
        except (KeyError, TypeError, ValueError, AttributeError, RecursionError) as exc:
            engine.event("error", message="Invalid robot event: " + str(exc)[:200])


async def ticks(engine):
    while True:
        await engine.tick()
        await asyncio.sleep(.15)


async def text_session(engine):
    print("Type your question. /reset, /quit to exit.", flush=True)
    while True:
        line = await asyncio.to_thread(sys.stdin.readline)
        if not line or line.strip() == "/quit":
            return
        if line.strip() == "/reset":
            await engine.reset()
        elif line.strip():
            try:
                await engine.submit(line.strip())
                await engine.wait_idle()
            except ValueError as exc:
                print(exc, file=sys.stderr)


def parse_args():
    parser = argparse.ArgumentParser(description="LENO V3 local conversational robot engine")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--voice", action="store_true")
    mode.add_argument("--robot-json", action="store_true")
    mode.add_argument("--enroll", action="store_true")
    parser.add_argument("--vision-model", help="Installed local Ollama vision model for explicit scene questions")
    parser.add_argument("--stream-speech", action="store_true", help="Robot acknowledges speech by turn and part")
    parser.add_argument("--fast", action="store_true", help="Shorter microphone pauses and single-beam decoding")
    parser.add_argument("--timings", action="store_true", help="Print accepted text to first speech event latency")
    parser.add_argument("--model", default="llama3.2:3b")
    parser.add_argument("--whisper", default="small.en")
    parser.add_argument("--camera", type=int, help="Enable webcam at this device index")
    parser.add_argument("--expressions", action="store_true", help="Enable optional DeepFace hints")
    parser.add_argument("--boss-model", type=Path, help="Explicit local LBPH owner template")
    parser.add_argument("--boss-threshold", type=float, default=50)
    parser.add_argument("--proactive", action="store_true")
    parser.add_argument("--headphones", action="store_true",
                        help="Allow mic barge-in; requires acoustic isolation/echo cancellation")
    parser.add_argument("--threshold", type=float, default=.018)
    parser.add_argument("--push-to-talk", action="store_true",
                        help="Press Enter to start and finish one voice question")
    parser.add_argument("--mic", type=int)
    parser.add_argument("--web", action="store_true", help="Enable external web search")
    parser.add_argument("--no-tts", action="store_true")
    parser.add_argument("--profile", help="Opt-in saved preferences for a private text session")
    args = parser.parse_args()
    if args.stream_speech and not args.robot_json:
        parser.error("--stream-speech is for robot JSON mode. Laptop voice already streams.")
    if args.vision_model and (args.camera is None or "cloud" in args.vision_model.lower()):
        parser.error("--vision-model requires --camera and a local model")
    if args.push_to_talk and (not args.voice or args.headphones):
        parser.error("--push-to-talk requires --voice without --headphones")
    if args.profile and (args.voice or args.robot_json or args.camera is not None):
        parser.error("--profile is only supported in private text sessions")
    if args.expressions and args.camera is None:
        parser.error("--expressions needs --camera")
    if args.robot_json and (args.expressions or args.headphones):
        parser.error("Send expression hints through robot observations. Headphones require voice mode.")
    if not 0 < args.threshold <= 1 or not 0 < args.boss_threshold <= 100:
        parser.error("Invalid sensor threshold")
    return args


async def run(args):
    model = OllamaModel(args.model)
    engine = warmup = None
    tasks = []
    def emit(event):
        if args.robot_json:
            print(json.dumps(event, ensure_ascii=True), flush=True)
        elif event["type"] == "latency" and args.timings:
            print("First speech event:", event["first_speech_ms"], "ms", flush=True)
        elif event["type"] == "search":
            print("Searching:", event["query"], flush=True)
        elif event["type"] == "sources":
            print("Search:", event["status"], event["checked"], flush=True)
            for i, item in enumerate(event["items"], 1):
                print(f"[{i}] {item['title']} {item['date']}\n    {item['url']}", flush=True)
        elif event["type"] == "speech":
            print("LENO:", event["text"], flush=True)
        elif event["type"] == "transcript":
            print("You:", event["text"], flush=True)
        elif event["type"] in {"error", "presence", "microphone_ready", "camera_ready"}:
            print(event, file=sys.stderr, flush=True)
    try:
        await model.start()
        if args.vision_model and not {args.vision_model, args.vision_model + ":latest"} & model.installed:
            raise RuntimeError("Install your local vision model first: ollama pull " + args.vision_model)
        warmup = asyncio.create_task(model.warm())
        speaker = RobotSpeaker(args.stream_speech) if args.robot_json else (
            LocalSpeaker() if args.voice and not args.no_tts else SilentSpeaker())
        memory = ProfileMemory(Path.home() / ".leno" / "preferences.sqlite3") if args.profile else None
        engine = Engine(model, speaker, emit, tool=Tools(args.web),
                        memory=memory, profile=args.profile, proactive=args.proactive,
                        stream=args.voice or args.stream_speech, vision_model=args.vision_model)
        tasks.append(asyncio.create_task(ticks(engine)))
        if args.camera is not None:
            from .sensors import webcam
            tasks.append(asyncio.create_task(webcam(
                engine, args.camera, args.boss_model, args.expressions, args.boss_threshold)))
        if not args.robot_json:
            print("Live search enabled. Public queries go to external services." if args.web
                  else "Live search off. Use --web for online information.", flush=True)
        engine.event("ready", version="3.2-dev", stream=args.stream_speech)
        if args.robot_json:
            session = asyncio.create_task(robot_protocol(engine, speaker, args.camera is not None))
        elif args.voice:
            from .sensors import microphone
            session = asyncio.create_task(microphone(
                engine, args.threshold, args.headphones, args.mic, args.whisper, args.push_to_talk, args.fast))
        else:
            session = asyncio.create_task(text_session(engine))
        tasks.append(session)
        # A sensor failure surfaces immediately; it cannot leave an apparently
        # ready assistant stuck forever.
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        if warmup:
            tasks.append(warmup)
        for task in tasks:
            task.cancel()
        if engine:
            await engine.close()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await model.close()


def main():
    args = parse_args()
    try:
        if args.enroll:
            from .sensors import enroll
            path = args.boss_model or Path.home() / ".leno" / "boss_model.yml"
            if enroll(path, args.camera or 0):
                print("Local template saved:", path)
            return
        asyncio.run(run(args))
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print("LENO startup/runtime error:", exc, file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
