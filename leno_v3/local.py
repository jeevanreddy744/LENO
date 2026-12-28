"""Local model, bounded read-only tools and interruptible speech."""
from __future__ import annotations

import ast
import asyncio
import datetime as dt
import json
import math
import operator
import os
import re
import shutil
import sys

from .live import LiveSession


class OllamaModel:
    def __init__(self, model: str = "llama3.2:3b", timeout: float = 90):
        import httpx
        self.model = model
        self.client = httpx.AsyncClient(
            base_url="http://127.0.0.1:11434",
            timeout=httpx.Timeout(timeout, connect=3), trust_env=False)
        self.process = None

    async def start(self):
        import httpx
        try:
            response = await self.client.get("/api/tags", timeout=3)
            response.raise_for_status()
        except httpx.TransportError:
            binary = shutil.which("ollama")
            if not binary:
                raise RuntimeError("Install Ollama first, then pull " + self.model)
            kwargs = {"creationflags": 0x08000000} if os.name == "nt" else {}
            self.process = await asyncio.create_subprocess_exec(
                binary, "serve", stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL, **kwargs)
            for _ in range(40):
                await asyncio.sleep(.25)
                try:
                    response = await self.client.get("/api/tags", timeout=2)
                    response.raise_for_status()
                    break
                except httpx.TransportError:
                    continue
            else:
                raise RuntimeError("Ollama did not start. Run ollama serve.")
        names = {item.get("name") for item in response.json().get("models", [])}
        self.installed = names
        if self.model not in names and self.model + ":latest" not in names:
            raise RuntimeError("Model is not installed. Run: ollama pull " + self.model)

    async def answer(self, messages):
        return "".join([token async for token in self.tokens(messages)])

    async def tokens(self, messages, *, model=None):
        # Cancellation of the coroutine also closes the local streaming request.
        complete = False
        async with self.client.stream("POST", "/api/chat", json={
            "model": model or self.model, "messages": messages, "stream": True, "keep_alive": "10m",
            "options": {"temperature": .75, "num_predict": 240, "num_ctx": 4096},
        }) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line:
                    continue
                event = json.loads(line)
                if event.get("error"):
                    raise RuntimeError(str(event["error"]))
                piece = event.get("message", {}).get("content", "")
                if piece:
                    yield piece
                if event.get("done"):
                    complete = True
                    break
        if not complete:
            raise RuntimeError("Ollama stream ended prematurely")

    async def warm(self):
        # Load weights without sending conversation data or delaying microphone setup.
        try:
            r = await self.client.post("/api/generate", json={
                "model": self.model, "prompt": "", "keep_alive": "10m"})
            r.raise_for_status()
        except Exception:
            pass

    async def close(self):
        await self.client.aclose()
        if self.process and self.process.returncode is None:
            try:
                self.process.terminate()
                await asyncio.wait_for(self.process.wait(), timeout=3)
            except asyncio.TimeoutError:
                self.process.kill()
                await self.process.wait()
            except ProcessLookupError:
                pass


class LocalSpeaker:
    """Windows System.Speech or Linux eSpeak NG. No model text in shell code."""
    def __init__(self):
        self.process = None
        if os.name == "nt":
            # Pass speech as data, never as PowerShell source. This works
            # without a console or a redirected console input encoding.
            self.command = [
                "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                "$ErrorActionPreference='Stop'; "
                "Add-Type -AssemblyName System.Speech; "
                "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                "try { $s.SetOutputToDefaultAudioDevice(); $s.Volume=100; "
                "$s.Speak($env:LENO_SPEECH_TEXT) } finally { $s.Dispose() }"]
        else:
            binary = shutil.which("espeak-ng") or shutil.which("espeak")
            if not binary:
                raise RuntimeError("Install espeak-ng for Linux speech output.")
            self.command = [binary, "--stdin"]

    async def speak(self, text):
        windows = os.name == "nt"
        kwargs = {}
        if windows:
            kwargs.update(creationflags=0x08000000,
                          env=dict(os.environ, LENO_SPEECH_TEXT=text.replace(chr(0), "")))
        process = await asyncio.create_subprocess_exec(
            *self.command, stdin=asyncio.subprocess.DEVNULL if windows else asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
            **kwargs)
        self.process = process
        try:
            _, err = await process.communicate(None if windows else text.encode("utf-8"))
            if process.returncode:
                detail = err.decode(errors="replace").strip()[:220]
                raise RuntimeError(f"Speech output failed ({process.returncode}): {detail}")
        finally:
            if process.returncode is None:
                await self.stop()
            if self.process is process:
                self.process = None

    async def stop(self):
        process = self.process
        if process and process.returncode is None:
            try:
                process.terminate()
                await asyncio.wait_for(process.wait(), timeout=1)
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
            except ProcessLookupError:
                pass


OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Mod: operator.mod,
       ast.FloorDiv: operator.floordiv, ast.Pow: operator.pow}


def calculate(text):
    if len(text) > 100:
        raise ValueError("Expression too long")
    tree = ast.parse(text, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 40:
        raise ValueError("Expression too complex")

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = node.value
        elif isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            value = visit(node.operand)
            if isinstance(node.op, ast.USub):
                value = -value
        elif isinstance(node, ast.BinOp) and type(node.op) in OPS:
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and (abs(b) > 12 or abs(a) > 10**6):
                raise ValueError("Exponent exceeds bounds")
            value = OPS[type(node.op)](a, b)
        else:
            raise ValueError("Only arithmetic is supported")
        if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 10**15:
            raise ValueError("Result exceeds bounds")
        return value
    return visit(tree.body)


class Tools:
    def __init__(self, web_enabled=False):
        self.live = LiveSession(web_enabled)

    async def __call__(self, message, emit=lambda *args, **kwargs: None):
        result = self.local(message)
        if result is not None:
            self.live.reset()
            return result
        return await self.live.lookup(message, emit)

    def local(self, message):
        # Normalize only for local routing. Keep the original transcript for
        # conversational turns and live queries, including names and punctuation.
        text = message.lower().replace("’", "'").strip().rstrip(".?!").strip()
        text = re.sub(r"^(?:(?:hey|hi|hello)[, ]+)?leno[,.!?:\s]+", "", text)
        text = re.sub(r"^please[, ]+", "", text)
        text = re.sub(r"^(?:can|could|would) you[, ]+(?:please[, ]+)?", "", text)
        if re.search(r"^(?:send|share|call(?! me )|message|text|delete|open|turn on|turn off|remind)\b", text):
            return "External actions are not connected; nothing was executed."
        if re.search(r"^(?:what(?:'s| is) the time|what time is it|current time|"
                     r"what day is it|what date is it|today's date|current date)(?: now| today)?[.]*$", text):
            return dt.datetime.now().astimezone().isoformat(timespec="seconds")
        expression = re.sub(r"^(?:what is|what's|how much is|calculate|solve)\s+", "", text)
        expression = re.sub(r"\bmultiplied by\b|\btimes\b", "*", expression)
        expression = re.sub(r"\bdivided by\b|\bdivide by\b", "/", expression)
        expression = re.sub(r"\bplus\b", "+", expression)
        expression = re.sub(r"\bminus\b", "-", expression)
        expression = re.sub(r"\bmodulo\b", "%", expression)
        expression = expression.replace("^", "**").replace("×", "*").replace("÷", "/")
        expression = re.sub(r"(\d+(?:\.\d+)?)\s+percent of\s+(\d+(?:\.\d+)?)",
                            r"(\1/100*\2)", expression)
        expression = re.sub(r"(\d+(?:\.\d+)?)\s+squared\b", r"(\1**2)", expression)
        if re.fullmatch(r"[\d\s.+*/()%\-]+", expression) and re.search(r"\d", expression):
            try:
                return "Calculator result: " + str(calculate(expression))
            except (ArithmeticError, SyntaxError, ValueError) as exc:
                return "Calculator could not evaluate: " + str(exc)
        return None
