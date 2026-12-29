"""Overlap first-sentence playback with generation of the rest of the reply."""
import asyncio
import re
from contextlib import aclosing


def first_boundary(text):
    # Require whitespace after a terminator to avoid splitting decimals and URLs.
    for match in re.finditer(r'[.!?。！？](?:["”’])?(?=\s+\S)', text):
        start = text[:match.end()].strip()
        if len(start) < 12 or re.search(r"\b(?:Mr|Mrs|Dr|Ms|Prof|e\.g|i\.e|[A-Z])\.$", start):
            continue
        return match.end()
    return None


async def deliver(stream, say):
    raw, cut, first = "", None, None
    try:
        async with aclosing(stream):
            async for token in stream:
                raw += token
                if len(raw) > 3000:
                    raise ValueError("Model exceeded spoken reply limit")
                if first is None:
                    cut = first_boundary(raw)
                    if cut:
                        first = asyncio.create_task(say(raw[:cut].strip(), 1))
                        await asyncio.sleep(0)
        if first is not None:
            await first
        remaining = raw[cut or 0:].strip()
        if remaining:
            await say(remaining, 2 if cut else 1)
        return raw.strip()
    finally:
        if first is not None:
            if not first.done():
                first.cancel()
            await asyncio.gather(first, return_exceptions=True)
