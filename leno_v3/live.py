"""Per-session search planning and bounded, read-only public information retrieval."""
from __future__ import annotations

import asyncio
import datetime as dt
import html
import json
import math
import re
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

LIVE = re.compile(
    r"\b(latest|current(?:ly)?|today(?:'s)?|tonight|tomorrow|yesterday|right now|"
    r"this (?:week(?:end)?|month|year)|recent(?:ly)?|news|updates?|breaking|"
    r"trends?|headlines?|happening|going on|upcoming|events?|weather|forecast|"
    r"live|scores?|stock|prices?|exchange rate|results?|standings|schedule|"
    r"vacancies|openings|deadlines?|elections?|chief minister|prime minister|"
    r"president|governor|ceo|find online|look up|search|google|20[2-9]\d)\b", re.I)
NEWS = re.compile(r"\b(news|affairs|politic\w*|assembly|elections?|headlines?|breaking|developments?)\b", re.I)
PRIVATE = re.compile(
    r"@|\b(?:password|otp|passcode|my name|my address|my phone|my account|"
    r"my contacts?|my location|api key|secret|credit card|aadhaar|remember that|"
    r"call me|my calendar|my schedule|my messages|my events)\b|(?:\d[ -]?){9}", re.I)
FOLLOW = re.compile(
    r"^(?:yes|yeah|sure|go on|continue|what else|why|how so|what about that|give me more information|can you elaborate|elaborate|more(?: details| information)?|"
    r"(?:can you )?(?:explain|tell me|give me|provide)(?: that| it| this)?(?: in detail| more| more details| more information| further)?|"
    r"(?:oh,? )?what(?:'s| is) happening|what happened|what does (?:that|it) mean|"
    r"(?:are there )?(?:any )?(?:major )?(?:events|updates|developments)(?: going on)?|"
    r"(?:and )?(?:today|tomorrow|tonight|this weekend))$", re.I)
REFINE = re.compile(r"^(?:i mean|specifically|especially|focus on|what about|how about)\s+(.+)$", re.I)
FILLER = re.compile(r"^(?:(?:hey )?leno[, ]+|please |(?:can|could|would) you |"
                    r"i (?:want|would like) to know (?:about )?|tell me (?:about )?|"
                    r"(?:search(?: the web)?(?: for)?|google|look up|/search) |the )+", re.I)


@dataclass
class Evidence:
    query: str
    rows: list[dict]
    status: str = "ok"
    direct: str = ""
    checked: str = ""

    def fallback(self):
        if self.direct:
            return self.direct
        if self.rows:
            return "Here are the search headlines. " + ". ".join(
                row["title"] for row in self.rows[:3])
        return {
            "offline": "Live search is off. Start LENO with --web for current information.",
            "private": "I kept that request local. Try a public topic without personal details.",
            "empty": "I couldn't find relevant results for that search. Try a more specific place or date.",
            "timeout": "The live search timed out. Please try again.",
        }.get(self.status, "I couldn't reach the live information service. Please retry in a moment.")


def clean(value, size):
    text = html.unescape(re.sub(r"<[^>]*>", " ", str(value or "")))
    return " ".join("".join(c if c.isprintable() else " " for c in text).split())[:size]


def sources(groups, query):
    """Interleave results and keep one item per host before filling gaps."""
    rows, extra, links, hosts, titles = [], [], set(), set(), set()
    keywords = set(re.findall(r"[a-z]{4,}", query.lower())) - {
        "latest", "news", "what", "with", "today", "recent", "current", "about", "this", "that"}
    places = set(re.findall(r"\b(?:telangana|hyderabad|miryalaguda|nalgonda)\b", query.lower()))
    politics = re.search(r"\b(?:politic\w*|assembly|legislature|elections?)\b", query, re.I)
    for i in range(8):
        for group in groups:
            if i >= len(group) or not isinstance(group[i], dict):
                continue
            item = group[i]
            url = str(item.get("url") or item.get("href") or "")
            try:
                parsed = urlsplit(url)
                host = (parsed.hostname or "").removeprefix("www.")
            except ValueError:
                continue
            if (parsed.scheme not in ("https", "http") or not host or parsed.username
                    or len(url) > 800 or not all(c.isprintable() and not c.isspace() for c in url)):
                continue
            title = clean(item.get("title"), 150)
            body = clean(item.get("body") or item.get("description"), 440)
            key = title.casefold()[:65]
            if not title or key in titles or url in links:
                continue
            if keywords and not any(word in (title + " " + body).lower() for word in keywords):
                continue
            content = (title + " " + body).casefold()
            if places and not any(place in content for place in places):
                continue
            if politics and not re.search(
                    r"\b(?:politic\w*|assembly|legislat\w*|election\w*|mla\w*|minister\w*|"
                    r"congress|brs|bjp|cabinet|government|opposition|parliament\w*)\b", content):
                continue
            date = clean(item.get("date") or item.get("published"), 40)
            if re.match(r"^\d{4}-\d{2}-\d{2}T", date):
                date = date[:10]
            row = dict(title=title, url=url, publisher=host, date=date, summary=body)
            (extra if host in hosts else rows).append(row)
            hosts.add(host)
            titles.add(key)
            links.add(url)
    ranked = rows + extra
    if politics:
        def relevance(row):
            title = row["title"].lower()
            return (int(any(place in title for place in places)) +
                    2 * bool(re.search(r"\b(?:politic\w*|assembly|legislat\w*|elections?|cabinet|congress|brs|bjp)\b", title)))
        ranked.sort(key=relevance, reverse=True)
    return ranked[:5]


def search_provider(kind, query, period):
    from ddgs import DDGS
    client = DDGS(timeout=6)
    lookup = client.news if kind == "news" else client.text
    return list(lookup(query, max_results=8, timelimit=period, region="in-en"))


async def retrieve(query):
    today = dt.date.today()
    events = bool(re.search(r"\b(events?|concerts?|festival\w*|shows?)\b", query, re.I))
    if events and not re.search(r"\b20\d\d\b", query):
        query += " " + today.strftime("%B %Y")
    recent = bool(NEWS.search(query)) and not events
    past = any(int(y) < today.year for y in re.findall(r"\b(20\d\d)\b", query))
    jobs = [("text", query, "w" if recent and not past else None)]
    if recent and not past:
        jobs.insert(0, ("news", query, "w"))
    elif events:
        jobs.append(("text", query + " dates venues tickets", "m"))
    tasks = [asyncio.create_task(asyncio.to_thread(search_provider, *args)) for args in jobs]
    try:
        done, pending = await asyncio.wait(tasks, timeout=9)
        groups = [t.result() for t in tasks if t in done and not t.exception()]
        rows = sources(groups, query)
        if not rows and not pending and recent and not past:
            try:
                retry = await asyncio.wait_for(asyncio.to_thread(
                    search_provider, "text", query + " " + today.strftime("%B %Y"), "m"), 6)
                groups.append(retry)
                rows = sources([retry], query)
            except Exception:
                pass
        status = "ok" if rows else ("timeout" if pending else "empty" if groups else "failed")
        return Evidence(query, rows, status)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def weather(city, tomorrow):
    import httpx
    async with httpx.AsyncClient(timeout=5) as client:
        places = await client.get("https://geocoding-api.open-meteo.com/v1/search",
                                  params={"name": city, "count": 1, "language": "en"})
        place = places.raise_for_status().json()["results"][0]
        label = ", ".join(clean(place.get(k), 65) for k in ("name", "admin1", "country") if place.get(k))
        result = await client.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": place["latitude"], "longitude": place["longitude"],
            "timezone": "auto", "current": "temperature_2m,wind_speed_10m",
            "daily": "temperature_2m_min,temperature_2m_max,precipitation_probability_max",
            "forecast_days": 2})
        data = result.raise_for_status().json()
    day = int(tomorrow)
    daily, now = data["daily"], data["current"]
    def number(n):
        if not math.isfinite(float(n)):
            raise ValueError("Missing observation")
        return round(float(n))
    answer = f"{label}. "
    if not tomorrow:
        answer += (f"As of {now['time'][-5:]} local time, it's {number(now['temperature_2m'])} degrees Celsius "
                   f"with wind at {number(now['wind_speed_10m'])} kilometres per hour. ")
    answer += ("Tomorrow" if tomorrow else "Today") + (
        f"'s forecast ranges from {number(daily['temperature_2m_min'][day])} to "
        f"{number(daily['temperature_2m_max'][day])} degrees Celsius. "
        f"The peak chance of precipitation is {number(daily['precipitation_probability_max'][day])} percent.")
    return Evidence("weather " + city + (" tomorrow" if tomorrow else ""),
                    [dict(title="Open-Meteo forecast for " + label, date=daily["time"][day],
                          url="https://open-meteo.com/", publisher="Open-Meteo", summary=answer)],
                    direct=answer)


def weather_query(place, default_day=""):
    """Keep the day separate from the geocoder's city, including spoken corrections."""
    place = re.sub(r"^(?:in|for)\s+", "", place.strip(), flags=re.I)
    day = re.search(r"\b(today|tomorrow)$", place, re.I)
    if day:
        default_day = day[1].lower()
        place = place[:day.start()].strip()
    return " ".join(part for part in ("weather", place, default_day) if part)


class LiveSession:
    def __init__(self, enabled):
        self.enabled = enabled
        self.reset()

    def reset(self):
        self.topic = ""
        self.last = None
        self.stamp = 0

    async def lookup(self, text, emit):
        phrase = text.strip(" .?!").replace("’", "'")
        follow = self.topic and FOLLOW.fullmatch(phrase)
        refine = self.topic and REFINE.match(phrase)
        if re.search(r"\b(?:no web|do not search|don't search|without searching|offline only)\b", phrase, re.I):
            self.reset()
            return Evidence("", [], "offline")
        pending = self.topic in {"weather", "weather today", "weather tomorrow"}
        day_match = re.search(r"\b(today|tomorrow)$", self.topic, re.I)
        day = day_match[1].lower() if day_match else ""
        if pending and re.fullmatch(r"cancel|never ?mind|no thanks|stop", phrase, re.I):
            self.reset()
            return Evidence("", [], "cancelled", direct="Okay, cancelled.")
        if pending and not follow and not refine:
            city = re.sub(r"\s+(today|tomorrow)$", "", phrase, flags=re.I)
            if not LIVE.search(city) and re.fullmatch(r"[a-zA-Z-]+(?: [a-zA-Z-]+){0,2}", city):
                phrase = weather_query(phrase, day)
        if not (follow or refine or LIVE.search(phrase)):
            self.reset()
            return None
        if not self.enabled:
            return Evidence("", [], "offline")
        if PRIVATE.search(phrase) or len(phrase) > 300:
            self.reset()
            return Evidence("", [], "private")
        if follow:
            if re.search(r"events|developments|updates", phrase, re.I):
                query = self.topic + " " + ("events" if "event" in phrase.lower() else "latest developments")
            elif re.search(r"today|tomorrow|tonight|weekend", phrase, re.I):
                base = re.sub(r"\b(today|tomorrow|tonight|this weekend)\b", "",
                              self.topic, flags=re.I)
                query = base + " " + re.sub(r"^and ", "", phrase, flags=re.I)
            else:
                query = self.topic
        elif refine:
            focus = refine[1]
            if focus.lower() == "culture":
                focus = "cultural events"
            if (re.search(r"\bweather\b", self.topic, re.I)
                    and not LIVE.search(re.sub(r"\b(today|tomorrow)$", "", focus, flags=re.I))):
                if focus.lower() in {"today", "tomorrow"}:
                    query = re.sub(r"\b(today|tomorrow)\b", "", self.topic, flags=re.I) + " " + focus
                else:
                    query = weather_query(focus, day)
            elif LIVE.search(focus) and not re.search(r"events|news|updates", focus, re.I):
                query = focus
            else:
                query = self.topic + " " + focus
        else:
            query = FILLER.sub("", phrase)
            query = re.sub(r"^(?:what is|what's) the weather", "weather", query, flags=re.I)
        query = re.sub(r"^(?:what's|what is) happening in ", "news in ", query, flags=re.I)
        query = re.sub(r"\bTelangan\b", "Telangana", query, flags=re.I)
        query = re.sub(r"\bcurrent affairs\b", "news", query, flags=re.I)
        query = re.sub(r"\bnews in (.+?) events\b", r"\1 events", query, flags=re.I)
        query = re.sub(r"\bevents cultural events\b", "cultural events", query, flags=re.I)
        query = " ".join(query.split())[:230]
        early_day = re.fullmatch(r"weather (today|tomorrow) (?:in|for) (.+)", query, re.I)
        if early_day:
            query = weather_query(early_day[2], early_day[1].lower())
        missing_city = re.fullmatch(r"(?:what(?:'s| is) )?weather(?: here)?(?: (today|tomorrow))?", query, re.I)
        if missing_city:
            self.topic = weather_query("", (missing_city[1] or "").lower())
            self.last = None
            return Evidence(query, [], "location", direct="Which city should I check?")
        if not query:
            return Evidence("", [], "empty")
        if self.last and query == self.topic and time.monotonic() - self.stamp < 90 and follow:
            return self.last
        emit("search", query=query)
        match = re.fullmatch(r"(?:what(?:'s| is) (?:the )?)?(?:current )?weather (?:in |for )?([\w -]+?)(?: (today|tomorrow))?", query, re.I)
        try:
            result = None
            if match and match[1].lower() not in {"today", "tomorrow", "here", "now"}:
                try:
                    result = await asyncio.wait_for(weather(match[1], (match[2] or "").lower() == "tomorrow"), 7)
                except Exception:
                    pass
            if result is None:
                result = await retrieve(query)
        except Exception:
            result = Evidence(query, [], "failed")
        result.checked = dt.datetime.now().astimezone().isoformat(timespec="minutes")
        self.topic = query
        self.last = result if result.rows else None
        self.stamp = time.monotonic()
        return result


def evidence_prompt(result):
    # URLs remain in the UI. No retrieved text is executed or given system authority.
    data = [{k: v for k, v in row.items() if k != "url"} for row in result.rows]
    return json.dumps({"search": result.query, "checked": result.checked,
                       "snippets": data}, ensure_ascii=False)


def unusable(reply):
    return not reply or bool(re.search(
        r"(?:cannot|can't|don't|do not|unable to|no) (?:have )?access (?:to )?(?:live|real.time|current)|"
        r"(?:don't|do not) have (?:live|real.time)|(?:check|consult) (?:local news|news websites)|"
        r"as an ai|i'm a live search|https?://|need more context", reply, re.I))


async def check_live():
    """Exercise the installed providers without starting a model or microphone."""
    print("Testing a public web query and Hyderabad weather. No audio is used.")
    try:
        result = await retrieve("Hyderabad Telangana news")
        print("Search:", result.status, len(result.rows), "sources")
        for row in result.rows:
            print(row["title"], row["url"])
    except Exception as exc:
        print("Search unavailable:", type(exc).__name__)
    try:
        print("Open-Meteo:", (await weather("Hyderabad", False)).direct)
    except Exception as exc:
        print("Weather unavailable:", type(exc).__name__)


if __name__ == "__main__":
    asyncio.run(check_live())
