"""Local, session-scoped commands. No persistence or network access."""
import datetime
import re

NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
AMOUNT = r"(\d{1,5}|an?|half|" + "|".join(NUMBERS) + ")"
PART = re.compile(AMOUNT + r"(?:-| )(second|minute|hour)s?", re.I)
UNITS = {"hour": 3600, "minute": 60, "second": 1}


def parse_duration(text):
    """Accept complete durations only, with units in descending order."""
    text = text.lower()
    seconds, labels = 0, []
    previous = 86400
    while text:
        match = PART.match(text)
        if not match:
            return None
        amount, unit = match.groups()
        scale = UNITS[unit]
        if scale >= previous:
            return None
        previous = scale
        n = (int(amount) if amount.isdigit() else NUMBERS.index(amount)
             if amount in NUMBERS else .5 if amount == "half" else 1)
        if n == 0 or n * scale < 1:
            return None
        seconds += int(n * scale)
        labels.append(f"{n} {unit}{'s' if n != 1 else ''}")
        text = text[match.end():]
        if text:
            joiner = re.match(r",? (?:and )?", text, re.I)
            if not joiner or joiner.end() == len(text):
                return None
            text = text[joiner.end():]
    return (seconds, " and ".join(labels)) if labels else None


def spoken_result(value):
    if not isinstance(value, str):
        return None
    if value.startswith("Calculator result: "):
        return value.split(": ", 1)[1]
    if value.startswith(("External actions are not connected", "Calculator could not evaluate")):
        return value
    if re.match(r"^\d{4}-\d\d-\d\dT", value):
        return datetime.datetime.fromisoformat(value).strftime("%A, %d %B %Y, %I:%M %p")
    return None


class SessionTasks:
    def __init__(self, clock):
        self.clock = clock
        self.entries = {}

    def clear(self):
        self.entries.clear()

    def due(self):
        if self.entries:
            key = min(self.entries, key=lambda k: self.entries[k][0])
            when, message = self.entries[key]
            if when <= self.clock():
                del self.entries[key]
                return "Reminder. " + message if message else f"Timer {key} is up."

    def command(self, text, history):
        text = re.sub(r"^(?:hey leno[, ]+|leno[, ]+|please |can you |could you )+", "",
                      text.strip().rstrip(".?!"), flags=re.I)
        if text.lower() in {"repeat that", "say that again", "repeat your last answer"}:
            return history[-1]["content"] if history else "There isn't a previous answer yet."
        if re.fullmatch(r"(?:list|show|check) (?:my )?(?:timers|reminders)", text, re.I):
            return " ".join(f"Timer {k} has {max(0, round(t-self.clock()))} seconds left."
                            for k, (t, _) in self.entries.items()) or "No active timers."
        cancel = re.fullmatch(r"cancel (?:timer|reminder) (\d{1,2})", text, re.I)
        if cancel:
            return "Cancelled." if self.entries.pop(int(cancel[1]), None) else "No such timer."
        if text.lower() == "cancel all reminders":
            self.entries = {k: v for k, v in self.entries.items() if not v[1]}
            return "All reminders cancelled."
        if text.lower() == "cancel all timers":
            self.clear()
            return "All timers and reminders cancelled."
        # Extra punctuation from speech recognition is accepted only for scheduling.
        text = re.sub(r"^(?:hey[, ]+)?leno[,.!?: ]+(?:(?:can|could) you )?(?:please )?",
                      "", text, flags=re.I)
        timer = re.fullmatch(r"(?:(?:set|start) )?(?:a )?timer (?:for )?(.+)", text, re.I)
        duration_first = re.fullmatch(r"(?:set|start) (?:a )?(.+) timer", text, re.I)
        before = re.fullmatch(r"remind me in (.+?) to (.+)", text, re.I)
        after = re.fullmatch(r"remind me to (.+) in (.+)", text, re.I)
        message = ""
        if timer or duration_first:
            duration = (timer or duration_first)[1]
        elif before:
            duration, message = before.groups()
        elif after:
            message, duration = after.groups()
        elif re.match(r"^(?:remind me|(?:set|start) (?:a )?timer)\b", text, re.I):
            duration = ""
        else:
            return None
        parsed = parse_duration(duration)
        if not parsed:
            return "Nothing scheduled. Give a duration in hours, minutes or seconds."
        seconds, label = parsed
        if not 1 <= seconds <= 86400 or len(message) > 200 or len(self.entries) >= 10:
            return "Nothing scheduled. Limit ten timers, one second to one day, and 200 characters."
        key = next(i for i in range(1, 11) if i not in self.entries)
        self.entries[key] = self.clock() + seconds, message
        return f"Timer {key} set for {label}."
