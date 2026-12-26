"""Local, session-scoped commands. No persistence or network access."""
import datetime
import re

NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
AMOUNT = r"(\d{1,5}|an?|half|" + "|".join(NUMBERS) + ")"
DURATION = AMOUNT + r" (second|minute|hour)s?"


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
        match = re.fullmatch(r"(?:set |start )?(?:a )?timer (?:for )?" + DURATION, text, re.I)
        message = ""
        if match:
            amount, unit = match.groups()
        else:
            match = re.fullmatch(r"remind me in " + DURATION + r" to (.+)", text, re.I)
            if match:
                amount, unit, message = match.groups()
            else:
                match = re.fullmatch(r"remind me to (.+) in " + DURATION, text, re.I)
                if not match:
                    if re.match(r"^(?:remind me|(?:set|start) (?:a )?timer)\b", text, re.I):
                        return "Nothing scheduled. Give a duration in seconds, minutes or hours."
                    return None
                message, amount, unit = match.groups()
        amount, unit = amount.lower(), unit.lower()
        n = (int(amount) if amount.isdigit() else NUMBERS.index(amount)
             if amount in NUMBERS else .5 if amount == "half" else 1)
        seconds = n * {"second": 1, "minute": 60, "hour": 3600}[unit]
        if not 1 <= seconds <= 86400 or len(message) > 200 or len(self.entries) >= 10:
            return "Nothing scheduled. Limit ten timers, one second to one day, and 200 characters."
        key = next(i for i in range(1, 11) if i not in self.entries)
        self.entries[key] = self.clock() + seconds, message
        return f"Timer {key} set for {n} {unit}{'s' if n != 1 else ''}."
