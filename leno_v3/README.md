# LENO V3 — Human–robot conversational intelligence

Development preview. V3 is a local-first software engine for robots, not a robot
controller. The original desktop and Streamlit demo are unchanged. No paid API
key is required. Internet is needed for downloads and optional web search.

## Quick start (Windows PowerShell)

Use Python 3.12 and install Ollama from https://ollama.com/download. From the
repository root:

```powershell
py -3.12 -m venv .venv-v3
.\.venv-v3\Scripts\python.exe -m pip install -r leno_v3/requirements.txt
ollama pull llama3.2:3b
.\.venv-v3\Scripts\python.exe -m leno_v3
```

The default mode is text chat. LENO starts Ollama locally if needed and checks
that the chosen model exists. It does not download models silently. To use the
mic and Windows speakers:

```powershell
.\.venv-v3\Scripts\python.exe -m leno_v3 --voice
```

Use a quiet room. Adjust `--threshold 0.012` if your speech is too quiet.
Whisper downloads its model on first use. It is English-only by default.
The microphone uses silence endpointing rather than a fixed eight-second
recording. With open speakers, V3 ignores new microphone input during search, generation
and speech. Wait for the answer to finish before asking the next question.
For noisy rooms use `python -m leno_v3 --voice --web --push-to-talk`. Press
Enter to start, speak after the prompt, and press Enter again to finish.
Only the first 15 seconds are used. Enter `/quit` at the recording prompt to exit.
Whisper uses a wider beam and discards low-confidence segments, which can
increase latency or miss quiet speech. The console shows the raw transcript
and the final search query separately.
 **For barge-in, use headphones** and add `--headphones`; the assistant
interrupts after recognizing an utterance. Say “Hey LENO, please stop talking”
or “Wait” to interrupt without starting another answer. A delayed stop applies
only to the turn active when you started speaking. Longer questions like
“How can I stop talking so fast?” still receive a reply.
A robot with acoustic echo cancellation can supply its own speech transcripts.
Linux speech uses eSpeak NG (install from the system package manager);
Windows uses the built-in System.Speech. Use `--no-tts` to troubleshoot.

### Optional webcam, visual cues and owner enrollment

```powershell
.\.venv-v3\Scripts\python.exe -m leno_v3 --enroll
.\.venv-v3\Scripts\python.exe -m leno_v3 --voice --camera 0 --boss-model "$HOME/.leno/boss_model.yml" --proactive
```

Enrollment takes 60 samples spaced apart, with only you in frame. No raw images
are saved. The template stays outside the repository; do not use the legacy
template included in Git. Slowly vary head angle and lighting. Face matching
is experimental, not safe for authorization or access control. A guest or
unverified person must not be granted private access based on a face match.
The tracker uses spatial continuity, not guest biometric re-identification:
a guest replaced at the same position without a gap may not be distinguished.
The camera requires repeated observations before assigning a role; if multiple
faces are visible it won't select one arbitrarily.

To enable estimated facial-expression hints, install the optional dependencies:

```powershell
.\.venv-v3\Scripts\python.exe -m pip install -r leno_v3/requirements-expressions.txt
.\.venv-v3\Scripts\python.exe -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
.\.venv-v3\Scripts\python.exe -m pip install --force-reinstall --no-deps opencv-contrib-python==4.11.0.86
.\.venv-v3\Scripts\python.exe -m leno_v3 --voice --camera 0 --boss-model "$HOME/.leno/boss_model.yml" --expressions --proactive
```

DeepFace may download weights and is more CPU-intensive. Only visible expression
cues are passed to the model; they do not establish feelings or mental states.
Expression analysis can be disabled while retaining face detection.

## Live information

Run `python -m leno_v3 --voice --web` from the V3 environment. Leave out
`--voice` to test with typed questions. Internet access is optional for local chat.
Use `python -m leno_v3.live` to test two public Hyderabad queries without Ollama.

Try asking “What's happening in Hyderabad?”, then “Are there any major events
going on?” and “I mean culture.” The console shows each search query, lookup
status, retrieval time and source links. Say “Tell me more” to reuse recent
evidence for up to 90 seconds. For a fresh lookup say “Search for Hyderabad
cultural events this weekend.” Use `/reset` in text mode to clear the session.

- Public searches use DDGS. Recent news uses news and web searches concurrently.
  Search excerpts can be incomplete, inaccurate or out of date. Open the linked
  sources before relying on schedules, dates or other consequential details.
- Named-city weather uses [Open-Meteo](https://open-meteo.com/) geocoding and
  forecasts with search fallback. Check the returned city for ambiguous names.
- With `--web`, matching utterances and follow-up terms can be sent to outside
  services. Sensitive-term filters are incomplete. Leave web off for private
  conversations. Robot clients can consume `search` and `sources` events.
- Timeouts, empty results and offline mode are reported explicitly. Provider
  availability depends on your network. No API key is needed for personal testing.

## Architecture

```text
mic / text / robot events -> Engine (async session + turn controller)
camera observations ------> |              |
                            |              +--> read-only tools
                            +--> local Ollama --> speech event / playback
                            +--> bounded gesture hints (attentive, nod)
```

A new utterance cancels an unfinished generation or speech. An identity change
or missing observation clears the previous session. Proactive greetings are
generated by the model after stable presence, once per visit and with a cooldown.
The last 16 conversation messages are kept in RAM only. Dialogue is generated
at runtime, not scripted. The optional calculator, local clock and web search
provide data to the model; it may still make mistakes. Enable search with
`--web`; this sends search queries to external providers and uses snippets,
not verified full articles. It is off by default.

## Robot integration (JSON lines)

A robot host launches `python -m leno_v3 --robot-json --proactive` as a trusted
local subprocess. Send one JSON object per newline on stdin and read one JSON
object per line from stdout. Diagnostic errors appear on stderr. The robot owns
its sensors, speaker and motor controller. It may use its own ASR and TTS; LENO
does not assume a specific robot brand, ROS distribution or motor protocol.

Input events:

| Type | Fields | Behaviour |
|---|---|---|
| observe | track, role (owner/guest), expression, present | Stable person observation; refresh within 6 seconds. |
| utterance | text | Supersedes old response. |
| interrupt | none | Cancel generation/playback. |
| speech_done | turn | Acknowledge completion of the matching speech event. |
| reset | none | Clear session and stop response. |
| status | none | Emit current state. |
| shutdown | none | Cancel response and exit. |

Example exchange (robot sends first two, LENO emits third):
```json
{"type":"observe","track":"visitor-1","role":"guest","expression":"happy"}
{"type":"utterance","text":"My name is Rahul. What can you do?"}
{"type":"speech","turn":1,"text":"<generated response>"}
```

When playback ends, the robot sends `{"type":"speech_done","turn":1}`.
On `speech_stop`, stop playing that turn immediately; ignore stale speech/gesture
events for older turns. Gesture events carry bounded semantic cues and duration,
not joint positions; a robot adapter maps them to safe, manufacturer-approved
motions or ignores them. Always enforce robot-local collision avoidance, motion
limits, emergency stop and authorization. No messaging, location sharing,
contact access, arbitrary shell execution or physical action is implemented.
The protocol is a local subprocess boundary, not an authenticated network API.
Do not expose it to untrusted remote clients.

## Memory and privacy

Private text mode optionally accepts `--profile jeevan`; then say
"remember that I prefer simple explanations" to save that explicit preference,
or "forget my preferences" to delete the profile's notes. Preferences are
stored unencrypted in `~/.leno/preferences.sqlite3`. This is intentionally
disabled for camera, microphone and robot modes to prevent sharing the wrong
person's long-term memory. Do not store secrets. Obtain participants' consent
before enabling camera/microphone. V3 does not save raw audio or frames; local
console events may show transcripts. The V1/V2 Git history includes a personal
LBPH template in `data/boss_model.yml`; the V3 runtime does not load it. Remove
that tracked template and review history separately if privacy is a concern.

## Verification

```
python -m compileall -q leno_v3
python -m unittest discover -s leno_v3 -t . -v
python -m leno_v3.simulate
```

The unit tests use a simulated model and speakers, check cancellation, identity
expiry and isolation, greeting throttling, opt-in memory, tool routing and
audio endpointing. The simulator requires the real local Ollama model. Physical
microphone, webcam, Windows speech, facial accuracy, real model latency and
physical robot movement still require device-level testing. This is not a
production-certified robotics system. Sign-language understanding, speaker
identification, full-duplex echo cancellation, ROS-specific integration and
automated external actions remain future work.

## V3.2 voice and camera

From the repository root in the installed environment:

```powershell
.\.venv-v3\Scripts\python.exe -m leno_v3 --voice --web --camera 0 --proactive --timings
```

The camera reports stable presence and frame-relative left/center/right attention.
Use the owner and expression options above for those features. Allow camera
access only with consent. A group clears the selected visitor. By default,
no image goes to the language model. To ask about objects, add
`--vision-model MODEL_TAG` with an installed offline, image-capable Ollama
model and a trusted local server. A direct visual question sends one recent
JPEG to localhost. Verify model provenance and disable cloud forwarding.
The latest JPEG is replaced in memory. Scene descriptions may remain in
conversation history. Avoid showing documents, faces or private screens.
The program cannot guarantee accurate recognition or real-world safety.

Voice starts ordinary answers at a sentence boundary while generation continues.
Search summaries complete first to allow fallback checks. Timings measure
accepted text to first playback request, excluding ASR and speaker startup.
A background warm-up asks Ollama to retain the model for ten minutes.

Robot hosts may pass `--stream-speech` with `--robot-json`. Acknowledge
each speech part with both its turn and part, for example
`{"type":"speech_done","turn":1,"part":1}`. Wait for `speech_end` for
the entire reply. Without this option the original one-ack protocol remains.
Optional observation field `position` is left, center, right or unknown. Listen
for `attention` and `latency` events. Camera coordinates are relative to
the image. Only the robot host may map cues to physical movement.

### Fast voice and robot setup

Add `--fast` to voice mode for a 360 ms end-of-speech pause instead of
540 ms and one decoding beam instead of three. It can cut off longer pauses
and mishear names. Omit it if accurate speech capture matters more.
The setting does not change the language model or bypass voice activity detection.

A robot with a local USB camera and its own speech hardware can run
`python -m leno_v3 --robot-json --camera 0 --stream-speech --proactive`.
Supply transcripts over stdin and acknowledge playback for each part. When
a local camera owns tracking, host observation events are rejected. To
supply your own face or expression hints, omit the local camera. Use
`{"type":"interrupt","turn":3}` to cancel only turn 3. An interrupt without
a turn stops the active reply. On speech_stop, stop audio and drop queued
parts for that turn. Ignore stale acknowledgements.

### Local commands

| Say | Effect |
| --- | --- |
| What is 47 times 24? | Returns 1128 without generating text |
| What time is it? | Uses the computer's clock |
| Repeat that | Replays the last completed conversational reply |
| Set a five-minute timer | Starts a numbered timer |
| Set a timer for one minute and 15 seconds | Starts a 75-second timer |
| Remind me in 10 minutes to check the oven | Announces a reminder when idle |
| List timers | Reads remaining times |
| Cancel timer 1 | Removes that entry |
| Cancel all timers | Clears timers and reminders |

The program still checks Ollama at startup. These commands bypass generation
and web search. Up to ten entries can run for one second to 24 hours. Use
digits or number words from one to twenty. For timers and reminders, combine
units from largest to smallest, using each unit once. Reminder details stay out of
chat history but can appear in console transcripts and be heard nearby.
Reset, loss of an established visitor, visitor changes and shutdown clear
the timers. Alerts can be delayed or interrupted. Use a dedicated alarm
for anything critical.

### Intermittent camera and microphone input

An established guest can leave the detector's view for less than two seconds
and return at the same position without restarting the conversation. LENO
pauses automatic greetings during missing frames. A group or different track
clears the previous visitor. Owner tracking keeps the shorter three-miss
limit. A different person taking the same spot during a brief gap can still
be confused with the previous guest. Use reset between visitors.

If the microphone is nearly silent during the first ten seconds of listening,
LENO prints the peak input level. A separate message reports audio that
produced no clear transcript. Use `--push-to-talk` to bypass the volume gate.
For conversation without automatic greetings, omit `--proactive`.
