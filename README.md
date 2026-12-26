# LENO

**A local voice assistant for human–robot conversation**

LENO listens through a microphone, generates replies with a local language model, and speaks them aloud. With a camera enabled, it can use visible cues to shape a greeting and distinguish an enrolled owner from a guest.

[Quick start](#quick-start) · [Robot integration](#robot-integration) · [V3 setup guide](https://github.com/jeevanreddy744/LENO/tree/leno-v3/leno_v3) · [Development status](https://github.com/jeevanreddy744/LENO/pull/1)

## Choose a version

| Version | Best for | Entry point |
| --- | --- | --- |
| Desktop assistant | Original Windows prototype with voice and vision | [main.py](main.py) |
| Browser demo | Trying voice and text through Streamlit and hosted Hugging Face inference | [public_demo](public_demo) |
| V3 development preview | Local conversation, interruptions, and robot integration | [leno-v3 branch](https://github.com/jeevanreddy744/LENO/tree/leno-v3/leno_v3) |

## Quick start

For a fresh installation, use the **V3 preview**. The instructions below use Windows PowerShell, Git, Python 3.12, and [Ollama](https://ollama.com/download). The local assistant requires no paid API key. Allow internet access for the initial downloads.

```powershell
git clone --branch leno-v3 --single-branch https://github.com/jeevanreddy744/LENO.git LENO-preview
Set-Location LENO-preview
py -3.12 -m venv .venv-v3
.\.venv-v3\Scripts\python.exe -m pip install -r leno_v3/requirements.txt
ollama pull llama3.2:3b
.\.venv-v3\Scripts\python.exe -m leno_v3
```

Start with a question like *“How does a robot measure distance?”* Then ask *“Can you explain that with an example?”* The second reply should use the topic from the first turn.

Press **Ctrl+C** to exit. To try voice mode, run the following command from the same directory. Whisper downloads its speech model on first use.

```powershell
.\.venv-v3\Scripts\python.exe -m leno_v3 --voice
```

### Explore V3

| Goal | How it works |
| --- | --- |
| Interrupt a reply | Wear headphones and use `--voice --headphones`. Playback stops after LENO recognizes a new utterance. |
| Greet a visitor | Use `--voice --camera 0 --proactive`. LENO waits for steady presence and limits repeated greetings. |
| Personalize greetings | Follow the [owner enrollment guide](https://github.com/jeevanreddy744/LENO/tree/leno-v3/leno_v3#optional-webcam-visual-cues-and-owner-enrollment) to enable “Boss” recognition. |
| Look up current information | Add `--web` to enable external search. Check important claims against the original sources. |
| Save a preference | In private text mode, use `--profile personal` and say *“Remember that I prefer short explanations.”* |

## Robot integration

V3 separates conversation from hardware control. A robot can send observations and speech transcripts to LENO, receive a generated reply, and signal when playback finishes.

```mermaid
flowchart LR
    A[Microphone or text] --> C[Conversation engine]
    B[Optional camera] --> C
    C <--> D[Local Ollama model]
    C --> E[Speech playback]
    C <-->|JSON lines| F[Robot host]
```

Run the simulator with Ollama available to inspect speech and gesture events without connecting a robot.

```powershell
.\.venv-v3\Scripts\python.exe -m leno_v3.simulate
```

The [robot protocol](https://github.com/jeevanreddy744/LENO/tree/leno-v3/leno_v3#robot-integration-json-lines) describes input events, turn identifiers, and playback acknowledgements. The robot host controls movement and enforces its own safety limits.

## Privacy and limitations

- Obtain permission before using the microphone or camera. V3 processes audio and camera frames locally. Web search sends queries to external providers, and the browser demo uses hosted inference.
- A facial expression is an uncertain visual cue. Face matching can misidentify a visitor. Keep authentication and access decisions separate from recognition.
- Enroll a fresh owner profile locally. Keep biometric templates, credentials, and personal preferences out of Git. V3 stores optional preferences unencrypted under `~/.leno/`.
- Physical robot integration and device-specific performance still need testing. Sign-language interpretation and autonomous messaging remain future work.

## Development

Run the V3 checks from the repository root after installation.

```powershell
.\.venv-v3\Scripts\python.exe -m compileall -q leno_v3
.\.venv-v3\Scripts\python.exe -m unittest leno_v3.test_engine -v
```

The tests cover follow-up context, guest separation, interruption, greeting frequency, preference storage, tool routing, and speech detection. They use simulated model and speaker interfaces.

---

Created by [Jeevan Reddy](https://github.com/jeevanreddy744)
