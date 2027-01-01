"""Optional local microphone and webcam adapters. No raw media is persisted."""
from __future__ import annotations

import asyncio
import math
import re
import time
from pathlib import Path

from .engine import Observation
from .perception import Stability, GUEST_GAP


class Segmenter:
    """Energy gate + silence endpointing, with a short speech pre-roll.

    PCM blocks should be 30 ms, mono float32. The threshold is configurable;
    Whisper VAD rejects additional non-speech during transcription.
    """
    def __init__(self, threshold=.018, silence_blocks=18, max_blocks=400):
        from collections import deque
        self.threshold = threshold
        self.silence_blocks = silence_blocks
        self.max_blocks = max_blocks
        self.pre = deque(maxlen=8)
        self.parts = []
        self.voiced = 0
        self.quiet = 0
        self.streak = 0

    def reset(self):
        self.pre.clear()
        self.parts.clear()
        self.voiced = self.quiet = self.streak = 0

    def feed(self, block):
        import numpy as np
        loud = bool(np.sqrt(np.mean(np.square(block))) >= self.threshold)
        if not self.parts:
            self.pre.append(block)
            self.streak = self.streak + 1 if loud else 0
            if self.streak >= 3:
                self.parts = list(self.pre)
                self.voiced = self.streak
            return None
        self.parts.append(block)
        self.voiced += int(loud)
        self.quiet = 0 if loud else self.quiet + 1
        if self.quiet >= self.silence_blocks or len(self.parts) >= self.max_blocks:
            utterance = np.concatenate(self.parts) if self.voiced >= 4 else None
            self.reset()
            return utterance
        return None


def normalize_spoken_query(text):
    """Limit recognizer corrections to specific, well-defined contexts."""
    if re.search(r"\b(?:politic\w*|assembly|legislature|election\w*)\b", text, re.I):
        text = re.sub(r"\b(?:tangana[- ]ley|telangan|telengana)\b", "Telangana", text, flags=re.I)
        text = re.sub(r"\bTelangana state of assembly\b", "Telangana Assembly", text, flags=re.I)
        text = re.sub(r"^(?:(?:can|could) you )?provide (?:water to|me with|information about) the (latest political trends in\s+)",
                      r"\1", text, flags=re.I)
    return text


def mic_available(engine, headphones, recorded_turn):
    return headphones or (engine.state == "idle" and recorded_turn == engine.turn)


def stop_request(text):
    """Only standalone playback commands. Leave longer requests intact."""
    words = re.sub(r"[,.!?:\s]+", " ", text.casefold()).strip()
    return bool(re.fullmatch(
        r"(?:(?:hey |hi )?leno )?(?:(?:can|could|would) you )?(?:please )?"
        r"(?:stop(?: speaking| talking)?|wait)(?: please)?", words))


def decode_speech(whisper, sound, fast=False):
    import numpy as np
    segments, _ = whisper.transcribe(
        sound.astype(np.float32), language="en", beam_size=1 if fast else 3, temperature=0.0,
        vad_filter=True, condition_on_previous_text=False)
    return " ".join(segment.text.strip() for segment in segments
                    if segment.avg_logprob >= -1.0 and segment.no_speech_prob < .65).strip()


async def microphone(engine, threshold=.018, headphones=False, device=None,
                     model="small.en", push_to_talk=False, fast=False):
    import sounddevice as sd
    from faster_whisper import WhisperModel
    import numpy as np

    loop = asyncio.get_running_loop()
    whisper = await asyncio.to_thread(
        WhisperModel, model, device="cpu", compute_type="int8")
    blocks = asyncio.Queue(maxsize=80)
    utterances = asyncio.Queue(maxsize=2)
    segmenter = Segmenter(threshold, silence_blocks=12 if fast else 18)

    def accept(block):
        if blocks.full():
            blocks.get_nowait()
        blocks.put_nowait(block)

    def callback(indata, frames, time_info, status):
        if not loop.is_closed():
            loop.call_soon_threadsafe(accept, indata[:, 0].copy())

    if push_to_talk:
        return await manual_microphone(engine, whisper, sd, device, fast)

    decoding = False

    async def transcribe():
        nonlocal decoding
        while True:
            sound, started_turn, session = await utterances.get()
            decoding = True
            engine.input_busy = True
            try:
                text = await asyncio.to_thread(decode_speech, whisper, sound, fast)
                if text and session == engine.session_id and mic_available(engine, headphones, started_turn):
                    # A confirmed utterance interrupts an active answer.
                    engine.event("transcript", text=text)
                    if stop_request(text):
                        await engine.interrupt(expected_turn=started_turn)
                    else:
                        await engine.submit(normalize_spoken_query(text))
                elif not text and session == engine.session_id:
                    engine.event("error", message="Audio captured but no clear speech recognized.")
            except Exception as exc:
                engine.event("error", message="Microphone transcription: " + str(exc)[:200])
            finally:
                decoding = False
                engine.input_busy = bool(segmenter.parts) or not utterances.empty()

    worker = asyncio.create_task(transcribe())
    tail_until = 0.0
    try:
        with sd.InputStream(samplerate=16000, channels=1, dtype="float32",
                            blocksize=480, device=device, callback=callback):
            engine.event("microphone_ready", headphones=headphones, threshold=threshold)
            peak, listened = 0.0, 0.0
            warned = False
            while True:
                block = await blocks.get()
                if not headphones:
                    if engine.speaking:
                        tail_until = time.monotonic() + .35
                    if not mic_available(engine, headphones, engine.turn) or time.monotonic() < tail_until:
                        segmenter.reset()
                        engine.input_busy = decoding or not utterances.empty()
                        continue
                if not warned:
                    peak = max(peak, float(np.sqrt(np.mean(np.square(block)))))
                    listened += len(block) / 16000
                    if listened >= 10:
                        if peak < threshold and peak < .002:
                            engine.event("error", message=(
                                "No audio crossed the speech threshold. Check the selected microphone "
                                "or try --push-to-talk."), peak_rms=round(peak, 5))
                        warned = True
                if not segmenter.parts and not segmenter.streak:
                    recording_session = engine.session_id
                    recording_turn = engine.turn
                if recording_session != engine.session_id:
                    segmenter.reset()
                    continue
                sound = segmenter.feed(block)
                engine.input_busy = decoding or bool(segmenter.parts) or not utterances.empty() or sound is not None
                if sound is not None:
                    if utterances.full():
                        utterances.get_nowait()
                    utterances.put_nowait((sound, recording_turn, recording_session))
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)


async def manual_microphone(engine, whisper, sd, device, fast=False):
    """Open the stream only during a user-initiated recording."""
    import numpy as np
    while True:
        try:
            command = await asyncio.to_thread(input, "Enter to record, /quit to exit > ")
        except EOFError:
            return
        if command.strip() == "/quit":
            return
        engine.input_busy = True
        try:
            await engine.wait_idle()
            blocks = []
            def collect(indata, frames, timing, status):
                if len(blocks) < 500:
                    blocks.append(indata[:, 0].copy())
            turn, session = engine.turn, engine.session_id
            with sd.InputStream(samplerate=16000, channels=1, dtype="float32",
                                blocksize=480, device=device, callback=collect):
                try:
                    await asyncio.to_thread(input, "Speak now (up to 15 seconds). Enter to finish > ")
                except EOFError:
                    return
            if not blocks:
                continue
            text = await asyncio.to_thread(decode_speech, whisper, np.concatenate(blocks), fast)
            if not text or session != engine.session_id or not mic_available(engine, False, turn):
                print("No clear speech captured. Try again.", flush=True)
                continue
            engine.event("transcript", text=text)
            await engine.submit(normalize_spoken_query(text))
            await engine.wait_idle()
        finally:
            engine.input_busy = False


def normalize_face(cv2, gray_face):
    # Match V3 enrollment and inference exactly.
    return cv2.resize(cv2.equalizeHist(gray_face), (200, 200))


class Camera:
    def __init__(self, index=0, model_path: Path | None = None,
                 expressions=False, threshold=50):
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError("Could not open camera")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if self.detector.empty():
            self.cap.release()
            raise RuntimeError("Could not load face detector")
        self.recognizer = None
        self.threshold = threshold
        if model_path:
            try:
                self.recognizer = cv2.face.LBPHFaceRecognizer_create()
                self.recognizer.read(str(model_path))
            except Exception:
                self.cap.release()
                raise
        self.expressions = expressions
        self.deepface = None
        self.last_expression = "unknown"
        self.last_expression_at = 0.0
        self.track = 0
        self.last_box = None
        self.last_role = None
        self.misses = 0
        self.frame_enabled = False
        self.jpeg = None
        self.captured = 0.0
        self.ambiguous = False
        self.expression_error = False

    def track_expired(self):
        if self.last_role == "guest":
            return self.captured - self.last_detection >= GUEST_GAP
        return self.misses >= 3

    def sample(self):
        cv2 = self.cv2
        ok, frame = self.cap.read()
        self.captured = time.monotonic()
        self.jpeg = None
        self.ambiguous = False
        if not ok:
            self.last_expression = "unknown"
            self.misses += 1
            if self.last_box is not None and self.track_expired():
                self.last_box = None
            return None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
        # Avoid assigning speech/identity to one arbitrary face in a group.
        self.ambiguous = len(faces) > 1
        if self.frame_enabled and not self.ambiguous:
            encoded, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 78])
            if encoded:
                self.jpeg = buf.tobytes()
        if len(faces) != 1:
            self.last_expression = "unknown"
            self.misses += 1
            if self.ambiguous or (self.last_box is not None and self.track_expired()):
                self.last_box = None
            return None
        if self.last_box is not None and self.track_expired():
            self.last_box = None
        self.last_detection = self.captured
        self.misses = 0
        x, y, w, h = map(int, faces[0])
        crop = gray[y:y+h, x:x+w]
        role = "guest"
        if self.recognizer is not None:
            label, distance = self.recognizer.predict(normalize_face(cv2, crop))
            if label == 1 and distance < self.threshold:
                role = "owner"
        center = (x + w/2, y + h/2)
        if (self.last_box is None or role != self.last_role or
                math.dist(center, self.last_box) > max(w, h) * .65):
            self.track += 1
            self.last_expression = "unknown"
            self.last_expression_at = 0
        self.last_box = center
        self.last_role = role
        if self.expressions and time.monotonic() - self.last_expression_at > 2:
            try:
                if self.deepface is None:
                    from deepface import DeepFace
                    self.deepface = DeepFace
                result = self.deepface.analyze(
                    frame[y:y+h, x:x+w], actions=["emotion"],
                    detector_backend="skip", enforce_detection=False,
                    silent=True)
                result = result[0] if isinstance(result, list) else result
                label = result.get("dominant_emotion", "unknown")
                confidence = result.get("emotion", {}).get(label, 0)
                if confidence >= 60:
                    self.last_expression = {"surprise": "surprised"}.get(label, label)
                else:
                    self.last_expression = "unknown"
            except Exception:
                self.expression_error = True
                self.expressions = False
                self.last_expression = "unknown"
            self.last_expression_at = time.monotonic()
        position = center[0] / gray.shape[1]
        side = "left" if position < .35 else "right" if position > .65 else "center"
        return Observation(str(self.track), role, self.last_expression, side)

    def close(self):
        self.cap.release()


async def webcam(engine, index, model_path, expressions, threshold):
    camera = Camera(index, model_path, expressions, threshold)
    stable = Stability()
    camera.frame_enabled = engine.frame is not None
    engine.event("camera_ready", scenes=camera.frame_enabled, expressions=expressions)
    try:
        while True:
            # Work off the conversation event loop. Shield to make sure the
            # driver's read is done before the camera is released.
            sample = asyncio.create_task(asyncio.to_thread(camera.sample))
            try:
                observation = await asyncio.shield(sample)
            except asyncio.CancelledError:
                await asyncio.gather(sample, return_exceptions=True)
                raise
            if camera.expression_error:
                engine.event("error", message="Expression model unavailable. Continuing with presence only.")
                camera.expression_error = False
            if time.monotonic() - camera.captured > 1.5:
                camera.last_expression = "unknown"
                observation = None
            await stable.feed(engine, observation, camera.ambiguous)
            if engine.frame is not None:
                engine.frame.update(camera.jpeg, camera.captured)
                camera.jpeg = None
            await asyncio.sleep(.12)
    finally:
        camera.close()
        if engine.frame is not None:
            engine.frame.clear()


def enroll(path: Path, index=0, samples=60):
    """Create a local LBPH template, no photographs saved."""
    import cv2
    import numpy as np
    camera = Camera(index)
    faces = []
    last = 0.0
    try:
        while len(faces) < samples:
            ok, frame = camera.cap.read()
            if not ok:
                raise RuntimeError("Camera capture failed")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            boxes = camera.detector.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
            if len(boxes) == 1:
                x, y, w, h = boxes[0]
                if time.monotonic() - last >= .25:
                    faces.append(normalize_face(cv2, gray[y:y+h, x:x+w]))
                    last = time.monotonic()
                cv2.rectangle(frame, (x,y), (x+w,y+h), (0,200,0), 2)
            cv2.putText(frame, f"Samples {len(faces)}/{samples}; Q cancels",
                        (10,30), cv2.FONT_HERSHEY_SIMPLEX, .6, (0,255,0), 2)
            cv2.imshow("LENO local owner enrollment", frame)
            if cv2.waitKey(1) & 255 == ord("q"):
                return False
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.train(faces, np.ones(len(faces), dtype=np.int32))
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.stem + ".tmp.yml")
        recognizer.write(str(temporary))
        temporary.replace(path)
        return True
    finally:
        camera.close()
        cv2.destroyAllWindows()
