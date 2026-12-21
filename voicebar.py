"""Voicebar: hold Right Option, speak, release — the words are typed into the focused field.

- Anywhere: hold Right Option, speak, let go. The transcript is typed into the app you were using.
- Window in front: press Space to start, Space again to stop.
Everything runs on this Mac: MLX Whisper for speech, Quartz for typing. No cloud, no model call.
"""
import os

# Offline Hugging Face: no metadata checks or telemetry to huggingface.co.
# Set before config / mlx_whisper / huggingface_hub are imported.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import fcntl
import re
import subprocess
import threading
import time

import numpy as np
import objc
import Quartz
import rumps
import sounddevice as sd
from AppKit import (NSApp, NSApplication, NSApplicationActivateIgnoringOtherApps, NSApplicationActivationPolicyAccessory,
                    NSBackingStoreBuffered, NSButton,
                    NSFloatingWindowLevel, NSFont, NSMakeRect, NSObject, NSPanel, NSTextField,
                    NSWindowCollectionBehaviorCanJoinAllSpaces, NSWindowCollectionBehaviorFullScreenAuxiliary,
                    NSWindowStyleMaskClosable, NSWindowStyleMaskTitled, NSWorkspace)
from ApplicationServices import AXIsProcessTrusted
from Foundation import NSThread
from pynput import keyboard

import config as C

RATE = 16000
ON_SPACE = None            # set to the app's toggle once the window exists
ON_HANDS_FREE = None       # set to the app's hands-free toggle once the window exists
TYPE_CHUNK = 20            # max UTF-16 code units per Quartz unicode event
SILENCE_RMS = 1e-5         # below this the microphone is delivering silence
VOICEBAR_APP = "/Users/gutchapa/projects/voicebar/Voicebar.app"
MAX_RECORD_SECONDS = 120   # hard cap so a missed key-up can't record forever
FOCUS_WAIT_S = 0.5         # how long to wait for the target app to become frontmost
TAIL_GRACE_S = 0.15        # keep recording briefly after key release so the last syllable isn't clipped
MAX_GAIN = 12.0            # max software boost (~21.5 dB) for quiet/whispered speech
NOISE_TAGS = re.compile(
    r"\[(?:BLANK_AUDIO|SILENCE|MUSIC|NOISE|INAUDIBLE|APPLAUSE|LAUGHTER)\]"
    r"|\((?:silence|coughing|laughing|music|noise|inaudible)\)",
    re.I,
)


def clean_transcript(text: str) -> str:
    """Whisper's words only: noise tags dropped, whitespace collapsed, empty if nothing was said."""
    t = NOISE_TAGS.sub(" ", text or "")
    t = " ".join(t.split())
    return t if any(ch.isalnum() for ch in t) else ""


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """Gently boost quiet/whispered speech (up to MAX_GAIN) without blowing up pure silence."""
    if audio.size == 0:
        return audio
    a = audio - np.mean(audio, dtype=np.float32)
    peak = float(np.max(np.abs(a)))
    if peak < 1e-4 or peak >= 0.7:
        return a.astype(np.float32, copy=False)
    gain = min(MAX_GAIN, 0.7 / peak)
    return np.clip(a * gain, -1.0, 1.0).astype(np.float32, copy=False)


def split_send_command(text: str, word: str | None) -> tuple[str, bool]:
    """If text ends with the spoken send code word, strip it and return (body, True)."""
    if not text or not word:
        return text, False
    pat = re.compile(rf"(?:[\s,;:–—-]+|\A){re.escape(word.strip())}[.!?,…]*\Z", re.I)
    m = pat.search(text)
    if not m:
        return text, False
    body = text[:m.start()].rstrip(" ,;:-–—")
    return body, True


class _MainRunner(NSObject):
    """Runs a Python callable on the AppKit main thread (used via performSelectorOnMainThread)."""
    def runBlock_(self, box):
        fn, result = box
        try:
            result["value"] = fn()
        except Exception as e:          # re-raised on the calling thread
            result["error"] = e


_MAIN_RUNNER = _MainRunner.alloc().init()


def on_main(fn):
    """Run fn on the main thread and return its result. Safe to call from the main thread."""
    if NSThread.isMainThread():
        return fn()
    result = {}
    _MAIN_RUNNER.performSelectorOnMainThread_withObject_waitUntilDone_("runBlock:", (fn, result), True)
    if "error" in result:
        raise result["error"]
    return result.get("value")


def frontmost_app():
    return on_main(lambda: NSWorkspace.sharedWorkspace().frontmostApplication())


def open_pane(pane: str):
    # subprocess.run waits for `open`, so no zombie child is left behind.
    def _run():
        try:
            subprocess.run(["open", f"x-apple.systempreferences:com.apple.preference.security?{pane}"],
                           check=False, timeout=15)
        except Exception:
            pass
    threading.Thread(target=_run, daemon=True).start()


def permission_note():
    """What still needs a macOS grant for Voicebar to hear and type."""
    if not AXIsProcessTrusted():
        return "Accessibility permission needed for Voicebar (System Settings → Privacy & Security → Accessibility)."
    if not Quartz.CGPreflightListenEventAccess():
        return "Input Monitoring permission needed for Voicebar (System Settings → Privacy & Security → Input Monitoring)."
    return None


def utf16_chunks(text: str, limit: int = TYPE_CHUNK):
    """Split text so each chunk is at most `limit` UTF-16 code units (emoji = 2 units)."""
    chunks, cur, units = [], [], 0
    for ch in text:
        n = 2 if ord(ch) > 0xFFFF else 1
        if cur and units + n > limit:
            chunks.append("".join(cur))
            cur, units = [], 0
        cur.append(ch)
        units += n
    if cur:
        chunks.append("".join(cur))
    return chunks


def type_text(text: str) -> None:
    """Type unicode text into the focused field of the frontmost app via Quartz."""
    if not text:
        return
    if not AXIsProcessTrusted():
        raise RuntimeError("Accessibility permission is off for the process running Voicebar. Enable it in System Settings → Privacy & Security → Accessibility, then restart Voicebar.")
    # Private event source + cleared flags + 1 char per keyDown only:
    # avoids Electron/Chromium multi-char CGEventKeyboardSetUnicodeString buffer corruption.
    src = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStatePrivate)
    for ch in text:
        units = 2 if ord(ch) > 0xFFFF else 1
        down = Quartz.CGEventCreateKeyboardEvent(src, 0, True)
        Quartz.CGEventSetFlags(down, 0)
        Quartz.CGEventKeyboardSetUnicodeString(down, units, ch)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, down)
        up = Quartz.CGEventCreateKeyboardEvent(src, 0, False)
        Quartz.CGEventSetFlags(up, 0)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)
        time.sleep(0.002)


def press_enter() -> None:
    """Press Return in the frontmost app via Quartz (with cleared modifier flags)."""
    if not AXIsProcessTrusted():
        raise RuntimeError("Accessibility permission is off for the process running Voicebar. Enable it in System Settings → Privacy & Security → Accessibility, then restart Voicebar.")
    src = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStatePrivate)
    for down in (True, False):
        ev = Quartz.CGEventCreateKeyboardEvent(src, 36, down)
        Quartz.CGEventSetFlags(ev, 0)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)


class VPanel(NSPanel):
    def canBecomeKeyWindow(self):
        return True

    def keyDown_(self, event):
        if event.keyCode() == 49 and ON_SPACE:          # Space
            ON_SPACE()
        else:
            objc.super(VPanel, self).keyDown_(event)


class Target(NSObject):
    def talk_(self, sender):
        if ON_SPACE:
            ON_SPACE()

    def handsFree_(self, sender):
        if ON_HANDS_FREE:
            ON_HANDS_FREE()


class Voicebar(rumps.App):
    def __init__(self):
        super().__init__("🎙", quit_button="Quit Voicebar")
        NSApplication.sharedApplication().setActivationPolicy_(NSApplicationActivationPolicyAccessory)
        self.menu = [rumps.MenuItem("Toggle Hands-free", callback=lambda _: self.toggle_hands_free()),
                     rumps.MenuItem("Open Voicebar", callback=lambda _: self.show()),
                     rumps.MenuItem("Restart Voicebar", callback=lambda _: self.restart()), None,
                     rumps.MenuItem("Hold Right Option to dictate into any app", callback=None),
                     rumps.MenuItem("Open Accessibility settings", callback=lambda _: open_pane("Privacy_Accessibility")),
                     rumps.MenuItem("Open Input Monitoring settings", callback=lambda _: open_pane("Privacy_ListenEvent")),
                     rumps.MenuItem("Open Microphone settings", callback=lambda _: open_pane("Privacy_Microphone"))]
        self.frames, self.stream, self.busy = [], None, False
        self.state_lock = threading.Lock()      # guards start/stop, self.stream, self.busy
        self.frames_lock = threading.Lock()     # guards self.frames
        self.rec_started = 0.0
        self.capped = False                     # auto-stopped at MAX_RECORD_SECONDS; ignore repeats until release
        self.hands_free = False                 # continuous hands-free dictation mode
        self.hotkey_held = False                # True while Right Option is physically held
        self.heard_speech = False               # True once current clip has speech above SPEECH_RMS
        self.last_speech_t = 0.0
        self.cooldown_until = 0.0
        self.b_hf = None
        self.stt, self.lock = None, threading.Lock()
        self.status, self.heard, self.did = "Loading speech model…", "", ""
        self.panel, self.prev_app, self.target_app = None, None, None
        self.level = 0.0
        try:
            self.mic_name = sd.query_devices(kind="input")["name"]
        except Exception:
            self.mic_name = "no input device"
        threading.Thread(target=self._load_stt, daemon=True).start()
        keyboard.Listener(on_press=self._key_down, on_release=self._key_up).start()
        self.ticker = rumps.Timer(self._tick, 0.15)
        self.ticker.start()

    def restart(self):
        """Quit this copy, then open a fresh one from the menu bar."""
        pid = os.getpid()
        # Relaunch Voicebar.app itself so macOS keeps attributing Microphone,
        # Accessibility and Input Monitoring to Voicebar (not Python.app).
        cmd = (f'while kill -0 {pid} 2>/dev/null; do sleep 0.1; done; '
               f'open "{VOICEBAR_APP}"')
        subprocess.Popen(["/bin/sh", "-c", cmd])
        rumps.quit_application()

    # ---- window ---------------------------------------------------------------
    def _build(self):
        global ON_SPACE, ON_HANDS_FREE
        p = VPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, 460, 230), NSWindowStyleMaskTitled | NSWindowStyleMaskClosable,
            NSBackingStoreBuffered, False)
        p.setTitle_("Voicebar")
        p.setLevel_(NSFloatingWindowLevel)
        p.setHidesOnDeactivate_(False)
        p.setCanHide_(False)
        p.setCollectionBehavior_(
            NSWindowCollectionBehaviorCanJoinAllSpaces
            | NSWindowCollectionBehaviorFullScreenAuxiliary
        )
        p.setReleasedWhenClosed_(False)
        v = p.contentView()

        def label(y, h, size, bold=False):
            f = NSTextField.wrappingLabelWithString_("")
            f.setFrame_(NSMakeRect(16, y, 428, h))
            f.setFont_(NSFont.boldSystemFontOfSize_(size) if bold else NSFont.systemFontOfSize_(size))
            v.addSubview_(f)
            return f

        self.l_status = label(198, 22, 13, bold=True)
        self.l_mic = label(174, 20, 11)
        self.l_heard = label(86, 84, 17)
        self.l_did = label(44, 38, 12)
        self.target = Target.alloc().init()
        b = NSButton.buttonWithTitle_target_action_("Dictate / Stop  (Space)", self.target, "talk:")
        b.setFrame_(NSMakeRect(56, 8, 170, 30))
        v.addSubview_(b)
        self.b_hf = NSButton.buttonWithTitle_target_action_("Hands-free: Off", self.target, "handsFree:")
        self.b_hf.setFrame_(NSMakeRect(236, 8, 168, 30))
        v.addSubview_(self.b_hf)
        p.center()
        self.panel = p
        ON_SPACE = self.toggle
        ON_HANDS_FREE = self.toggle_hands_free
        self.show()

    def show(self):
        if self.panel is None:
            return
        front = NSWorkspace.sharedWorkspace().frontmostApplication()
        if front and front.processIdentifier() != os.getpid():
            self.prev_app = front
        self.panel.makeKeyAndOrderFront_(None)
        NSApp.activateIgnoringOtherApps_(True)

    def _mic_line(self):
        if self.stream is None:
            return f"Mic: {self.mic_name} (idle)"
        if self.level < SILENCE_RMS:
            return f"Mic: {self.mic_name} — silent (check mute / input)"
        db = 20 * np.log10(max(self.level, 1e-9))
        n = int(max(0, min(8, (db + 60) / 60 * 8)))
        return f"Mic: {self.mic_name}  {'▮' * n}{'▯' * (8 - n)}"

    def _tick(self, _):
        if self.panel is None:
            self._build()
            return
        now = time.monotonic()
        if (self.stream is not None and not self.hotkey_held and self.heard_speech
                and now - self.last_speech_t >= getattr(C, "AUTO_STOP_SILENCE_S", 1.5)):
            self.stop()
        elif self.stream is not None and now - self.rec_started > MAX_RECORD_SECONDS:
            with self.state_lock:
                self.capped = True
            self.stop()
            if self.busy:
                self.status = f"Stopped after {MAX_RECORD_SECONDS}s limit. Transcribing…"
        if (self.hands_free and self.stream is None and not self.busy
                and self.stt is not None and now >= self.cooldown_until):
            self.start()
        if self.b_hf is not None:
            self.b_hf.setTitle_("Hands-free: On" if self.hands_free else "Hands-free: Off")
        front = NSWorkspace.sharedWorkspace().frontmostApplication()
        if front and front.processIdentifier() != os.getpid():
            self.prev_app = front
        note = permission_note()
        if note and self.stream is None and not self.busy:
            self.status = note
        self.l_status.setStringValue_(self.status)
        self.l_mic.setStringValue_(self._mic_line())
        self.l_heard.setStringValue_(f"“{self.heard}”" if self.heard else "")
        self.l_did.setStringValue_(self.did)
        self.title = "🔴" if self.stream is not None else ("💭" if self.busy else "🎙")

    # ---- speech ------------------------------------------------------------------
    def _load_stt(self):
        try:
            import mlx_whisper
            mlx_whisper.transcribe(np.zeros(RATE, dtype=np.float32), path_or_hf_repo=C.STT_MODEL)
            self.stt = mlx_whisper
            self.status = "Ready. Hold Right Option (or Space) and speak."
        except Exception as e:
            self.stt = None
            self.status = "Speech model failed to load. Restart Voicebar."
            self.did = repr(e)[:120]

    def _transcribe_raw(self, audio):
        kw = {"path_or_hf_repo": C.STT_MODEL, "language": C.LANGUAGE, "condition_on_previous_text": False}
        if getattr(C, "INITIAL_PROMPT", None):
            kw["initial_prompt"] = C.INITIAL_PROMPT
        return self.stt.transcribe(normalize_audio(audio), **kw)["text"].strip()

    def _transcribe(self, audio):
        with self.lock:
            return self._transcribe_raw(audio)

    def _audio(self):
        with self.frames_lock:
            frames = list(self.frames)
        return np.concatenate(frames).flatten() if frames else np.zeros(0, np.float32)

    def _on_audio(self, data, *_):
        with self.frames_lock:
            self.frames.append(data.copy())
        try:
            self.level = float(np.sqrt(np.mean(np.square(data))))
        except Exception:
            return
        # Mark speech so the silence auto-stop in _tick can end the clip.
        if self.level >= getattr(C, "SPEECH_RMS", 0.008):
            self.heard_speech = True
            self.last_speech_t = time.monotonic()

    def toggle(self):
        if self.hands_free:
            self.toggle_hands_free()
            return
        if self.stream is None:
            with self.state_lock:
                self.capped = False
            self.start()
        else:
            self.stop()

    def stop_quiet(self):
        """Stop recording without transcribing (used when turning off idle Hands-free)."""
        with self.state_lock:
            if self.stream is None:
                return
            stream = self.stream
            self.stream = None
        try:
            stream.stop(); stream.close()
        except Exception:
            pass

    def toggle_hands_free(self):
        self.hands_free = not self.hands_free
        if self.hands_free:
            with self.state_lock:
                self.capped = False
            self.cooldown_until = 0.0
            self.start()
        else:
            if self.stream is not None and not self.heard_speech:
                self.stop_quiet()
                self.status = "Hands-free off. Hold Right Option (or Space) to dictate."
            elif self.stream is not None:
                self.stop()
            else:
                self.status = "Hands-free off. Hold Right Option (or Space) to dictate."

    def start(self):
        # Ask AppKit before taking state_lock: _tick (main thread) takes state_lock,
        # so waiting for the main thread while holding it could deadlock.
        front = frontmost_app()
        with self.state_lock:
            if self.stream is not None or self.busy or self.capped:
                return
            if self.stt is None:
                self.status = "Still loading the speech model…"
                return
            if front and front.processIdentifier() != os.getpid():
                self.target_app = front
            else:
                self.target_app = self.prev_app
            try:
                with self.frames_lock:
                    self.frames = []
                self.level = 0.0
                self.heard_speech = False
                self.last_speech_t = 0.0
                stream = sd.InputStream(samplerate=RATE, channels=1, dtype="float32",
                                        callback=self._on_audio)
                stream.start()
                self.stream = stream
                self.rec_started = time.monotonic()
            except Exception:
                self.stream = None
                self.status = "No microphone. Pick one in System Settings → Sound → Input."
                return
            msg = ("Hands-free: speak anytime…" if self.hands_free
                   else ("Listening… release to type" if self.hotkey_held
                         else "Listening… pause to auto-stop"))
            self.status, self.heard, self.did = msg, "", ""
            threading.Thread(target=self._live, daemon=True).start()

    def _live(self):
        done = 0
        while self.stream is not None:
            time.sleep(0.8)
            if self.stream is None:
                break
            a = self._audio()
            if len(a) - done >= RATE * 0.5 and self.level >= SILENCE_RMS:
                # Never queue behind (or hold up) the final transcription in _handle.
                if not self.lock.acquire(blocking=False):
                    continue
                try:
                    if self.stream is None:
                        break
                    done = len(a)
                    t = clean_transcript(self._transcribe_raw(a))
                    if self.stream is not None:
                        self.heard = t
                except Exception:
                    pass
                finally:
                    self.lock.release()

    def stop(self):
        with self.state_lock:
            if self.stream is None:
                return
            stream = self.stream
            self.busy = True            # closed before self.stream = None: no overlapping start
            self.stream = None
        threading.Thread(target=self._finish_and_handle, args=(stream,), daemon=True).start()

    def _finish_and_handle(self, stream):
        try:
            time.sleep(TAIL_GRACE_S)
        finally:
            try:
                stream.stop(); stream.close()
            except Exception:
                pass
        self._handle(self._audio())

    def _key_down(self, key):
        if key == C.HOTKEY:
            self.hotkey_held = True
            self.start()

    def _key_up(self, key):
        if key == C.HOTKEY:
            self.hotkey_held = False
            with self.state_lock:
                self.capped = False
            self.stop()

    # ---- dictate into the focused field -----------------------------------------
    @staticmethod
    def _is_front(target) -> bool:
        front = frontmost_app()
        return front is not None and front.processIdentifier() == target.processIdentifier()

    def _handle(self, audio):
        try:
            if len(audio) < RATE * 0.25:
                self.status = "Didn't catch anything. Hold Right Option and speak."
                return
            rms = float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0
            if rms < SILENCE_RMS:
                self.status = "No microphone audio — check input device/mute."
                self.did = f"Mic: {self.mic_name} is delivering silence."
                return
            self.status = "Transcribing…"
            text = clean_transcript(self._transcribe(audio))
            self.heard = text
            if not text:
                self.status = "Didn't catch anything. Hold Right Option and speak."
                return
            target = self.target_app
            if self.hands_free:
                # In Hands-free, start() runs when the mode is switched on (often while
                # Voicebar itself is in front) or right after the previous utterance, so
                # target_app can be stale by the time the user clicks into the app they
                # want. Type into whichever non-Voicebar app is frontmost now.
                front = frontmost_app()
                if front is not None and front.processIdentifier() != os.getpid() and not front.isTerminated():
                    target = front
                else:
                    # Voicebar itself is in front: use the last other app that was frontmost.
                    for cand in (self.prev_app, self.target_app):
                        if cand is not None and cand.processIdentifier() != os.getpid() and not cand.isTerminated():
                            target = cand
                            break
            if target is None or target.isTerminated():
                front = frontmost_app()
                if front and front.processIdentifier() != os.getpid():
                    target = front
            if target is None or target.processIdentifier() == os.getpid():
                self.status = "Click a text field in another app first."
                return
            if not self._is_front(target):
                on_main(lambda: target.activateWithOptions_(NSApplicationActivateIgnoringOtherApps))
                deadline = time.monotonic() + FOCUS_WAIT_S
                while not self._is_front(target) and time.monotonic() < deadline:
                    time.sleep(0.05)
            name = target.localizedName() or "the target app"
            if not self._is_front(target):
                # Don't type blindly: the text could land in a terminal, password field, etc.
                self.status = f"Didn't type: {name} didn't come to the front. Click its text field and dictate again."
                self.did = "Focus check failed, so nothing was typed."
                return
            body, should_send = split_send_command(text, getattr(C, "SEND_WORD", None))
            self.status = "Typing…"
            if body:
                type_text(body)
            if should_send:
                if body:
                    time.sleep(0.03)
                press_enter()
            self.heard = ""
            if should_send:
                self.did = f"Typed and sent into {name}" if body else f"Pressed Enter in {name}"
            else:
                self.did = f"Typed into {name}"
            self.status = "Done. Hold Right Option to dictate again."
        except Exception as e:
            self.status = "Something went wrong."
            self.did = repr(e)[:120]
        finally:
            self.cooldown_until = time.monotonic() + 0.4
            with self.state_lock:
                self.busy = False


def single_instance():
    """One Voicebar only: a second launch exits instead of spawning another copy."""
    fd = os.open(str(C.HOME / "voicebar.lock"), os.O_CREAT | os.O_RDWR, 0o600)
    lock = os.fdopen(fd, "r+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()                    # leave the running instance's PID untouched
        return None
    lock.seek(0)
    lock.truncate()
    lock.write(str(os.getpid()))
    lock.flush()
    return lock


if __name__ == "__main__":
    _lock = single_instance()
    if _lock is None:
        raise SystemExit(0)
    Voicebar().run()
