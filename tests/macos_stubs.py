"""Install fake macOS modules so Voicebar can be imported on Linux CI."""
from __future__ import annotations

import sys
import types


class _NSObject:
    @classmethod
    def alloc(cls):
        return cls()

    def init(self):
        return self

    def performSelectorOnMainThread_withObject_waitUntilDone_(self, _sel, obj, _wait):
        fn, result = obj
        try:
            result["value"] = fn()
        except Exception as e:
            result["error"] = e


class _NSPanel(_NSObject):
    def canBecomeKeyWindow(self):
        return True


class _NSWorkspace:
    _shared = None

    def __init__(self):
        self._apps = []
        self._front = None

    @classmethod
    def sharedWorkspace(cls):
        if cls._shared is None:
            cls._shared = cls()
        return cls._shared

    def runningApplications(self):
        return list(self._apps)

    def frontmostApplication(self):
        return self._front


class _NSThread:
    @staticmethod
    def isMainThread():
        return True


class _FakeApp:
    def __init__(self, name, pid, policy=0, terminated=False):
        self._name = name
        self._pid = pid
        self._policy = policy
        self._terminated = terminated
        self.activated = False

    def localizedName(self):
        return self._name

    def processIdentifier(self):
        return self._pid

    def activationPolicy(self):
        return self._policy

    def isTerminated(self):
        return self._terminated

    def activateWithOptions_(self, _opts):
        self.activated = True
        ws = _NSWorkspace.sharedWorkspace()
        ws._front = self
        return True


def install():
    if getattr(sys.modules.get("voicebar"), "_VOICEBAR_TEST_STUBS", False):
        return

    def mod(name, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m
        return m

    objc = mod("objc")
    objc.super = lambda *_a, **_k: types.SimpleNamespace(keyDown_=lambda *_: None)

    quartz = mod("Quartz")
    quartz.kCGEventFlagMaskCommand = 1
    quartz.kCGEventFlagMaskControl = 2
    quartz.kCGEventFlagMaskAlternate = 4
    quartz.kCGEventSourceStateHIDSystemState = 0
    quartz.kCGEventSourceStatePrivate = 1
    quartz.kCGHIDEventTap = 0
    quartz.CGEventSourceFlagsState = lambda *_: 0
    quartz.CGEventSourceCreate = lambda *_: object()
    quartz.CGEventCreateKeyboardEvent = lambda *_: object()
    quartz.CGEventSetFlags = lambda *_: None
    quartz.CGEventKeyboardSetUnicodeString = lambda *_: None
    quartz.CGEventPost = lambda *_: None
    quartz.CGPreflightListenEventAccess = lambda: True

    class _RumpsApp:
        def __init__(self, *_a, **_k):
            self.title = ""
            self.menu = []

        def run(self):
            pass

    rumps = mod("rumps")
    rumps.App = _RumpsApp
    rumps.MenuItem = lambda *a, **k: (a, k)
    rumps.Timer = lambda *a, **k: types.SimpleNamespace(start=lambda: None)
    rumps.quit_application = lambda: None

    sd = mod("sounddevice")
    sd.query_devices = lambda **_k: {"name": "test-mic"}
    sd.InputStream = object

    appkit = mod("AppKit")
    appkit.NSApp = types.SimpleNamespace(activateIgnoringOtherApps_=lambda *_: None)
    appkit.NSApplication = types.SimpleNamespace(
        sharedApplication=lambda: types.SimpleNamespace(setActivationPolicy_=lambda *_: None)
    )
    appkit.NSApplicationActivateIgnoringOtherApps = 1
    appkit.NSApplicationActivationPolicyAccessory = 1
    appkit.NSBackingStoreBuffered = 0
    appkit.NSButton = types.SimpleNamespace(buttonWithTitle_target_action_=lambda *_: types.SimpleNamespace(setFrame_=lambda *_: None, setTitle_=lambda *_: None))
    appkit.NSFloatingWindowLevel = 1
    appkit.NSFont = types.SimpleNamespace(boldSystemFontOfSize_=lambda *_: None, systemFontOfSize_=lambda *_: None)
    appkit.NSMakeRect = lambda *a: a
    appkit.NSObject = _NSObject
    appkit.NSPanel = _NSPanel
    appkit.NSTextField = types.SimpleNamespace(
        wrappingLabelWithString_=lambda *_: types.SimpleNamespace(
            setFrame_=lambda *_: None, setFont_=lambda *_: None, setStringValue_=lambda *_: None
        )
    )
    appkit.NSWindowCollectionBehaviorCanJoinAllSpaces = 1
    appkit.NSWindowCollectionBehaviorFullScreenAuxiliary = 2
    appkit.NSWindowStyleMaskClosable = 1
    appkit.NSWindowStyleMaskTitled = 2
    appkit.NSWorkspace = _NSWorkspace

    ax = mod("ApplicationServices")
    ax.AXIsProcessTrusted = lambda: True
    ax.AXUIElementCopyAttributeValue = lambda *_: (1, None)
    ax.AXUIElementCreateApplication = lambda *_: object()
    ax.AXUIElementIsAttributeSettable = lambda *_: (1, None)
    ax.AXUIElementSetMessagingTimeout = lambda *_: None

    foundation = mod("Foundation")
    foundation.NSThread = _NSThread

    class _Key:
        alt_r = "alt_r"

    class _Listener:
        def __init__(self, *_a, **_k):
            pass

        def start(self):
            pass

    keyboard = mod("pynput.keyboard")
    keyboard.Key = _Key
    keyboard.Listener = _Listener
    pynput = mod("pynput")
    pynput.keyboard = keyboard

    return _FakeApp, _NSWorkspace
