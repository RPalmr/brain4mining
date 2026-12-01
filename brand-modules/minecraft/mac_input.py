"""macOS Quartz input events for Minecraft Java Edition."""

import ctypes
import ctypes.util
import sys


KEY_CODES = {"forward": 13, "back": 1, "left": 0, "right": 2, "jump": 49}
MOUSE_BUTTONS = {"attack": (1, 2, 0), "use": (3, 4, 1)}


class CGPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


class MacInput:
    def __init__(self, target_pid=None):
        if sys.platform != "darwin":
            raise RuntimeError("live input is supported on macOS only")
        if target_pid is not None and (isinstance(target_pid, bool) or not isinstance(target_pid, int)
                                       or target_pid <= 0):
            raise ValueError("target_pid must be a positive process ID")
        self.target_pid = target_pid
        app_services = ctypes.util.find_library("ApplicationServices")
        core_foundation = ctypes.util.find_library("CoreFoundation")
        if not app_services or not core_foundation:
            raise RuntimeError("macOS Quartz frameworks were not found")
        self.quartz = ctypes.CDLL(app_services)
        self.core = ctypes.CDLL(core_foundation)
        self.quartz.AXIsProcessTrusted.restype = ctypes.c_bool
        if not self.quartz.AXIsProcessTrusted():
            raise RuntimeError(
                "Accessibility access is required for live input. Enable it for the terminal "
                "running BRAND in System Settings > Privacy & Security > Accessibility."
            )
        self.quartz.CGEventCreateKeyboardEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_bool]
        self.quartz.CGEventCreateKeyboardEvent.restype = ctypes.c_void_p
        self.quartz.CGEventCreateMouseEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint32, CGPoint, ctypes.c_uint32]
        self.quartz.CGEventCreateMouseEvent.restype = ctypes.c_void_p
        self.quartz.CGEventPost.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
        if self.target_pid is not None:
            self.quartz.CGEventPostToPid.argtypes = [ctypes.c_int, ctypes.c_void_p]
            self.quartz.CGEventPostToPid.restype = None
        self.core.CFRelease.argtypes = [ctypes.c_void_p]
        self.quartz.CGEventGetLocation.argtypes = [ctypes.c_void_p]
        self.quartz.CGEventGetLocation.restype = CGPoint
        self.quartz.CGEventCreate.argtypes = [ctypes.c_void_p]
        self.quartz.CGEventCreate.restype = ctypes.c_void_p

    def _post(self, event):
        if not event:
            raise RuntimeError("Quartz could not create an input event")
        try:
            if self.target_pid is not None:
                self.quartz.CGEventPostToPid(self.target_pid, event)
            else:
                self.quartz.CGEventPost(0, event)  # kCGHIDEventTap
        finally:
            self.core.CFRelease(event)

    def _mouse_location(self):
        event = self.quartz.CGEventCreate(None)
        if not event:
            raise RuntimeError("Quartz could not read the mouse location")
        try:
            return self.quartz.CGEventGetLocation(event)
        finally:
            self.core.CFRelease(event)

    def _set(self, action, down):
        if action in KEY_CODES:
            event = self.quartz.CGEventCreateKeyboardEvent(None, KEY_CODES[action], down)
        elif action in MOUSE_BUTTONS:
            down_type, up_type, button = MOUSE_BUTTONS[action]
            event = self.quartz.CGEventCreateMouseEvent(
                None, down_type if down else up_type, self._mouse_location(), button
            )
        else:
            raise ValueError("unknown action: " + action)
        self._post(event)

    def press(self, action):
        self._set(action, True)

    def release(self, action):
        self._set(action, False)
