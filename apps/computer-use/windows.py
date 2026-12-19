"""Restricted Windows desktop input worker. One JSON request per line."""

import ctypes as c
import json
import ntpath
import re
import sys
import time
import unicodedata
from ctypes import wintypes as w

GROUPS = {
    "browser": {"chrome", "msedge", "firefox", "brave", "opera", "vivaldi", "chromium"},
    "explorer": {"explorer"},
    "notepad": {"notepad"},
    "calculator": {"calc", "calculator", "calculatorapp"},
}
BLOCKED = set("""
    cmd conhost openconsole windowsterminal powershell powershell_ise pwsh bash wsl mintty wt
    wezterm-gui alacritty putty hyper tabby ttermpro python pythonw node
    keepass keepassxc 1password bitwarden dashlane lastpass enpass nordpass protonpass
    logonui credentialuibroker consent taskmgr regedit mmc systemsettings securityhealthsystray
    applicationframehost shellexperiencehost startmenuexperiencehost searchhost lockapp textinputhost
""".split())
PRIVATE = ("密码", "口令", "凭据", "密钥", "用户帐户控制", "用户账户控制", "windows 安全", "命令提示符",
           "终端", "password", "passkey", "credential", "windows security", "powershell", "terminal",
           "keepass", "bitwarden", "1password", "lastpass")
EMPTY = dict(hwnd="0", pid=0, app="", title="", left=0, top=0, right=0, bottom=0)
CTRL, SHIFT, ALT = 0x11, 0x10, 0x12
EDIT = {"select_all": (CTRL, 65), "copy": (CTRL, 67), "home": (0x24,), "end": (0x23,)}
NAV = {"back": (ALT, 0x25), "forward": (ALT, 0x27), "refresh": (0x74,),
       "address": (CTRL, 76), "new_window": (CTRL, 78)}
ZOOM = {"zoom_in": (CTRL, 0xBB), "zoom_out": (CTRL, 0xBD), "find": (CTRL, 70)}
KEYS = {
    "browser": {**EDIT, **NAV, **ZOOM, "new_tab": (CTRL, 84), "next_tab": (CTRL, 9), "prev_tab": (CTRL, SHIFT, 9)},
    "explorer": {**EDIT, **NAV, "parent": (ALT, 0x26), "view_details": (CTRL, SHIFT, 54)},
    "notepad": {**EDIT, **ZOOM, "new_window": (CTRL, SHIFT, 78)},
    "calculator": {"copy": EDIT["copy"]},
}


def group(app):
    return next((name for name, apps in GROUPS.items() if app in apps), "")


def allowed(app, title, cls):
    if not app or not title.strip() or app in BLOCKED or cls in {
        "#32770", "ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS", "Progman", "WorkerW", "Shell_TrayWnd"
    }:
        return False
    if app == "explorer" and cls not in ("CabinetWClass", "ExploreWClass"):
        return False
    if app == "notepad" and cls != "Notepad":
        return False
    return not any(word in title.casefold() for word in PRIVATE)


def validate(plan, app):
    if not isinstance(plan, dict) or set(plan) != {"decision", "action", "target", "value"} or plan["decision"] != "execute":
        raise ValueError("操作计划格式错误")
    action, target, value = plan["action"], plan["target"], plan["value"]
    if action == "focus" and isinstance(target, str) and target in GROUPS and value is None:
        return
    if target == "current":
        if (action == "calculate" and group(app) == "calculator" and isinstance(value, str)
                and re.fullmatch(r"(?:(?:[0-9]{1,10}(?:\.[0-9]{1,5})?)?[+*/-])?[0-9]{1,10}(?:\.[0-9]{1,5})?", value)):
            return
        if action == "close" and value == "calculator" and group(app) == "calculator":
            return
        if action == "key" and isinstance(value, str) and value in KEYS.get(group(app), {}):
            return
        if action == "scroll" and app and type(value) is int and value in (-1, 1):
            return
        if action == "click" and group(app) and isinstance(value, list) and len(value) == 2 and all(type(n) is int for n in value):
            return
        if action == "type" and app == "notepad" and isinstance(value, str) and value.strip() and len(value) <= 180:
            if all(unicodedata.category(ch) not in {"Cc", "Cs", "Zl", "Zp"} for ch in value):
                return
    raise ValueError("目标应用不支持此操作或参数无效")


class LastInput(c.Structure):
    _fields_ = [("size", w.UINT), ("time", w.DWORD)]


class GuiInfo(c.Structure):
    _fields_ = [("size", w.DWORD), ("flags", w.DWORD),
                *[(key, w.HWND) for key in ("active", "focus", "capture", "menu", "move", "caret")],
                ("rect", w.RECT)]


class Mouse(c.Structure):
    _fields_ = [("x", w.LONG), ("y", w.LONG), ("data", w.DWORD), ("flags", w.DWORD),
                ("time", w.DWORD), ("extra", c.c_size_t)]


class Key(c.Structure):
    _fields_ = [("vk", w.WORD), ("scan", w.WORD), ("flags", w.DWORD),
                ("time", w.DWORD), ("extra", c.c_size_t)]


class Payload(c.Union):
    _fields_ = [("mouse", Mouse), ("key", Key)]


class Input(c.Structure):
    _anonymous_ = ("payload",)
    _fields_ = [("kind", w.DWORD), ("payload", Payload)]


def key_inputs(app, action, value):
    if action == "calculate":
        # Continue from the displayed number for a leading operator. Escape clears a fresh expression.
        ops = {"+": 0x6B, "-": 0x6D, "*": 0x6A, "/": 0x6F, ".": 0x6E}
        keys = [] if value[0] in ops else [0x1B]
        keys.extend(ops.get(ch, ord(ch)) for ch in value)
        if any(ch in "+-*/" for ch in value):
            keys.append(0x0D)
        return [Input(kind=1, key=Key(k, 0, flags)) for k in keys for flags in (0, 2)]
    if action == "type":
        raw = value.encode("utf-16-le")
        return [Input(kind=1, key=Key(0, int.from_bytes(raw[i:i+2], "little"), flags))
                for i in range(0, len(raw), 2) for flags in (4, 6)]
    keys = KEYS[group(app)][value]
    return [Input(kind=1, key=Key(k, 0, 0)) for k in keys] + [
        Input(kind=1, key=Key(k, 0, 2)) for k in reversed(keys)]


class Win32:
    def __init__(self):
        u = self.u = c.WinDLL("user32")
        k = self.k = c.WinDLL("kernel32")
        self.dwm = c.WinDLL("dwmapi")
        # HWND and HANDLE are pointer-sized, including for 64-bit Python.
        for fn, result, *args in [
            (u.SetThreadDpiAwarenessContext, w.HANDLE, w.HANDLE),
            (u.GetForegroundWindow, w.HWND), (u.GetShellWindow, w.HWND), (u.GetTopWindow, w.HWND, w.HWND),
            (u.GetWindow, w.HWND, w.HWND, w.UINT), (u.GetAncestor, w.HWND, w.HWND, w.UINT),
            (u.WindowFromPoint, w.HWND, w.POINT), (u.GetWindowThreadProcessId, w.DWORD, w.HWND, c.POINTER(w.DWORD)),
            (u.FindWindowExW, w.HWND, w.HWND, w.HWND, w.LPCWSTR, w.LPCWSTR),
            (u.GetWindowTextW, c.c_int, w.HWND, w.LPWSTR, c.c_int),
            (u.GetClassNameW, c.c_int, w.HWND, w.LPWSTR, c.c_int),
            (u.GetWindowLongW, w.LONG, w.HWND, c.c_int),
            (u.GetWindowRect, w.BOOL, w.HWND, c.POINTER(w.RECT)),
            (u.GetClientRect, w.BOOL, w.HWND, c.POINTER(w.RECT)),
            (u.ClientToScreen, w.BOOL, w.HWND, c.POINTER(w.POINT)),
            (u.SendInput, w.UINT, w.UINT, c.POINTER(Input), c.c_int),
            (u.PostMessageW, w.BOOL, w.HWND, w.UINT, w.WPARAM, w.LPARAM),
            (k.OpenProcess, w.HANDLE, w.DWORD, w.BOOL, w.DWORD),
            (k.QueryFullProcessImageNameW, w.BOOL, w.HANDLE, w.DWORD, w.LPWSTR, c.POINTER(w.DWORD)),
            (k.CloseHandle, w.BOOL, w.HANDLE),
            (self.dwm.DwmGetWindowAttribute, w.LONG, w.HWND, w.DWORD, c.c_void_p, w.DWORD),
        ]:
            fn.restype, fn.argtypes = result, args
        for fn in (u.IsWindowVisible, u.IsWindowEnabled, u.IsIconic, u.SetForegroundWindow):
            fn.argtypes = [w.HWND]
        if not u.SetThreadDpiAwarenessContext(-4):
            raise OSError("无法取得物理屏幕坐标")

    def pid(self, hwnd):
        pid = w.DWORD()
        self.u.GetWindowThreadProcessId(hwnd, c.byref(pid))
        return pid.value

    def name(self, pid):
        handle = self.k.OpenProcess(0x1000, False, pid)
        if not handle:
            return ""
        try:
            path = c.create_unicode_buffer(32768)
            length = w.DWORD(len(path))
            if self.k.QueryFullProcessImageNameW(handle, 0, path, c.byref(length)):
                return ntpath.basename(path.value).lower().removesuffix(".exe")
            return ""
        finally:
            self.k.CloseHandle(handle)

    def cls(self, hwnd):
        buf = c.create_unicode_buffer(256)
        self.u.GetClassNameW(hwnd, buf, len(buf))
        return buf.value

    def foreground(self):
        return self.u.GetForegroundWindow() or 0

    def is_desktop(self, hwnd):
        if not hwnd or self.cls(hwnd) not in ("Progman", "WorkerW") or not self.u.IsWindowVisible(hwnd):
            return False
        shell = self.u.GetShellWindow()
        pid = self.pid(hwnd)
        return bool(shell and pid and self.pid(shell) == pid and self.name(pid) == "explorer")

    def last_input(self):
        info = LastInput(c.sizeof(LastInput))
        if not self.u.GetLastInputInfo(c.byref(info)):
            raise OSError("无法核对用户输入时间")
        return info.time

    def windows(self):
        hwnd = self.u.GetTopWindow(None)
        seen = set()
        while hwnd and hwnd not in seen:
            seen.add(hwnd)
            yield hwnd
            hwnd = self.u.GetWindow(hwnd, 2)  # GW_HWNDNEXT

    def describe(self, hwnd, excluded_pid):
        u = self.u
        if not hwnd or not u.IsWindowVisible(hwnd) or u.IsIconic(hwnd) or not u.IsWindowEnabled(hwnd) or u.GetWindow(hwnd, 4):
            return None
        pid = self.pid(hwnd)
        if not pid or pid == excluded_pid:
            return None
        cloaked = w.DWORD()
        if self.dwm.DwmGetWindowAttribute(hwnd, 14, c.byref(cloaked), c.sizeof(cloaked)) or cloaked.value:
            return None
        app, cls = self.name(pid), self.cls(hwnd)
        if app == "applicationframehost":
            core = u.FindWindowExW(hwnd, None, "Windows.UI.Core.CoreWindow", None)
            if core and self.name(self.pid(core)) in GROUPS["calculator"]:
                app = "calc"
        title, bounds = c.create_unicode_buffer(1024), w.RECT()
        n = u.GetWindowTextW(hwnd, title, len(title))
        if not cls or n >= len(title) - 1 or not allowed(app, title.value, cls):
            return None
        if not u.GetWindowRect(hwnd, c.byref(bounds)) or bounds.right <= bounds.left or bounds.bottom <= bounds.top:
            return None
        return dict(hwnd=str(hwnd), pid=pid, app=app, title=title.value, left=bounds.left, top=bounds.top,
                    right=bounds.right, bottom=bounds.bottom)

    def activate(self, hwnd):
        # Cross-thread activation can complete after the Win32 call returns.
        self.u.SetForegroundWindow(hwnd)
        for _ in range(15):
            if self.foreground() == hwnd:
                return
            time.sleep(0.01)
        raise ValueError("请先激活目标窗口")

    def check_focus(self, hwnd, typing):
        info = GuiInfo(c.sizeof(GuiInfo))
        if not self.u.GetGUIThreadInfo(0, c.byref(info)) or info.active != hwnd or info.capture or info.flags & 0x1E:
            raise ValueError("目标窗口正在交互，请稍后重试")
        if any(self.u.GetAsyncKeyState(key) & 0x8000 for key in (1, 2, 4, SHIFT, CTRL, ALT, 0x5B, 0x5C)):
            raise ValueError("请先松开鼠标和修饰键")
        cls = self.cls(info.focus).lower() if info.focus else ""
        edit = cls == "edit" or cls.startswith("richedit")
        if edit and self.u.GetWindowLongW(info.focus, -16) & 0x20:
            raise ValueError("禁止在密码框执行操作")
        if typing and (not edit or self.u.GetAncestor(info.focus, 2) != hwnd or self.pid(info.focus) != self.pid(hwnd)):
            raise ValueError("请先将光标放入记事本编辑区")

    def mouse_inputs(self, hwnd, action, value):
        u = self.u
        r, origin = w.RECT(), w.POINT()
        if not u.GetClientRect(hwnd, c.byref(r)) or not u.ClientToScreen(hwnd, c.byref(origin)):
            raise ValueError("无法确认窗口客户区")
        if action == "click":
            x, y = value
        else:
            x, y = origin.x + r.right // 2, origin.y + r.bottom // 2
        if not (0 <= x - origin.x < r.right and 0 <= y - origin.y < r.bottom):
            raise ValueError("点击位置不在目标客户区")
        if u.GetAncestor(u.WindowFromPoint(w.POINT(x, y)), 2) != hwnd:
            raise ValueError("目标位置被遮挡")
        left, top, width, height = (u.GetSystemMetrics(i) for i in (76, 77, 78, 79))
        if not (0 <= x - left < width <= 65536 and 0 <= y - top < height <= 65536):
            raise ValueError("目标位置超出屏幕")
        dx, dy = int((x - left + 0.5) * 65536 / width), int((y - top + 0.5) * 65536 / height)
        move = Input(mouse=Mouse(dx, dy, 0, 0xC001))  # ABSOLUTE | VIRTUALDESK | MOVE
        if action == "scroll":
            return [move, Input(mouse=Mouse(0, 0, -120 * value, 0x800))]
        return [move, Input(mouse=Mouse(flags=2)), Input(mouse=Mouse(flags=4))]

    def close_window(self, hwnd):
        # WM_CLOSE is addressed to the verified window, even if focus moves afterwards.
        if not self.u.PostMessageW(hwnd, 0x0010, 0, 0):
            raise OSError("Windows 未接收关闭计算器请求")

    def send(self, events):
        data = (Input * len(events))(*events)
        if self.u.SendInput(len(events), data, c.sizeof(Input)) != len(events):
            raise OSError("Windows 未完整接收输入，已停止")


class Desktop:
    def __init__(self, api, assistant):
        self.api, self.assistant = api, assistant
        self.pid = api.pid(assistant)
        if not self.pid:
            raise ValueError("助手窗口无效")
        self.previous, self.initial, self.desktop = None, True, 0

    def find(self, target=None):
        for hwnd in self.api.windows():
            window = self.api.describe(hwnd, self.pid)
            if window and (not target or group(window["app"]) == target):
                return window
        return None

    def state(self):
        fg = self.api.foreground()
        if fg == self.assistant:
            window = self.find() if self.initial else None
            if self.desktop and not self.api.is_desktop(self.desktop):
                self.desktop = 0
            if self.previous:
                window = self.api.describe(int(self.previous["hwnd"]), self.pid)
                if window and any(window[k] != self.previous[k] for k in ("pid", "app")):
                    window = None
        else:
            # Only a verified Explorer desktop can grant capture with hwnd "0".
            # Any other foreground, including a blocked or inaccessible one, revokes it.
            self.desktop = fg if self.api.is_desktop(fg) else 0
            window = None if self.desktop else self.api.describe(fg, self.pid)
        self.initial, self.previous = False, window
        return {**(window or EMPTY), "foreground": bool(window and fg == int(window["hwnd"])),
                "desktop": bool(self.desktop), "lastInput": self.api.last_input()}

    def verify(self, expected):
        if self.state() != expected:
            raise ValueError("目标窗口或用户输入已变化，本次操作已取消")

    def execute(self, expected, plan):
        self.verify(expected)
        validate(plan, expected["app"])
        action, value = plan["action"], plan["value"]
        if action == "focus":
            window = self.find(plan["target"])
            if not window:
                raise ValueError("未找到已打开的目标应用窗口")
        else:
            window = {k: expected[k] for k in EMPTY}
        hwnd = int(window["hwnd"])
        self.verify(expected)
        fg = self.api.foreground()
        source = int(expected["hwnd"]) if expected["foreground"] else self.assistant
        if not hwnd or not fg or (fg != source and fg != self.desktop):
            raise ValueError("前台窗口已变化")
        if self.api.describe(hwnd, self.pid) != window or self.api.last_input() != expected["lastInput"]:
            raise ValueError("目标窗口已变化")
        if hwnd != fg:
            self.api.activate(hwnd)
        active = {**window, "foreground": True, "desktop": False, "lastInput": expected["lastInput"]}
        self.verify(active)
        if action == "focus":
            return active
        self.api.check_focus(hwnd, action == "type")
        if action != "close":
            events = (self.api.mouse_inputs(hwnd, action, value) if action in ("click", "scroll")
                      else key_inputs(window["app"], action, value))
        self.verify(active)
        if self.api.foreground() != hwnd or self.api.last_input() != active["lastInput"]:
            raise ValueError("前台窗口或用户输入已变化")
        if action == "close":
            self.api.close_window(hwnd)
        else:
            self.api.send(events)
        return self.state()

    def request(self, line):
        try:
            req = json.loads(line)
            if req == {"op": "state"}:
                state = self.state()
            elif isinstance(req, dict) and set(req) == {"op", "expected", "plan"} and req["op"] == "execute":
                state = self.execute(req["expected"], req["plan"])
            else:
                raise ValueError("无效请求")
            return {"ok": True, "state": state}
        except (OSError, ValueError, TypeError) as exc:
            return {"ok": False, "error": str(exc)}


if __name__ == "__main__":
    desktop = Desktop(Win32(), int(sys.argv[1]))
    for line in sys.stdin.buffer:
        print(json.dumps(desktop.request(line)), flush=True)
