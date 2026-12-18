"""No real desktop access. The worker's Win32 constructor is never invoked here."""

import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

spec = importlib.util.spec_from_file_location("cu_windows", Path(__file__).parents[1] / "apps/computer-use/windows.py")
win = importlib.util.module_from_spec(spec)
spec.loader.exec_module(win)


def window(hwnd, app):
    return dict(hwnd=str(hwnd), pid=hwnd * 10, app=app, title="文档", left=-300, top=5, right=200, bottom=310)


class FakeWindows:
    def __init__(self):
        self.fg, self.last = 1, 123
        self.apps = {1: window(1, "assistant"), 2: window(2, "notepad"), 3: window(3, "msedge")}
        self.apps[4] = dict(window(4, "companion"), pid=10)
        self.send = Mock()
        self.close_window = Mock()
        self.check_focus = Mock()
        self.mouse_inputs = Mock(return_value=["wheel"])

    def windows(self):
        return iter([self.fg, 4, 1, 2, 3])

    def pid(self, hwnd):
        return self.apps[hwnd]["pid"]

    def describe(self, hwnd, excluded_pid):
        w = self.apps.get(hwnd)
        return w.copy() if w and w["pid"] != excluded_pid else None

    def foreground(self):
        return self.fg

    def is_desktop(self, hwnd):
        return hwnd == 5

    def last_input(self):
        return self.last

    def activate(self, hwnd):
        self.fg = hwnd


def plan(action, value=None, target="current"):
    return {"decision": "execute", "action": action, "target": target, "value": value}


def execute(desktop, expected, action):
    return desktop.request(json.dumps({"op": "execute", "expected": expected, "plan": action}))


def test_activation_waits_for_verified_foreground_and_fails_closed(monkeypatch):
    api = Mock()
    monkeypatch.setattr(win.time, "sleep", lambda _: None)
    api.foreground.side_effect = [0, 1, 2]
    win.Win32.activate(api, 2)
    assert api.foreground.call_count == 3
    api.foreground.side_effect = None
    api.foreground.return_value = 1
    with pytest.raises(ValueError, match="激活"):
        win.Win32.activate(api, 2)


def test_cached_target_is_not_replaced_by_another_app_or_reused_handle():
    api = FakeWindows()
    desk = win.Desktop(api, 1)
    expected = {**api.apps[2], "foreground": False, "desktop": False, "lastInput": 123}
    assert desk.request('{"op":"state"}') == {"ok": True, "state": expected}
    api.fg = 3
    assert desk.state()["foreground"]
    api.fg = 1
    assert desk.state()["app"] == "msedge"
    api.apps[3]["pid"] = 31
    assert desk.state()["hwnd"] == "0"
    api.fg = 4
    assert desk.state()["hwnd"] == "0"


def test_desktop_capture_is_revoked_after_unreadable_foreground_even_when_assistant_returns():
    api = FakeWindows()
    desk = win.Desktop(api, 1)
    api.fg = 5
    desktop = desk.state()
    assert desktop["hwnd"] == "0" and desktop["desktop"] is True
    api.fg = 1
    assert desk.state() == desktop
    api.fg = 6  # A blocked or inaccessible window has no readable description.
    blocked = desk.state()
    assert blocked["hwnd"] == "0" and blocked["desktop"] is False
    api.fg = 1
    assert desk.state() == blocked
    assert not execute(desk, desktop, plan("focus", target="browser"))["ok"]
    api.send.assert_not_called()


@pytest.mark.parametrize("cls", ["Progman", "WorkerW"])
def test_desktop_requires_a_visible_window_owned_by_the_real_explorer_shell(cls):
    api = object.__new__(win.Win32)
    api.u = Mock()
    api.u.GetShellWindow.return_value = 50
    api.cls = Mock(return_value=cls)
    api.pid = Mock(return_value=99)
    api.name = Mock(return_value="explorer")
    assert api.is_desktop(5)
    api.name.return_value = ""
    assert not api.is_desktop(5)
    api.name.return_value = "explorer"
    api.pid.side_effect = lambda hwnd: hwnd
    assert not api.is_desktop(5)
    api.pid.side_effect = None
    api.cls.return_value = "CabinetWClass"
    assert not api.is_desktop(5)


def test_focus_existing_window_and_send_one_allowlisted_chord():
    api = FakeWindows()
    desk = win.Desktop(api, 1)
    result = execute(desk, desk.state(), plan("focus", target="browser"))
    assert result["ok"] and result["state"]["foreground"] and api.fg == 3
    api.send.assert_not_called()
    assert execute(desk, result["state"], plan("key", "prev_tab"))["ok"]
    inputs = api.send.call_args.args[0]
    assert [(i.key.vk, i.key.flags) for i in inputs] == [(17, 0), (16, 0), (9, 0), (9, 2), (16, 2), (17, 2)]
    assert not execute(desk, desk.state(), plan("focus", target="calculator"))["ok"]
    api.send.assert_called_once()


@pytest.mark.parametrize("app", ["calc", "calculator", "calculatorapp"])
def test_close_only_the_verified_calculator_handle(app):
    api = FakeWindows()
    api.fg, api.apps[2] = 2, window(2, app)
    desk = win.Desktop(api, 1)
    assert execute(desk, desk.state(), plan("close", "calculator"))["ok"]
    api.close_window.assert_called_once_with(2)
    api.send.assert_not_called()


def test_close_fails_on_wrong_app_takeover_or_last_moment_input():
    api = FakeWindows()
    api.fg = 2
    desk = win.Desktop(api, 1)
    close = plan("close", "calculator")
    assert not execute(desk, desk.state(), close)["ok"]
    api.apps[2] = window(2, "calc")
    before = desk.state()
    assert not execute(desk, before, plan("close", "browser"))["ok"]
    api.fg = 3
    assert not execute(desk, before, close)["ok"]
    api.fg = 2
    api.check_focus.side_effect = lambda *_: setattr(api, "last", 124)
    assert not execute(desk, before, close)["ok"]
    api.check_focus.assert_called_once_with(2, False)
    api.close_window.assert_not_called()
    api.send.assert_not_called()


def test_close_posts_wm_close_to_one_handle_and_surfaces_refusal():
    api = object.__new__(win.Win32)
    api.u = Mock()
    api.u.PostMessageW.side_effect = [1, 0]
    api.close_window(72)
    api.u.PostMessageW.assert_called_once_with(72, 0x0010, 0, 0)
    with pytest.raises(OSError, match="关闭"):
        api.close_window(72)


def test_unicode_text_is_emitted_only_as_utf16_down_and_up_in_notepad():
    api = FakeWindows()
    desk = win.Desktop(api, 1)
    assert execute(desk, desk.state(), plan("type", "好🚀"))["ok"]
    assert api.fg == 2
    api.check_focus.assert_called_once_with(2, True)
    events = api.send.call_args.args[0]
    assert [e.key.flags for e in events] == [4, 6] * 3
    assert [e.key.scan for e in events[::2]] == [ord("好"), 0xD83D, 0xDE80]
    assert all(e.key.vk == 0 for e in events)


@pytest.mark.parametrize("change", ["pid", "title", "right", "foreground", "lastInput", "lost-focus", "refused"])
def test_stale_or_unfocused_target_rejects_all_input(change):
    api = FakeWindows()
    desk = win.Desktop(api, 1)
    expected = desk.state()
    if change == "foreground":
        api.fg = 3
    elif change == "lastInput":
        api.last += 1
    elif change == "lost-focus":
        api.check_focus.side_effect = lambda *_: setattr(api, "fg", 3)
    elif change == "refused":
        api.activate = lambda _: None
    else:
        api.apps[2][change] = 99
    result = execute(desk, expected, plan("key", "copy"))
    assert not result["ok"] and result["error"]
    api.send.assert_not_called()


@pytest.mark.parametrize(("app", "action"), [
    ("chrome", plan("type", "你好")), ("notepad", plan("type", "你好\r下一行")),
    ("notepad", plan("type", "x\u2028y")), ("notepad", plan("type", "x" * 181)),
    ("notepad", plan("key", "address")), ("explorer", plan("key", "new_tab")),
    ("calculatorapp", plan("key", "select_all")), ("chrome", plan("key", "enter")),
    ("chrome", plan("key", "copy", target="cmd")), ("chrome", plan("click", [1, False])),
    ("chrome", plan("scroll", True)), ("chrome", plan("scroll", 10)),
    ("other", plan("click", [10, 20])), ("chrome", plan("focus", target="terminal")),
    ("chrome", {**plan("key", "copy"), "extra": "cmd"}), ("chrome", plan("script", "calc")),
])
def test_unsupported_plans(app, action):
    with pytest.raises(ValueError):
        win.validate(action, app)


def test_malformed_request_does_not_stop_worker_or_invoke_input():
    api = FakeWindows()
    desk = win.Desktop(api, 1)
    for line in ("null", "{", "{}", '{"op":"exec"}', '{"op":"execute","expected":null,"plan":{}}'):
        assert not desk.request(line)["ok"]
    assert desk.request('{"op":"state"}')["ok"]
    api.send.assert_not_called()


def test_deny_sensitive_and_system_windows():
    for proc in ("powershell", "cmd", "windowsterminal", "bitwarden", "keepassxc", "consent", "taskmgr"):
        assert not win.allowed(proc, "test", "Window")
    for title in ("密码管理器", "Windows Security", "Enter Password", "终端"):
        assert not win.allowed("chrome", title, "Chrome_WidgetWin_1")
    assert not win.allowed("explorer", "桌面", "Progman")
    assert not win.allowed("notepad", "保存", "#32770")
    assert win.allowed("explorer", "下载", "CabinetWClass")
    win.validate(plan("scroll", -1), "other")


def test_click_hit_testing_and_signed_wheel_on_secondary_display():
    api = object.__new__(win.Win32)
    u = api.u = Mock()

    def bounds(_, ptr):
        ptr._obj.right, ptr._obj.bottom = 500, 300
        return True

    def origin(_, ptr):
        ptr._obj.x, ptr._obj.y = -300, 5
        return True

    u.GetClientRect.side_effect = bounds
    u.ClientToScreen.side_effect = origin
    u.GetSystemMetrics.side_effect = {76: -1920, 77: 0, 78: 3840, 79: 1080}.get
    u.GetAncestor.return_value = 2
    events = api.mouse_inputs(2, "click", [-100, 120])
    assert [e.mouse.flags for e in events] == [0xC001, 2, 4]
    assert events[0].mouse.x * 3840 // 65536 - 1920 == -100
    assert events[0].mouse.y * 1080 // 65536 == 120
    assert api.mouse_inputs(2, "scroll", 1)[1].mouse.data & 0xFFFFFFFF == 0xFFFFFF88
    with pytest.raises(ValueError, match="客户区"):
        api.mouse_inputs(2, "click", [200, 20])
    u.GetAncestor.return_value = 3
    with pytest.raises(ValueError, match="遮挡"):
        api.mouse_inputs(2, "click", [10, 20])
    u.SendInput.assert_not_called()
