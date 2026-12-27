from __future__ import annotations

import ctypes
import subprocess
from datetime import datetime

import psutil


def battery_charge_response() -> str:
    battery = psutil.sensors_battery()
    if battery is None:
        return "I can't read the battery percentage on this device."

    percent = round(float(battery.percent))
    plugged = "charging" if battery.power_plugged else "not charging"
    return f"Battery is at {percent} percent and {plugged}."


def time_response(now: datetime | None = None) -> str:
    current = now or datetime.now()
    return f"It is {current.strftime('%I:%M %p').lstrip('0')}."


def date_response(now: datetime | None = None) -> str:
    current = now or datetime.now()
    return f"Today is {current.strftime('%A, %B %d, %Y')}."


def lock_computer() -> bool:
    try:
        return bool(ctypes.windll.user32.LockWorkStation())
    except Exception:
        return False


def sleep_computer() -> bool:
    try:
        subprocess.Popen(["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"], close_fds=True)
        return True
    except Exception:
        return False


def mute_system_volume() -> bool:
    return _press_key("volumemute")


def unmute_system_volume() -> bool:
    return _press_key("volumemute")


def set_system_volume(percent: int) -> bool:
    clamped = max(0, min(100, int(percent)))
    try:
        import pyautogui

        pyautogui.press("volumemute")
        for _ in range(50):
            pyautogui.press("volumedown")
        for _ in range(round(clamped / 2)):
            pyautogui.press("volumeup")
        return True
    except Exception:
        return False


def _press_key(key: str) -> bool:
    try:
        import pyautogui

        pyautogui.press(key)
        return True
    except Exception:
        return False
