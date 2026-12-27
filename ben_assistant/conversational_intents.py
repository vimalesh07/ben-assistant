from __future__ import annotations

import datetime
import json
import random
import re
import urllib.error
import urllib.request
from typing import Any, Callable, Optional


WEATHER_LOCATION = {
    "name": "your area",
    "lat": None,
    "lon": None,
}
AUTO_LOCATE = True

CAPABILITY_REPLY = (
    "Spotify for music, Chrome and WhatsApp for browsing and messages, "
    "system controls for time, battery, volume, lock and sleep, plus app launch and close."
)
BANTER_REPLIES = [
    "I have my moments.",
    "Just doing my job.",
    "A clean signal helps. I take some credit.",
]
DIAGNOSTIC_TEMPLATES = [
    "All green. CPU at {cpu}%, memory at {ram}%, no errors logged.",
    "Stable. CPU {cpu}%, memory {ram}%. Nothing dramatic, thankfully.",
]


INTENT_PATTERNS: dict[str, list[str]] = {
    "time": [
        "what time is it",
        "whats the time",
        "what's the time",
        "current time",
        "tell me the time",
        "got the time",
        "what time do you have",
        "time please",
    ],
    "date": [
        "what is today's date",
        "whats the date",
        "what's the date",
        "what is the date",
        "today's date",
        "what is today",
        "what day of the month",
    ],
    "day_of_week": [
        "what day is it",
        "what day is today",
        "whats today",
        "what's today",
        "which day is it",
    ],
    "weather": [
        "what's the weather",
        "whats the weather",
        "how's the weather",
        "hows the weather",
        "what is the weather",
        "weather today",
        "weather right now",
        "weather outside",
        "is it raining",
        "is it going to rain",
        "do i need an umbrella",
        "how cold is it",
        "how hot is it",
        "what's the temperature",
        "whats the temperature",
    ],
    "greeting": [
        "hey ben",
        "hi ben",
        "hello ben",
        "good morning ben",
        "good evening ben",
        "good afternoon ben",
        "hey",
        "hello",
        "hi",
    ],
    "how_are_you": [
        "how are you",
        "how's it going",
        "hows it going",
        "how are you doing",
        "you good",
        "you okay",
        "you alright",
    ],
    "self_status": [
        "are you okay",
        "everything working",
        "are you working",
        "systems okay",
        "system okay",
    ],
    "capabilities": [
        "what can you do",
        "what are your commands",
        "what commands do you know",
        "help",
    ],
    "banter": [
        "nice",
        "nice one",
        "you're smart",
        "you are smart",
        "good job",
        "well done",
        "nice work",
    ],
    "nice_to_meet_you": [
        "nice to meet you",
        "good to meet you",
        "pleased to meet you",
        "glad to meet you",
    ],
    "thanks": [
        "thank you",
        "thanks ben",
        "thanks",
        "appreciate it",
        "thanks a lot",
        "cheers ben",
    ],
    "goodbye": [
        "goodbye",
        "have a nice day",
        "have a good day",
        "you have a nice day",
        "you have a good day",
        "good night",
        "see you later",
        "that's all",
        "that will be all",
        "thats all",
        "shut down",
        "go to sleep",
    ],
    "identity": [
        "who are you",
        "who r u",
        "what is your name",
        "whats your name",
        "what's your name",
        "tell me about yourself",
        "introduce yourself",
    ],
}

INTENT_ORDER = [
    "weather",
    "time",
    "date",
    "day_of_week",
    "greeting",
    "identity",
    "capabilities",
    "thanks",
    "goodbye",
    "banter",
    "nice_to_meet_you",
    "self_status",
    "how_are_you",
]


def _normalize(text: str) -> str:
    normalized = str(text or "").lower().strip()
    normalized = re.sub(r"[^\w\s']", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    normalized = re.sub(r"^(hey|ok|okay)\s+", "", normalized).strip()
    normalized = re.sub(r"^(ben|buddy)\s+", "", normalized).strip()
    return normalized


def match_intent(raw_text: str) -> tuple[Optional[str], Optional[str]]:
    text = _normalize(raw_text)
    if not text:
        return None, None
    for intent in INTENT_ORDER:
        for phrase in INTENT_PATTERNS[intent]:
            if _phrase_matches(text, phrase):
                return intent, phrase
    return None, None


def _phrase_matches(text: str, phrase: str) -> bool:
    if phrase in {"nice", "nice one"}:
        return text == phrase
    return bool(re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text))


def handle_intent(
    intent: str,
    payload: Optional[str] = None,
    memory: Any | None = None,
    now: datetime.datetime | None = None,
) -> str:
    handler = _HANDLERS.get(intent)
    if handler is None:
        return "I'm not sure how to answer that."
    return handler(payload, memory, now)


def _handle_time(_payload: Optional[str] = None, _memory: Any | None = None, now: datetime.datetime | None = None) -> str:
    current = now or datetime.datetime.now()
    return f"It's {current.strftime('%I:%M %p').lstrip('0')}."


def _handle_date(_payload: Optional[str] = None, _memory: Any | None = None, now: datetime.datetime | None = None) -> str:
    today = (now or datetime.datetime.now()).date()
    return f"Today is {today.strftime('%A, %B')} {today.day}."


def _handle_day_of_week(_payload: Optional[str] = None, _memory: Any | None = None, now: datetime.datetime | None = None) -> str:
    today = (now or datetime.datetime.now()).date()
    return f"It's {today.strftime('%A')}."


def _handle_weather(_payload: Optional[str] = None, _memory: Any | None = None, _now: datetime.datetime | None = None) -> str:
    coords = _get_coordinates()
    if coords is None:
        return "I don't have a location set for weather."

    lat, lon, place = coords
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,weather_code,relative_humidity_2m"
        "&temperature_unit=fahrenheit"
    )
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            data = json.loads(response.read().decode("utf-8"))
        current = data["current"]
        temp = round(current["temperature_2m"])
        condition = _WEATHER_CODES.get(current.get("weather_code", -1), "mixed conditions")
        return f"It's {temp} degrees with {condition} in {place}."
    except (urllib.error.URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError):
        return "I couldn't reach the weather service right now."


def _get_coordinates() -> Optional[tuple[float, float, str]]:
    lat = WEATHER_LOCATION["lat"]
    lon = WEATHER_LOCATION["lon"]
    name = WEATHER_LOCATION["name"]
    if lat is not None and lon is not None:
        return float(lat), float(lon), str(name)
    if not AUTO_LOCATE:
        return None
    try:
        with urllib.request.urlopen("http://ip-api.com/json/", timeout=4) as response:
            data = json.loads(response.read().decode("utf-8"))
        if data.get("status") == "success":
            return float(data["lat"]), float(data["lon"]), str(data.get("city") or "your area")
    except (urllib.error.URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError):
        return None
    return None


def _handle_greeting(_payload: Optional[str] = None, memory: Any | None = None, now: datetime.datetime | None = None) -> str:
    return _session_greeting(memory, now=now)


def _handle_how_are_you(_payload: Optional[str] = None, memory: Any | None = None, now: datetime.datetime | None = None) -> str:
    return _session_greeting(memory, now=now, mid_session_reply="Running well.")


def _session_greeting(
    memory: Any | None,
    now: datetime.datetime | None = None,
    mid_session_reply: str | None = None,
) -> str:
    current = now or datetime.datetime.now()
    today = current.date().isoformat()
    if memory is not None:
        try:
            memory.ensure_session(current)
            last_session_date = str(memory.recall("last_session_date", ""))
            if last_session_date != today:
                memory.remember("last_session_date", today)
                memory.remember("session_start_time", current.isoformat(timespec="seconds"))
                memory.remember("session_action_count", 0)
                return _first_boot_greeting(current)
        except Exception:
            pass
    if mid_session_reply:
        return mid_session_reply
    hour = current.hour
    if hour < 12:
        return "Good morning."
    if hour < 18:
        return "Good afternoon."
    return "Good evening."


def _first_boot_greeting(now: datetime.datetime) -> str:
    hour = now.hour
    if 5 <= hour < 11:
        return "Morning. Systems nominal - what's first?"
    if 11 <= hour < 17:
        return "Afternoon. All systems green, standing by."
    if 17 <= hour < 22:
        return "Evening. Ready when you are."
    return "Still up? Everything's running fine here. What do you need?"


def _handle_nice_to_meet_you(_payload: Optional[str] = None, memory: Any | None = None, _now: datetime.datetime | None = None) -> str:
    if memory is not None:
        introduced = bool(memory.recall("has_introduced", False))
        if introduced:
            return "We've met - unless something changed."
        memory.remember("has_introduced", True)
    return "Nice to meet you too. I'm ready when you are."


def _handle_thanks(_payload: Optional[str] = None, _memory: Any | None = None, _now: datetime.datetime | None = None) -> str:
    return "Anytime."


def _handle_goodbye(_payload: Optional[str] = None, memory: Any | None = None, _now: datetime.datetime | None = None) -> str:
    callback = _last_action_callback(memory)
    if callback:
        return callback
    return "Standing by."


def _handle_capabilities(_payload: Optional[str] = None, _memory: Any | None = None, _now: datetime.datetime | None = None) -> str:
    return CAPABILITY_REPLY


def _handle_self_status(_payload: Optional[str] = None, memory: Any | None = None, _now: datetime.datetime | None = None) -> str:
    cpu, ram = _system_load()
    template = random.choice(DIAGNOSTIC_TEMPLATES)
    return template.format(cpu=cpu, ram=ram)


def _handle_banter(_payload: Optional[str] = None, memory: Any | None = None, _now: datetime.datetime | None = None) -> str:
    if memory is not None and int(memory.recall("banter_response_count", 0) or 0) > 0:
        memory.remember("banter_response_count", int(memory.recall("banter_response_count", 0) or 0) + 1)
        return "Noted."
    if memory is not None:
        memory.remember("banter_response_count", 1)
    return random.choice(BANTER_REPLIES)


def _system_load() -> tuple[int, int]:
    try:
        import psutil

        return round(float(psutil.cpu_percent(interval=0.0))), round(float(psutil.virtual_memory().percent))
    except Exception:
        return 0, 0


def _last_action_callback(memory: Any | None) -> str:
    if memory is None:
        return ""
    action_type = str(memory.recall("last_action_type", "") or "")
    target = str(memory.recall("last_action_target", "") or "")
    if not action_type:
        return ""
    if action_type.startswith("spotify"):
        if "playlist" in action_type and target:
            return f"Standing by. Your {target} playlist's still running if you need it."
        return "Standing by. Spotify's still running if you need it."
    if action_type.startswith("chrome"):
        return "Standing by. Chrome's still open if you need it."
    if action_type.startswith("app") and target:
        return f"Standing by. {target} should be ready if you need it."
    return "Standing by. Last automation is handled."


def _handle_identity(_payload: Optional[str] = None, _memory: Any | None = None, _now: datetime.datetime | None = None) -> str:
    return "I am BEN, your desktop AI companion. I can play music on Spotify, launch apps, control system volume, check the time, and assist you hands-free."


_WEATHER_CODES = {
    0: "clear skies",
    1: "mostly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    48: "foggy",
    51: "light drizzle",
    53: "drizzle",
    55: "heavy drizzle",
    61: "light rain",
    63: "rain",
    65: "heavy rain",
    71: "light snow",
    73: "snow",
    75: "heavy snow",
    80: "rain showers",
    81: "rain showers",
    82: "violent rain showers",
    95: "thunderstorms",
    96: "thunderstorms with hail",
    99: "severe thunderstorms with hail",
}

_HANDLERS: dict[str, Callable[[Optional[str], Any | None, datetime.datetime | None], str]] = {
    "time": _handle_time,
    "date": _handle_date,
    "day_of_week": _handle_day_of_week,
    "weather": _handle_weather,
    "greeting": _handle_greeting,
    "identity": _handle_identity,
    "how_are_you": _handle_how_are_you,
    "nice_to_meet_you": _handle_nice_to_meet_you,
    "capabilities": _handle_capabilities,
    "self_status": _handle_self_status,
    "banter": _handle_banter,
    "thanks": _handle_thanks,
    "goodbye": _handle_goodbye,
}
