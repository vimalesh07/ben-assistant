from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from ben_assistant.models import ActionRequest, ActionResult, RiskLevel


Executor = Callable[["ExecutionContext", dict[str, Any]], ActionResult | bool | str]


@dataclass
class ExecutionContext:
    spotify: Any
    chrome: Any
    app: Any
    memory: Any
    news: Any = None
    profiles: Any = None
    research: Any = None
    tasks: Any = None
    browser: Any = None
    youtube: Any = None
    whatsapp: Any = None
    booking: Any = None
    comparison: Any = None
    productivity: Any = None
    routines: Any = None
    system_operations: dict[str, Callable[..., Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class Capability:
    name: str
    executor: Executor
    argument_schema: dict[str, type] = field(default_factory=dict)
    required_arguments: tuple[str, ...] = ()
    risk: RiskLevel = RiskLevel.LOW
    requires_confirmation: bool = False
    platforms: tuple[str, ...] = ("windows",)
    timeout_seconds: float = 15.0
    resource_lock: str = "desktop"
    success_message: str = "Done."
    failure_message: str = "I couldn't complete that."
    information_action: bool = False
    planner_visible: bool = True
    pack: str = "CorePack"
    examples: tuple[str, ...] = ()
    help_text: str = ""
    availability_check: Callable[[], bool] | None = None


class CapabilityError(ValueError):
    pass


class CapabilityRegistry:
    def __init__(self) -> None:
        self._items: dict[str, Capability] = {}
        self._aliases: dict[str, str] = {}

    def register(self, capability: Capability, aliases: tuple[str, ...] = ()) -> None:
        if capability.name in self._items:
            raise CapabilityError(f"Duplicate capability: {capability.name}")
        self._items[capability.name] = capability
        for alias in aliases:
            self._aliases[alias] = capability.name

    def resolve(self, name: str) -> Capability | None:
        canonical = self._aliases.get(str(name or "").strip(), str(name or "").strip())
        return self._items.get(canonical)

    def require(self, name: str) -> Capability:
        capability = self.resolve(name)
        if capability is None:
            raise CapabilityError(f"Unsupported action: {name}")
        return capability

    def names(self, planner_only: bool = False) -> list[str]:
        return sorted(
            name for name, capability in self._items.items()
            if not planner_only or capability.planner_visible
        )

    def planner_schema(self) -> list[dict[str, Any]]:
        return [
            {
                "action": item.name,
                "arguments": {key: value.__name__ for key, value in item.argument_schema.items()},
                "required": list(item.required_arguments),
                "risk": item.risk.value,
                "pack": item.pack,
            }
            for item in sorted(self._items.values(), key=lambda item: item.name)
            if item.planner_visible
        ]

    def help_summary(self) -> str:
        packs: dict[str, int] = {}
        for capability in self._items.values():
            if capability.availability_check and not capability.availability_check():
                continue
            packs[capability.pack] = packs.get(capability.pack, 0) + 1
        return "Available capability packs: " + ", ".join(
            f"{name} ({count})" for name, count in sorted(packs.items())
        ) + "."

    def validate(self, request: ActionRequest) -> tuple[Capability, dict[str, Any]]:
        capability = self.require(request.action)
        arguments = dict(request.arguments or {})
        missing = [name for name in capability.required_arguments if arguments.get(name) in {None, ""}]
        if missing:
            raise CapabilityError(f"Missing arguments for {capability.name}: {', '.join(missing)}")
        unknown = set(arguments) - set(capability.argument_schema)
        if unknown:
            raise CapabilityError(f"Unsupported arguments for {capability.name}: {', '.join(sorted(unknown))}")
        for name, expected in capability.argument_schema.items():
            if name not in arguments or arguments[name] is None:
                continue
            value = arguments[name]
            if expected is int and isinstance(value, str) and value.strip().lstrip("-").isdigit():
                arguments[name] = int(value)
                value = arguments[name]
            if expected is bool and isinstance(value, str):
                arguments[name] = value.strip().lower() in {"1", "true", "yes", "on"}
                value = arguments[name]
            if not isinstance(value, expected):
                raise CapabilityError(f"Argument {name} for {capability.name} must be {expected.__name__}")
        if "level" in arguments and not 0 <= int(arguments["level"]) <= 100:
            raise CapabilityError("Volume must be between 0 and 100")
        return capability, arguments

    def execute(self, request: ActionRequest, context: ExecutionContext) -> ActionResult:
        started = time.monotonic()
        try:
            capability, arguments = self.validate(request)
            raw = capability.executor(context, arguments)
            result = _coerce_result(capability, raw)
            for key, value in arguments.items():
                result.data.setdefault(key, value)
            if result.message:
                try:
                    result.message = result.message.format(**arguments)
                except (KeyError, ValueError):
                    pass
            if capability.information_action:
                result.data["information"] = True
        except CapabilityError as exc:
            result = ActionResult(False, request.action, error_code="unsupported_or_invalid", message=str(exc))
        except Exception as exc:
            capability = self.resolve(request.action)
            message = capability.failure_message if capability else "I couldn't complete that."
            result = ActionResult(False, request.action, error_code="execution_error", message=message, data={"detail": str(exc)})
        result.duration_ms = (time.monotonic() - started) * 1000.0
        return result


def arguments_for_action(action: str, target: Any) -> dict[str, Any]:
    if action in {"play", "search_and_play", "play_playlist", "search", "chrome_search"}:
        return {"query": str(target or "").strip()} if target not in {None, ""} else {}
    if action in {"set_volume", "set_system_volume"}:
        return {"level": int(target or 0)}
    if action in {"open_app", "close_app"}:
        return {"name": str(target or "").strip()}
    if action == "chrome_whatsapp_message_self":
        return {"text": str(target or "").strip()}
    if action == "remember_preference" and isinstance(target, dict):
        return {"key": str(target.get("key") or ""), "value": target.get("value")}
    if action == "news_fetch" and isinstance(target, dict):
        return dict(target)
    if action in {"profile_activate"}:
        return {"profile": str(target or "default")}
    if action == "web_search_visible":
        return {"query": str(target or "").strip()}
    return {}


def build_default_registry() -> CapabilityRegistry:
    registry = CapabilityRegistry()

    def add(name: str, executor: Executor, **kwargs: Any) -> None:
        if "pack" not in kwargs:
            if name.startswith(("chrome_", "browser_")):
                kwargs["pack"] = "BrowserPack"
            elif name.startswith("news_"):
                kwargs["pack"] = "NewsPack"
            elif name.startswith("web_"):
                kwargs["pack"] = "ResearchPack"
            elif name.startswith("youtube_"):
                kwargs["pack"] = "YouTubePack"
            elif name.startswith("whatsapp_"):
                kwargs["pack"] = "WhatsAppDesktopPack"
            elif name.startswith("booking_"):
                kwargs["pack"] = "BookingPack"
            elif name.startswith(("timer_", "reminder_", "files_", "routine_")):
                kwargs["pack"] = "ProductivityPack"
            elif name in {
                "open_spotify", "close_spotify", "spotify_maximize", "spotify_minimize",
                "play", "search_and_play", "play_top_result", "pause", "resume", "next",
                "previous", "shuffle_on", "shuffle_off", "repeat_on", "repeat_off",
                "repeat_track", "repeat_playlist", "like_song", "unlike_song", "set_volume",
                "increase_volume", "decrease_volume", "mute", "unmute", "play_liked_songs",
                "play_playlist", "search", "current_song", "spotify_status",
            }:
                kwargs["pack"] = "SpotifyPack"
        registry.register(Capability(name=name, executor=executor, **kwargs))

    def spotify_bool(method: str) -> Executor:
        return lambda ctx, _args: bool(getattr(ctx.spotify, method)())

    def chrome_bool(method: str) -> Executor:
        return lambda ctx, _args: bool(getattr(ctx.chrome, method)())

    add("open_spotify", spotify_bool("open_spotify"), success_message="Opened Spotify.", failure_message="I couldn't open Spotify.", resource_lock="spotify", pack="SpotifyPack")
    add("close_spotify", spotify_bool("close_spotify"), success_message="Closed Spotify.", failure_message="I couldn't close Spotify.", resource_lock="spotify")
    add("spotify_maximize", spotify_bool("maximize"), success_message="Maximized Spotify.", resource_lock="spotify")
    add("spotify_minimize", spotify_bool("minimize"), success_message="Minimized Spotify.", resource_lock="spotify")
    add("play", _play, argument_schema={"query": str}, success_message="Playback started.", failure_message="Spotify is open, but I couldn't start the song.", resource_lock="spotify")
    add("search_and_play", _search_and_play, argument_schema={"query": str}, required_arguments=("query",), success_message="Playback started.", failure_message="Spotify is open, but I couldn't start the song.", resource_lock="spotify")
    add("play_top_result", lambda ctx, _args: "attempted" in str(ctx.spotify.play_top_result()).lower(), resource_lock="spotify")
    add("pause", spotify_bool("play_pause"), success_message="Paused Spotify.", resource_lock="spotify")
    add("resume", spotify_bool("play_pause"), success_message="Resumed Spotify.", resource_lock="spotify")
    add("next", spotify_bool("next_track"), success_message="Skipped to the next track.", resource_lock="spotify")
    add("previous", spotify_bool("previous_track"), success_message="Went to the previous track.", resource_lock="spotify")
    add("shuffle_on", spotify_bool("shuffle_on"), success_message="Shuffle is on.", resource_lock="spotify")
    add("shuffle_off", spotify_bool("shuffle_off"), success_message="Shuffle is off.", resource_lock="spotify")
    add("repeat_on", spotify_bool("repeat_on"), success_message="Repeat is on.", resource_lock="spotify")
    add("repeat_off", spotify_bool("repeat_off"), success_message="Repeat is off.", resource_lock="spotify")
    add("repeat_track", spotify_bool("repeat_track"), success_message="Repeating this track.", resource_lock="spotify")
    add("repeat_playlist", spotify_bool("repeat_playlist"), success_message="Repeating this playlist.", resource_lock="spotify")
    add("like_song", spotify_bool("like_current_song"), success_message="Liked the current song.", resource_lock="spotify")
    add("unlike_song", spotify_bool("unlike_current_song"), success_message="Removed the current song from liked songs.", resource_lock="spotify")
    add("set_volume", lambda ctx, args: bool(ctx.spotify.set_volume(args["level"])), argument_schema={"level": int}, required_arguments=("level",), success_message="Spotify volume set to {level}%.", resource_lock="spotify")
    add("increase_volume", spotify_bool("increase_volume"), success_message="Spotify volume increased.", resource_lock="spotify")
    add("decrease_volume", spotify_bool("decrease_volume"), success_message="Spotify volume decreased.", resource_lock="spotify")
    add("mute", spotify_bool("mute"), success_message="Spotify muted.", resource_lock="spotify")
    add("unmute", spotify_bool("unmute"), success_message="Spotify unmuted.", resource_lock="spotify")
    add("play_liked_songs", spotify_bool("play_liked_songs"), success_message="Playing liked songs.", resource_lock="spotify")
    add("play_playlist", lambda ctx, args: bool(ctx.spotify.play_playlist(args["query"])), argument_schema={"query": str}, required_arguments=("query",), success_message="Playlist started.", resource_lock="spotify")
    add("search", lambda ctx, args: bool(ctx.spotify.search(args.get("query", ""))), argument_schema={"query": str}, required_arguments=("query",), success_message="Spotify search opened.", resource_lock="spotify")
    add("current_song", _current_song, success_message="", information_action=True, resource_lock="spotify")
    add("spotify_status", _spotify_status, success_message="", information_action=True, resource_lock="spotify")

    add("chrome_open", chrome_bool("open_chrome"), success_message="Opened Chrome.", failure_message="Chrome didn't respond.", resource_lock="chrome")
    add("chrome_close", chrome_bool("close_chrome"), success_message="Closed Chrome.", failure_message="Chrome didn't respond.", resource_lock="chrome")
    add("chrome_maximize", chrome_bool("maximize"), success_message="Maximized Chrome.", failure_message="Chrome didn't respond.", resource_lock="chrome")
    add("chrome_minimize", chrome_bool("minimize"), success_message="Minimized Chrome.", failure_message="Chrome didn't respond.", resource_lock="chrome")
    add("chrome_search", lambda ctx, args: bool(ctx.chrome.search(args["query"])), argument_schema={"query": str}, required_arguments=("query",), success_message="Search opened in Chrome.", failure_message="Chrome didn't respond.", resource_lock="chrome")
    add("chrome_whatsapp_message_self", lambda ctx, args: bool(ctx.chrome.message_self(args["text"])), argument_schema={"text": str}, required_arguments=("text",), success_message="Message sent.", failure_message="I couldn't send that WhatsApp message.", resource_lock="chrome")

    add("battery_status", lambda ctx, _args: _system_text(ctx, "battery"), information_action=True, resource_lock="system")
    add("time_status", lambda ctx, _args: _system_text(ctx, "time"), information_action=True, resource_lock="system")
    add("date_status", lambda ctx, _args: _system_text(ctx, "date"), information_action=True, resource_lock="system")
    add("mute_system_volume", lambda ctx, _args: bool(_system_call(ctx, "mute")), success_message="System volume muted.", resource_lock="system")
    add("unmute_system_volume", lambda ctx, _args: bool(_system_call(ctx, "unmute")), success_message="System volume unmuted.", resource_lock="system")
    add("set_system_volume", lambda ctx, args: bool(_system_call(ctx, "set_volume", args["level"])), argument_schema={"level": int}, required_arguments=("level",), success_message="System volume set to {level}%.", resource_lock="system")
    add("lock_computer", lambda ctx, _args: bool(_system_call(ctx, "lock")), risk=RiskLevel.HIGH, requires_confirmation=True, success_message="Computer locked.", resource_lock="desktop")
    add("sleep_computer", lambda ctx, _args: bool(_system_call(ctx, "sleep")), risk=RiskLevel.HIGH, requires_confirmation=True, success_message="Computer is going to sleep.", resource_lock="desktop")

    add("open_app", lambda ctx, args: bool(ctx.app.open_app(args["name"])), argument_schema={"name": str}, required_arguments=("name",), success_message="Application opened.", failure_message="I couldn't find that application.", resource_lock="desktop")
    add("close_app", lambda ctx, args: bool(ctx.app.close_app(args["name"])), argument_schema={"name": str}, required_arguments=("name",), risk=RiskLevel.HIGH, requires_confirmation=True, success_message="Application closed.", failure_message="I couldn't find that application.", resource_lock="desktop")

    add("listening_status", lambda _ctx, _args: ActionResult(True, "listening_status", message="Yes, I'm listening."), information_action=True, planner_visible=False, resource_lock="none")
    add("capabilities", lambda _ctx, _args: ActionResult(True, "capabilities", message=registry.help_summary()), information_action=True, planner_visible=False, resource_lock="none")
    add("repeat_last_response", _repeat_response, information_action=True, planner_visible=False, resource_lock="none")
    add("cancel_pending", lambda _ctx, _args: ActionResult(True, "cancel_pending", message="Cancelled."), information_action=True, planner_visible=False, resource_lock="none")
    add("remember_preference", _remember_preference, argument_schema={"key": str, "value": object}, required_arguments=("key",), success_message="Remembered.", resource_lock="memory")
    add("news_fetch", _news_fetch, argument_schema={
        "category": str, "topic": str, "named_entity": str, "location": str, "language": str,
        "time_window": str, "start_date": str, "end_date": str, "source_allowlist": list,
        "source_blocklist": list, "official_only": bool, "verified_only": bool,
        "include_rumours": bool, "exclude_terms": list, "count": int, "sort": str,
        "detail_level": str, "explain_first": bool,
    }, success_message="", failure_message="I couldn't retrieve current news.", information_action=True, resource_lock="network", pack="NewsPack")
    add("news_followup", _news_followup, argument_schema={"operation": str, "index": int, "second_index": int}, required_arguments=("operation",), information_action=True, resource_lock="network", pack="NewsPack")
    add("profile_activate", _profile_activate, argument_schema={"profile": str}, required_arguments=("profile",), success_message="Profile activated.", information_action=True, resource_lock="profile")
    add("profile_status", _profile_status, information_action=True, resource_lock="profile")
    add("web_search_visible", _web_search_visible, argument_schema={"query": str}, required_arguments=("query",), success_message="Opened Google research.", resource_lock="chrome")
    add("web_research", _web_research, argument_schema={"question": str}, required_arguments=("question",), information_action=True, resource_lock="network")
    add("web_research_followup", _web_research_followup, argument_schema={"instruction": str}, required_arguments=("instruction",), information_action=True, resource_lock="network")

    add("browser_list_tabs", _browser_list_tabs, information_action=True, resource_lock="chrome", pack="BrowserPack", planner_visible=False)
    add("browser_close_active_tab", _browser_close_active_tab, success_message="Closed the BEN-owned tab.", failure_message="I couldn't find an active BEN-owned tab.", resource_lock="chrome", pack="BrowserPack")
    add("browser_open_result", _browser_open_result, argument_schema={"index": int}, required_arguments=("index",), success_message="Opened the result in a new tab.", failure_message="I couldn't open that result.", resource_lock="chrome", pack="BrowserPack")
    add("browser_focus_search", _browser_focus_search, success_message="Returned to the search results.", failure_message="I couldn't find that BEN search tab.", resource_lock="chrome", pack="BrowserPack")

    add("youtube_open", lambda ctx, _args: bool(ctx.youtube.open()), success_message="Opened YouTube.", resource_lock="chrome", pack="YouTubePack")
    add("youtube_search", lambda ctx, args: bool(ctx.youtube.search(args["query"])), argument_schema={"query": str}, required_arguments=("query",), success_message="Opened YouTube search.", resource_lock="chrome", pack="YouTubePack")
    add("youtube_play_video", lambda ctx, args: "Playing the requested YouTube video." if ctx.youtube.play_video(args["query"]) else False, argument_schema={"query": str}, required_arguments=("query",), success_message="Started the requested YouTube video.", failure_message="I found the YouTube search, but couldn't verify that a video started.", information_action=True, resource_lock="chrome", pack="YouTubePack")
    add("youtube_open_result", lambda ctx, args: bool(ctx.youtube.open_result(args["index"])), argument_schema={"index": int}, required_arguments=("index",), success_message="Opened the YouTube result.", resource_lock="chrome", pack="YouTubePack")
    add("youtube_play_top_result", lambda ctx, _args: "Playing the top YouTube result." if ctx.youtube.play_top_result() else False, success_message="Started the top YouTube result.", failure_message="I couldn't verify that the top YouTube result opened.", information_action=True, resource_lock="chrome", pack="YouTubePack")
    add("youtube_open_channel", lambda ctx, args: bool(ctx.youtube.open_channel(args["query"])), argument_schema={"query": str}, required_arguments=("query",), success_message="Opened the YouTube channel search.", resource_lock="chrome", pack="YouTubePack")
    for name, method, message in (
        ("youtube_pause", "pause", "Paused YouTube."),
        ("youtube_resume", "resume", "Resumed YouTube."),
        ("youtube_next", "next", "Skipped to the next YouTube video."),
        ("youtube_previous", "previous", "Returned to the previous YouTube video."),
        ("youtube_mute", "mute", "Muted YouTube."),
        ("youtube_unmute", "unmute", "Unmuted YouTube."),
        ("youtube_fullscreen", "fullscreen", "YouTube is fullscreen."),
        ("youtube_exit_fullscreen", "exit_fullscreen", "Exited YouTube fullscreen."),
        ("youtube_close", "close", "Closed YouTube."),
    ):
        add(name, lambda ctx, _args, method=method: bool(getattr(ctx.youtube, method)()), success_message=message, resource_lock="chrome", pack="YouTubePack")
    add("youtube_status", _youtube_status, information_action=True, resource_lock="chrome", pack="YouTubePack")

    add("whatsapp_desktop_open", lambda ctx, _args: "WhatsApp Desktop is open." if ctx.whatsapp.open() else False, success_message="Opened WhatsApp Desktop.", failure_message="WhatsApp Desktop is unavailable.", information_action=True, resource_lock="whatsapp", pack="WhatsAppDesktopPack")
    add("whatsapp_desktop_close", lambda ctx, _args: bool(ctx.whatsapp.close()), success_message="Closed WhatsApp.", resource_lock="whatsapp", pack="WhatsAppDesktopPack")
    add("whatsapp_open_chat", lambda ctx, args: bool(ctx.whatsapp.open_chat(args["contact"])), argument_schema={"contact": str}, required_arguments=("contact",), success_message="Opened the verified WhatsApp chat.", failure_message="I couldn't resolve that contact safely.", resource_lock="whatsapp", pack="WhatsAppDesktopPack")
    add("whatsapp_draft", lambda ctx, args: bool(ctx.whatsapp.draft(args["contact"], args["message"])), argument_schema={"contact": str, "message": str}, required_arguments=("contact", "message"), success_message="Drafted the message without sending it.", failure_message="I couldn't draft that message safely.", resource_lock="whatsapp", pack="WhatsAppDesktopPack")
    add("whatsapp_send", lambda ctx, args: bool(ctx.whatsapp.send(args["contact"], args["message"])), argument_schema={"contact": str, "message": str}, required_arguments=("contact", "message"), risk=RiskLevel.HIGH, requires_confirmation=True, success_message="Sent.", failure_message="I couldn't send that message.", resource_lock="whatsapp", pack="WhatsAppDesktopPack")
    add("whatsapp_send_file", lambda ctx, args: bool(ctx.whatsapp.send_file(args["contact"], args["path"])), argument_schema={"contact": str, "path": str}, required_arguments=("contact", "path"), risk=RiskLevel.HIGH, requires_confirmation=True, success_message="File sent.", failure_message="I couldn't send that file.", resource_lock="whatsapp", pack="WhatsAppDesktopPack")
    add("whatsapp_reply_draft", lambda ctx, args: bool(ctx.whatsapp.reply_draft(args["message"])), argument_schema={"message": str}, required_arguments=("message",), success_message="Drafted the reply without sending it.", resource_lock="whatsapp", pack="WhatsAppDesktopPack")
    add("whatsapp_reply_send", lambda ctx, args: bool(ctx.whatsapp.send_current(args["message"])), argument_schema={"message": str}, required_arguments=("message",), risk=RiskLevel.HIGH, requires_confirmation=True, success_message="Reply sent.", failure_message="I couldn't send the reply.", resource_lock="whatsapp", pack="WhatsAppDesktopPack")
    add("whatsapp_status", _whatsapp_status, information_action=True, resource_lock="whatsapp", pack="WhatsAppDesktopPack")

    add("comparison", _comparison, argument_schema={"subject_a": str, "subject_b": str}, required_arguments=("subject_a", "subject_b"), information_action=True, resource_lock="network", pack="ResearchPack")

    add("timer_set", lambda ctx, args: ctx.productivity.set_timer(args["seconds"]), argument_schema={"seconds": int}, required_arguments=("seconds",), information_action=True, resource_lock="none", pack="ProductivityPack")
    add("reminder_add", lambda ctx, args: ctx.productivity.add_reminder(args["when"], args["text"]), argument_schema={"when": str, "text": str}, required_arguments=("when", "text"), information_action=True, resource_lock="memory", pack="ProductivityPack")
    add("reminder_list", lambda ctx, _args: ctx.productivity.list_reminders(), information_action=True, resource_lock="memory", pack="ProductivityPack")
    add("reminder_cancel", lambda ctx, args: bool(ctx.productivity.cancel_reminder(args["index"])), argument_schema={"index": int}, required_arguments=("index",), success_message="Reminder cancelled.", resource_lock="memory", pack="ProductivityPack")
    add("files_find", _files_find, argument_schema={"query": str}, required_arguments=("query",), information_action=True, resource_lock="filesystem", pack="ProductivityPack")
    add("files_recent_pdfs", _files_recent_pdfs, information_action=True, resource_lock="filesystem", pack="ProductivityPack")
    add("files_open_folder", lambda ctx, args: bool(ctx.productivity.open_known_folder(args["name"])), argument_schema={"name": str}, required_arguments=("name",), success_message="Opened the folder.", resource_lock="filesystem", pack="ProductivityPack")
    add("files_copy", lambda ctx, args: bool(ctx.productivity.copy_file(args["source"], args["destination"])), argument_schema={"source": str, "destination": str}, required_arguments=("source", "destination"), success_message="Copied the file.", failure_message="I couldn't copy it without overwriting or guessing a path.", resource_lock="filesystem", pack="ProductivityPack")
    add("files_move", lambda ctx, args: bool(ctx.productivity.move_file(args["source"], args["destination"])), argument_schema={"source": str, "destination": str}, required_arguments=("source", "destination"), success_message="Moved the file.", failure_message="I couldn't move it without overwriting or guessing a path.", resource_lock="filesystem", pack="ProductivityPack")
    add("routine_start", lambda ctx, args: ctx.routines.start(args["name"]), argument_schema={"name": str}, required_arguments=("name",), information_action=True, resource_lock="profile", pack="ProductivityPack")
    return registry


def _coerce_result(capability: Capability, raw: ActionResult | bool | str) -> ActionResult:
    if isinstance(raw, ActionResult):
        if not raw.action:
            raw.action = capability.name
        if raw.success and not raw.message and not raw.data and not capability.success_message:
            return ActionResult(False, capability.name, error_code="empty_success", message="The action returned no result.")
        return raw
    if isinstance(raw, bool):
        message = capability.success_message if raw else capability.failure_message
        return ActionResult(raw, capability.name, message=message, error_code="" if raw else "controller_failed")
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return ActionResult(False, capability.name, error_code="empty_success", message="The action returned no result.")
        return ActionResult(True, capability.name, message=text, data={"text": text})
    return ActionResult(False, capability.name, error_code="invalid_result", message=capability.failure_message)


def _play(ctx: ExecutionContext, args: dict[str, Any]) -> ActionResult | bool:
    query = str(args.get("query") or "").strip()
    if query.lower() in {"play", "start", "music", "song", "spotify"}:
        query = ""
    if not query:
        return bool(ctx.spotify.play_pause())
    result = str(ctx.spotify.play_song(query))
    success = result.startswith("I sent the play command")
    return ActionResult(success, "play", data={"query": query}, message="Playback started." if success else "Spotify is open, but I couldn't start the song.", error_code="" if success else "controller_failed")


def _search_and_play(ctx: ExecutionContext, args: dict[str, Any]) -> ActionResult:
    query = args["query"]
    result = str(ctx.spotify.search_and_play(query))
    success = result.startswith("I sent the play command")
    return ActionResult(success, "search_and_play", data={"query": query}, message="Playback started." if success else "Spotify is open, but I couldn't start the song.")


def _current_song(ctx: ExecutionContext, _args: dict[str, Any]) -> ActionResult:
    text = str(ctx.spotify.current_song()).strip()
    return ActionResult(bool(text), "current_song", data={"text": text}, message=text or "I couldn't determine the current song.")


def _spotify_status(ctx: ExecutionContext, _args: dict[str, Any]) -> ActionResult:
    if hasattr(ctx.spotify, "spotify_status"):
        status = ctx.spotify.spotify_status()
        text = f"Spotify is {'running' if status.get('spotify_running') else 'not running'}."
    else:
        text = f"Spotify is {str(ctx.spotify.spotify_state()).replace('_', ' ')}."
        status = {"state": text}
    return ActionResult(True, "spotify_status", data=status, message=text)


def _system_call(ctx: ExecutionContext, name: str, *args: Any) -> Any:
    operation = ctx.system_operations.get(name)
    if operation is None:
        raise CapabilityError(f"System operation is unavailable: {name}")
    return operation(*args)


def _system_text(ctx: ExecutionContext, name: str) -> ActionResult:
    text = str(_system_call(ctx, name)).strip()
    return ActionResult(bool(text), f"{name}_status", data={"text": text}, message=text)


def _repeat_response(ctx: ExecutionContext, _args: dict[str, Any]) -> ActionResult:
    text = str(ctx.memory.recall("last_spoken_response") or "Nothing to repeat.")
    return ActionResult(True, "repeat_last_response", message=text, data={"text": text})


def _remember_preference(ctx: ExecutionContext, args: dict[str, Any]) -> bool:
    ctx.memory.remember_preference(args["key"], args.get("value"))
    return True


def _news_fetch(ctx: ExecutionContext, args: dict[str, Any]) -> ActionResult:
    if ctx.news is None:
        return ActionResult(False, "news_fetch", error_code="news_unavailable", message="I couldn't retrieve current news.")
    filters = {key: value for key, value in args.items() if key not in {"category", "topic", "count", "explain_first"}}
    stories = ctx.news.fetch(category=args.get("category", "latest"), topic=args.get("topic", ""), count=args.get("count", 3), **filters)
    result = ctx.news.result_for(stories, requested_count=args.get("count"))
    if ctx.tasks is not None:
        context = ctx.tasks.create(
            "news",
            str(args.get("topic") or args.get("category") or "news"),
            normalized_intent="news.fetch",
            collected_slots=dict(args),
            result_items=[story.to_dict() for story in stories],
            source_references=[story.to_dict() for story in stories],
        )
        result.data["task_id"] = context.task_id
    if result.success and args.get("explain_first") and stories and ctx.research is not None:
        from ben_assistant.web_research import ResearchRequest

        answer = ctx.research.research(ResearchRequest(stories[0].title))
        if answer.success:
            result.data["display_text"] = f"{result.data.get('display_text', result.message)}\n\nFirst story explained\n{answer.display_text}"
            result.data["speech_text"] = f"{result.data.get('speech_text', result.message)} On the first story, {answer.speech_text}"
            result.data["sources"] = list(result.data.get("sources") or []) + answer.sources
            result.message = result.data["speech_text"]
    return result


def _news_followup(ctx: ExecutionContext, args: dict[str, Any]) -> ActionResult:
    if ctx.news is None:
        return ActionResult(False, "news_followup", error_code="news_unavailable", message="There isn't a current news result to use.")
    operation = args["operation"]
    if operation == "compare" and ctx.tasks is not None:
        task = ctx.tasks.latest({"news"})
        first, second = int(args.get("index") or 0), int(args.get("second_index") or 0)
        if task and 0 <= first < len(task.result_items) and 0 <= second < len(task.result_items):
            a, b = task.result_items[first], task.result_items[second]
            text = (
                f"Report {first + 1}: {a.get('title')} ({a.get('source')}). "
                f"Report {second + 1}: {b.get('title')} ({b.get('source')}). "
                "They use different sources or framing; open either source to inspect its full evidence."
            )
            return ActionResult(True, "news_followup", message=text, data={"information": True})
        return ActionResult(False, "news_followup", message="Those reports are not available in the active news context.")
    if operation == "research" and ctx.research is not None and ctx.news.last_stories:
        index = max(0, min(len(ctx.news.last_stories) - 1, int(args.get("index") or 0)))
        story = ctx.news.last_stories[index]
        from ben_assistant.web_research import ResearchRequest

        answer = ctx.research.research(ResearchRequest(story.title))
        return ActionResult(
            answer.success,
            "news_followup",
            data={
                "information": True,
                "display_text": answer.display_text,
                "speech_text": answer.speech_text,
                "sources": answer.sources,
            },
            error_code=answer.error_code,
            message=answer.speech_text,
        )
    if operation == "open" and ctx.tasks is not None and ctx.browser is not None:
        task = ctx.tasks.latest({"news"})
        index = int(args.get("index") or (task.selected_item if task and task.selected_item is not None else 0))
        if task and 0 <= index < len(task.result_items):
            tab = ctx.browser.open_result_in_new_tab(task.result_items[index], "news_source", task.task_id)
            if tab:
                task.managed_browser_tabs.append(tab.tab_id)
                task.selected_item = index
                ctx.tasks.update(task)
                return ActionResult(True, "news_followup", message="Opened the news source in a new tab.")
        return ActionResult(False, "news_followup", error_code="open_failed", message="I couldn't open that news source.")
    return ctx.news.follow_up(operation, args.get("index"))


def _profile_activate(ctx: ExecutionContext, args: dict[str, Any]) -> ActionResult:
    if ctx.profiles is None:
        return ActionResult(False, "profile_activate", error_code="profiles_unavailable", message="Profiles are unavailable.")
    profile = ctx.profiles.activate(args["profile"])
    return ActionResult(True, "profile_activate", data={"profile": profile.id}, message=f"{profile.display_name} mode activated.")


def _profile_status(ctx: ExecutionContext, _args: dict[str, Any]) -> ActionResult:
    if ctx.profiles is None:
        return ActionResult(False, "profile_status", error_code="profiles_unavailable", message="Profiles are unavailable.")
    profile = ctx.profiles.active()
    return ActionResult(True, "profile_status", data={"profile": profile.id}, message=f"You're using {profile.display_name} mode.")


def _web_search_visible(ctx: ExecutionContext, args: dict[str, Any]) -> bool:
    if not ctx.browser or not ctx.tasks:
        return bool(ctx.research and ctx.research.open_google(args["query"]))
    task = ctx.tasks.create(
        "browser_search",
        args["query"],
        normalized_intent="browser.google_search",
        collected_slots={"query": args["query"]},
    )
    try:
        from ben_assistant.web_research import SearchQuery

        results = ctx.research.provider.search(SearchQuery(args["query"], 5))
        task.result_items = [
            {"title": item.title, "url": item.url, "source": item.source, "snippet": item.snippet}
            for item in results
        ]
        task.source_references = list(task.result_items)
    except Exception:
        task.result_items = []
    tab = ctx.browser.google_search(args["query"], task.task_id)
    if tab:
        task.managed_browser_tabs.append(tab.tab_id)
        ctx.tasks.update(task)
    return bool(tab)


def _web_research(ctx: ExecutionContext, args: dict[str, Any]) -> ActionResult:
    if ctx.research is None:
        return ActionResult(False, "web_research", error_code="research_unavailable", message="Web research is unavailable.")
    from ben_assistant.web_research import ResearchRequest

    answer = ctx.research.research(ResearchRequest(args["question"]))
    if answer.success and ctx.tasks is not None:
        context = ctx.tasks.create(
            "research",
            args["question"],
            normalized_intent="research.answer",
            collected_slots={"question": args["question"]},
            result_items=list(answer.sources),
            source_references=list(answer.sources),
        )
        task_id = context.task_id
    else:
        task_id = ""
    return ActionResult(
        answer.success,
        "web_research",
        data={
            "information": True,
            "display_text": answer.display_text,
            "speech_text": answer.speech_text,
            "sources": answer.sources,
            "task_id": task_id,
        },
        error_code=answer.error_code,
        message=answer.speech_text,
    )


def _web_research_followup(ctx: ExecutionContext, args: dict[str, Any]) -> ActionResult:
    if ctx.research is None:
        return ActionResult(False, "web_research_followup", error_code="research_unavailable", message="Web research is unavailable.")
    if "open" in args["instruction"].lower() and "source" in args["instruction"].lower() and ctx.tasks and ctx.browser:
        task = ctx.tasks.latest({"research"})
        if task and task.source_references:
            index = task.selected_item or 0
            tab = ctx.browser.open_result_in_new_tab(task.source_references[index], "research_source", task.task_id)
            if tab:
                task.managed_browser_tabs.append(tab.tab_id)
                ctx.tasks.update(task)
                return ActionResult(True, "web_research_followup", message="Opened the research source in a new tab.")
    answer = ctx.research.follow_up(args["instruction"])
    return ActionResult(
        answer.success,
        "web_research_followup",
        data={
            "information": True,
            "display_text": answer.display_text,
            "speech_text": answer.speech_text,
            "sources": answer.sources,
        },
        error_code=answer.error_code,
        message=answer.speech_text,
    )


def _browser_list_tabs(ctx: ExecutionContext, _args: dict[str, Any]) -> ActionResult:
    tabs = ctx.browser.list_tabs() if ctx.browser else []
    text = "No BEN-owned tabs are open." if not tabs else "\n".join(
        f"{index}. {tab.purpose}: {tab.current_url}" for index, tab in enumerate(tabs, 1)
    )
    return ActionResult(True, "browser_list_tabs", message=text, data={"information": True, "tabs": [tab.current_url for tab in tabs]})


def _browser_close_active_tab(ctx: ExecutionContext, _args: dict[str, Any]) -> bool:
    task = ctx.tasks.resolve("close the research tab") if ctx.tasks else None
    return bool(task and task.managed_browser_tabs and ctx.browser.close_managed_tab(task.managed_browser_tabs[-1]))


def _browser_open_result(ctx: ExecutionContext, args: dict[str, Any]) -> bool:
    task = ctx.tasks.resolve("open result") if ctx.tasks else None
    index = int(args["index"]) - 1
    if task is not None and task.task_type == "youtube":
        return bool(ctx.youtube.open_result(index + 1))
    if task is None or index < 0 or index >= len(task.result_items):
        return False
    tab = ctx.browser.open_result_in_new_tab(task.result_items[index], "result", task.task_id)
    if tab:
        task.managed_browser_tabs.append(tab.tab_id)
        task.selected_item = index
        ctx.tasks.update(task)
    return bool(tab)


def _browser_focus_search(ctx: ExecutionContext, _args: dict[str, Any]) -> bool:
    task = ctx.tasks.latest({"browser_search"}) if ctx.tasks else None
    return bool(task and task.managed_browser_tabs and ctx.browser.focus_managed_tab(task.managed_browser_tabs[0]))


def _youtube_status(ctx: ExecutionContext, _args: dict[str, Any]) -> ActionResult:
    status = ctx.youtube.status()
    text = "YouTube is active." if status.get("available") else "There isn't an active BEN YouTube tab."
    return ActionResult(bool(status.get("available")), "youtube_status", message=text, data={"information": True, **status})


def _whatsapp_status(ctx: ExecutionContext, _args: dict[str, Any]) -> ActionResult:
    available = bool(ctx.whatsapp.available())
    return ActionResult(True, "whatsapp_status", message=f"WhatsApp Desktop is {'available' if available else 'unavailable'}.", data={"information": True, "available": available})


def _comparison(ctx: ExecutionContext, args: dict[str, Any]) -> ActionResult:
    from ben_assistant.comparison import ComparisonRequest

    result = ctx.comparison.compare(ComparisonRequest(args["subject_a"], args["subject_b"]))
    return ActionResult(True, "comparison", message=result["speech_text"], data={"information": True, **result})


def _files_find(ctx: ExecutionContext, args: dict[str, Any]) -> ActionResult:
    paths = ctx.productivity.find_files(args["query"])
    text = "I couldn't find a matching file." if not paths else "\n".join(str(path) for path in paths)
    return ActionResult(bool(paths), "files_find", message=text, data={"information": True, "paths": [str(path) for path in paths]})


def _files_recent_pdfs(ctx: ExecutionContext, _args: dict[str, Any]) -> ActionResult:
    paths = ctx.productivity.recent_pdfs()
    text = "I couldn't find recent PDFs." if not paths else "\n".join(str(path) for path in paths)
    return ActionResult(bool(paths), "files_recent_pdfs", message=text, data={"information": True, "paths": [str(path) for path in paths]})
