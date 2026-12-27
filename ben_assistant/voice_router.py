from __future__ import annotations

import re
import os
from difflib import SequenceMatcher
from dataclasses import dataclass
from typing import Any

from ben_assistant.agent_executor import execute_agent_plan
from ben_assistant import agent_executor as agent_executor_module
from ben_assistant.agent_router import AgentPlan, high_risk_actions, route_agent_command, validate_agent_plan
from ben_assistant.app_controller import AppController
from ben_assistant.brain import BrainError, generate_reply
from ben_assistant.chrome_controller import ChromeController
from ben_assistant.command_parser import parse_command
from ben_assistant.confirmation import PendingAction, is_cancel, is_confirmation
from ben_assistant.conversational_intents import handle_intent, match_intent
from ben_assistant.memory import LearningMemory
from ben_assistant.pipeline import AssistantPipeline
from ben_assistant.news import parse_news_command
from ben_assistant.profiles import parse_profile_command
from ben_assistant.spotify_controller import SpotifyController
from ben_assistant.system_status import (
    battery_charge_response,
    date_response,
    lock_computer,
    mute_system_volume,
    set_system_volume,
    sleep_computer,
    time_response,
    unmute_system_volume,
)
from ben_assistant.speech_resolution import (
    SpeechIntentResolver,
    TranscriptResolution,
    canonicalize_known_entities,
)


EXIT_COMMANDS = {
    "stop listening",
    "exit",
    "exit ben",
    "shutdown",
    "shutdown ben",
    "quit",
}

YES_WORDS = {"yes", "yeah", "yep", "correct", "do it", "play it"}
LISTENING_CHECKS = {
    "are you listening",
    "you listening",
    "can you hear me",
    "are you there",
    "are listening",
    "are you listen",
    "you hear me",
    "hear me",
    "do you listen",
    "do u listen",
    "can you listen",
    "listen to me",
    "you there",
}

GENERIC_FAILURE = "I couldn't complete that."
CHROME_FAILURE = "Chrome didn't respond."
SPOTIFY_PLAY_FAILURE = "Spotify is open, but I couldn't start the song."
SYSTEM_INFO_ACTIONS = {
    "battery_status",
    "time_status",
    "date_status",
    "set_system_volume",
    "mute_system_volume",
    "unmute_system_volume",
}
ASSISTANT_SELF_ACTIONS = {"capabilities", "repeat_last_response", "cancel_pending", "remember_preference"}
CONFIRMATION_ACTIONS = {"lock_computer", "sleep_computer", "close_app"}
APP_ACTIONS = {"open_app"}
CLARIFY_COMMANDS = [
    "play mobsta",
    "open spotify",
    "open chrome",
    "search chrome",
    "pause",
    "resume",
    "next song",
    "previous song",
    "what time is it",
    "what is the battery percentage",
]
_RESOLVER: SpeechIntentResolver | None = None


@dataclass(frozen=True)
class VoiceIntent:
    raw_text: str
    normalized_text: str
    action: str
    target: Any = None
    interpreted_text: str = ""
    confidence: float = 1.0
    resolution: TranscriptResolution | None = None

    @property
    def is_exit(self) -> bool:
        return self.normalized_text in EXIT_COMMANDS


def normalize_voice_transcript(text: str, wake_word: str | None = "ben") -> str:
    command = (text or "").lower().strip()
    command = _remove_false_starts(command)
    command = _normalize_phonetic_homophones(command)
    command = _remove_spoken_stutters(command)
    command = re.sub(r"[^\w\s%]", " ", command)
    command = re.sub(r"\s+", " ", command).strip()

    # Whisper sometimes hears the configured wake word "Ben" as "men" or
    # "Benario" (for example, "Ben, are you listening?").
    # Keep this correction narrow: it is valid only as a leading wake word,
    # not as a general transcript substitution.
    wake_word_aliases = ["men", "benario"] if str(wake_word or "").casefold() == "ben" else []
    words_to_trim = [wake_word or "", "ben", "buddy", *wake_word_aliases]
    for word in dict.fromkeys(word for word in words_to_trim if word):
        command = re.sub(rf"^\b{re.escape(word.lower())}\b\s*", "", command).strip()

    replacements = [
        (r"^(hey|ok|okay)\s+", ""),
        (r"^but\s+", ""),
        (r"^(?:i said|i asked|listen)\s+", ""),
        (r"\bwhat\s+s\s+app\b", "whatsapp"),
        (r"\bwhat\s+sap\b", "whatsapp"),
        (r"\bwhats\s+up\b", "whatsapp"),
        (r"\bwwhatsapp\b", "whatsapp"),
        (r"\bww+\s*whatsapp\b", "whatsapp"),
        (r"\bplease\b", ""),
        (r"^(can you|could you|would you)\s+", ""),
        (r"^(will you|can u)\s+", ""),
        (r"^type and send\s+", "message me "),
        (r"^send\s+myself\s+", "message myself "),
        (r"^message\s+me\s+(.+?)\s+to\s+myself$", r"message \1 to myself"),
        (r"^play the song\s+", "play "),
        (r"^play song\s+", "play "),
        (r"^continue music$", "resume"),
        (r"^continue spotify$", "resume"),
        (r"^go back$", "previous song"),
        (r"^skip this song$", "next song"),
        (r"^turn on shuffle$", "shuffle"),
        (r"^turn off shuffle$", "shuffle off"),
        (r"^turn on repeat$", "repeat"),
        (r"^turn off repeat$", "repeat off"),
        (r"^what time it is$", "what time is it"),
        (r"^(?:who|you|to) opens spotify$", "open spotify"),
    ]
    for pattern, replacement in replacements:
        command = re.sub(pattern, replacement, command).strip()

    command = re.sub(r"\s+", " ", command).strip()
    command = _collapse_repeated_command_words(command)
    command = _extract_embedded_play_command(command)
    command = _normalize_confirmation(command)
    command = _remove_spotify_suffix(command)
    return command


def detect_voice_intent(text: str, wake_word: str | None = "ben") -> VoiceIntent:
    normalized = normalize_voice_transcript(text, wake_word=wake_word)
    resolution = _speech_resolver().resolve(text, normalized_hint=normalized)
    interpreted = resolution.interpreted_transcript or normalized
    selected_action = resolution.selected.action if resolution.selected else "unknown"
    target = _target_from_resolution(resolution)
    if normalized in EXIT_COMMANDS or selected_action == "voice.exit":
        return VoiceIntent(text, normalized, "voice.exit", None, interpreted, resolution.confidence, resolution)
    if _is_listening_check(normalized):
        return VoiceIntent(text, normalized, "voice.listening_check", None, interpreted, resolution.confidence, resolution)
    if selected_action != "unknown":
        action = selected_action
    else:
        parsed = parse_command(interpreted)
        action = str(parsed["action"])
        target = parsed.get("target")
    if action.startswith("chrome_"):
        return VoiceIntent(text, normalized, f"chrome.{action}", target, interpreted, resolution.confidence, resolution)
    return VoiceIntent(
        text,
        normalized,
        f"spotify.{action}" if action != "unknown" else "unknown",
        target,
        interpreted,
        resolution.confidence,
        resolution,
    )


def process_voice_text(
    text: str,
    controller: SpotifyController,
    memory: LearningMemory,
    logger,
    wake_word: str | None = "ben",
    chrome_controller: ChromeController | None = None,
    app_controller: AppController | None = None,
    brain_backend: str = "none",
    brain_model: str | None = None,
    pipeline: AssistantPipeline | None = None,
) -> tuple[str, bool]:
    intent = detect_voice_intent(text, wake_word=wake_word)
    logger.info("Voice transcript: %s", intent.raw_text)
    logger.info("Normalized command: %s", intent.normalized_text)
    logger.info("Interpreted command: %s", intent.interpreted_text)
    logger.info("Detected intent: %s", intent.action)
    logger.info("Intent confidence: %.3f", intent.confidence)
    logger.info("Extracted song query: %s", intent.target or "")
    if intent.resolution:
        memory.remember(
            "last_transcript_resolution",
            {
                "raw_transcript": intent.raw_text,
                "normalized_transcript": intent.normalized_text,
                "interpreted_transcript": intent.interpreted_text,
                "selected_intent": intent.resolution.selected.canonical if intent.resolution.selected else "",
                "selected_action": intent.resolution.selected.action if intent.resolution.selected else "unknown",
                "confidence": intent.confidence,
                "correction_reason": intent.resolution.correction_reason,
            },
        )

    pending_play_query = memory.recall("pending_voice_play_query")
    pending_action = memory.recall("pending_confirmation")
    pending_agent_plan = memory.recall("pending_agent_plan")
    clarify_pending = memory.recall("clarify_pending")
    pending_workflow = memory.recall("pending_workflow_confirmation")
    if is_cancel(intent.normalized_text):
        memory.remember("pending_voice_play_query", "")
        memory.remember("pending_confirmation", None)
        memory.remember("pending_agent_plan", None)
        memory.remember("clarify_pending", None)
        memory.remember("pending_workflow_confirmation", None)
        response = "Cancelled. Standing by."
        memory.remember("last_spoken_response", response)
        logger.info("Spoken response: %s", response)
        return response, False
    if pending_workflow:
        active_pipeline = pipeline or _build_voice_pipeline(
            controller, memory, logger, chrome_controller, app_controller, brain_backend, brain_model
        )
        outcome = active_pipeline.process(
            intent.raw_text,
            normalized_text=intent.interpreted_text or intent.normalized_text,
            channel="voice",
            allow_pending_confirmation=True,
        )
        if outcome.text:
            memory.remember("last_spoken_response", outcome.text)
        return outcome.text, False
    if pending_agent_plan and is_confirmation(intent.normalized_text):
        memory.remember("pending_agent_plan", None)
        memory.remember("pending_confirmation", None)
        response = _run_agent_plan(
            pending_agent_plan,
            controller,
            chrome_controller or ChromeController(logger=logger),
            app_controller or AppController(logger=logger),
            memory,
            logger,
        )
        if response:
            memory.remember("last_spoken_response", response)
        logger.info("Spoken response: %s", response)
        return response, False
    if clarify_pending and is_confirmation(intent.normalized_text):
        memory.remember("clarify_pending", None)
        candidate = str((clarify_pending or {}).get("primary") or "")
        if candidate:
            return process_voice_text(
                candidate,
                controller=controller,
                memory=memory,
                logger=logger,
                wake_word=wake_word,
                chrome_controller=chrome_controller,
                app_controller=app_controller,
                brain_backend=brain_backend,
                brain_model=brain_model,
                pipeline=pipeline,
            )
    if pending_action and is_confirmation(intent.normalized_text):
        memory.remember("pending_confirmation", None)
        response = _run_confirmed_action(pending_action, app_controller or AppController(logger=logger), logger)
        if response:
            memory.remember("last_spoken_response", response)
        logger.info("Spoken response: %s", response)
        return response, False
    if intent.normalized_text in YES_WORDS and pending_play_query:
        memory.remember("pending_voice_play_query", "")
        logger.info("Detected intent: spotify.play")
        logger.info("Extracted song query: %s", pending_play_query)
        response = _run_spotify_voice_action(controller, "play", pending_play_query, f"play {pending_play_query}", logger)
        memory.remember("last_voice_command", f"play {pending_play_query}")
        logger.info("Result: command sent to Spotify")
        logger.info("Spoken response: %s", response)
        return response, False

    if intent.is_exit:
        response = "Voice mode stopped."
        logger.info("Spoken response: %s", response)
        return response, True

    if intent.action == "voice.listening_check":
        response = _listening_response(intent.normalized_text)
        memory.remember("last_spoken_response", response)
        logger.info("Routed handler: listening_check")
        logger.info("Spoken response: %s", response)
        return response, False

    if intent.action == "unknown" or not intent.normalized_text:
        maybe_song = _maybe_song_query(intent.normalized_text)
        if maybe_song and memory.recall("last_voice_intent") in {"spotify.open_spotify", "open_spotify"}:
            memory.remember("pending_voice_play_query", maybe_song)
            response = f"Did you mean play {maybe_song}?"
            memory.remember("last_spoken_response", response)
            logger.info("Routed handler: clarification")
            logger.info("Result: waiting for confirmation")
            logger.info("Spoken response: %s", response)
            return response, False
        clarification = _build_clarification(intent.normalized_text)
        if clarification:
            memory.remember("clarify_pending", clarification)
            response = (
                "Didn't catch that clearly - did you mean "
                f"'{clarification['primary']}' or '{clarification['secondary']}'?"
            )
            memory.remember("last_spoken_response", response)
            logger.info("Routed handler: clarify")
            logger.info("Spoken response: %s", response)
            return response, False
        if parse_news_command(intent.normalized_text) or parse_profile_command(intent.normalized_text):
            active_pipeline = pipeline or _build_voice_pipeline(
                controller, memory, logger, chrome_controller, app_controller, brain_backend, brain_model
            )
            outcome = active_pipeline.process(
                intent.raw_text,
                normalized_text=intent.normalized_text,
                channel="voice",
                allow_pending_confirmation=True,
            )
            if outcome.text:
                memory.remember("last_spoken_response", outcome.text)
            return outcome.text, False
        conversational_intent, payload = match_intent(intent.normalized_text or intent.raw_text)
        if conversational_intent:
            response = handle_intent(conversational_intent, payload, memory=memory)
            memory.remember("last_voice_command", intent.normalized_text)
            memory.remember("last_voice_intent", f"conversation.{conversational_intent}")
            memory.remember("last_spoken_response", response)
            logger.info("Routed handler: conversational.%s", conversational_intent)
            logger.info("Spoken response: %s", response)
            return response, False
        active_pipeline = pipeline or _build_voice_pipeline(
            controller, memory, logger, chrome_controller, app_controller, brain_backend, brain_model
        )
        outcome = active_pipeline.process(
            intent.raw_text,
            normalized_text=intent.interpreted_text or intent.normalized_text or intent.raw_text,
            channel="voice",
            allow_pending_confirmation=True,
        )
        return outcome.text, False

    # A clear, newly recognized command supersedes an older fuzzy clarification.
    if clarify_pending:
        memory.remember("clarify_pending", None)
    action = intent.action.removeprefix("spotify.")
    if action == "search" and memory.recall("last_voice_app") == "youtube":
        query = str(intent.target or _strip_search_words(intent.normalized_text)).strip()
        active_pipeline = pipeline or _build_voice_pipeline(
            controller, memory, logger, chrome_controller, app_controller, brain_backend, brain_model
        )
        outcome = active_pipeline.process(
            intent.raw_text,
            normalized_text=f"search youtube for {query}",
            channel="voice",
            allow_pending_confirmation=True,
        )
        memory.remember("last_voice_command", intent.normalized_text)
        memory.remember("last_voice_intent", outcome.action)
        memory.remember("last_voice_app", "youtube")
        logger.info("Voice pipeline action: %s", outcome.action)
        logger.info("Spoken response: %s", outcome.text)
        return outcome.text, False
    if action == "search" and memory.recall("last_voice_app") == "chrome":
        chrome = chrome_controller or ChromeController(logger=logger)
        query = str(intent.target or _strip_search_words(intent.normalized_text)).strip()
        logger.info("Routed handler: ChromeController.chrome_search")
        response = _run_chrome_voice_action(chrome, "chrome_search", query, query, logger)
        memory.remember("last_voice_command", intent.normalized_text)
        memory.remember("last_voice_intent", "chrome.chrome_search")
        memory.remember("last_voice_app", "chrome")
        logger.info("Result: command sent to Chrome")
        logger.info("Spoken response: %s", response)
        return response, False
    active_pipeline = pipeline or _build_voice_pipeline(
        controller, memory, logger, chrome_controller, app_controller, brain_backend, brain_model
    )
    outcome = active_pipeline.process(
        intent.raw_text,
        normalized_text=intent.interpreted_text or intent.normalized_text,
        channel="voice",
        allow_pending_confirmation=True,
    )
    response = outcome.text
    memory.remember("last_voice_command", intent.normalized_text)
    memory.remember("last_voice_intent", outcome.action)
    memory.remember("last_voice_app", _voice_app_for_action(outcome.action))
    if action != "play":
        memory.remember("pending_voice_play_query", "")
    logger.info("Voice pipeline action: %s", outcome.action)
    logger.info("Spoken response: %s", response)
    return response, False


def _build_voice_pipeline(
    controller: SpotifyController,
    memory: LearningMemory,
    logger,
    chrome_controller: ChromeController | None,
    app_controller: AppController | None,
    brain_backend: str,
    brain_model: str | None,
) -> AssistantPipeline:
    return AssistantPipeline(
        parser=parse_command,
        spotify=controller,
        chrome=chrome_controller or ChromeController(logger=logger),
        app=app_controller or AppController(logger=logger),
        memory=memory,
        system_operations={
            "battery": battery_charge_response,
            "time": time_response,
            "date": date_response,
            "lock": agent_executor_module.lock_computer,
            "sleep": agent_executor_module.sleep_computer,
            "mute": mute_system_volume,
            "unmute": unmute_system_volume,
            "set_volume": set_system_volume,
        },
        conversational_matcher=match_intent,
        conversational_handler=handle_intent,
        agent_router=route_agent_command,
        agent_executor=execute_agent_plan,
        brain=generate_reply,
        brain_backend=brain_backend,
        brain_model=brain_model,
        logger=logger,
        default_response_style=os.getenv("BEN_RESPONSE_STYLE"),
    )


def _run_chrome_voice_action(
    chrome_controller: ChromeController,
    action: str,
    target: Any,
    text: str,
    logger,
) -> str:
    logger.info("Parsed Chrome action: %s target=%s", action, target)
    if action == "chrome_open":
        return _speak_only_on_failure(chrome_controller.open_chrome(), CHROME_FAILURE)
    if action == "chrome_close":
        return _speak_only_on_failure(chrome_controller.close_chrome(), CHROME_FAILURE)
    if action == "chrome_search":
        query = str(target or text).strip()
        return _speak_only_on_failure(chrome_controller.search(query), CHROME_FAILURE)
    if action == "chrome_maximize":
        return _speak_only_on_failure(chrome_controller.maximize(), CHROME_FAILURE)
    if action == "chrome_minimize":
        return _speak_only_on_failure(chrome_controller.minimize(), CHROME_FAILURE)
    if action == "chrome_open_whatsapp":
        return _speak_only_on_failure(chrome_controller.open_whatsapp(), "I couldn't open WhatsApp.")
    if action == "chrome_close_whatsapp":
        return _speak_only_on_failure(chrome_controller.close_whatsapp(), "I couldn't close WhatsApp.")
    if action == "chrome_whatsapp_message_self":
        return _speak_only_on_failure(
            chrome_controller.message_self(str(target or "")),
            "I couldn't send that WhatsApp message.",
        )
    return GENERIC_FAILURE


def _run_spotify_voice_action(
    controller: SpotifyController,
    action: str,
    target: Any,
    text: str,
    logger,
) -> str:
    logger.info("Parsed action: %s target=%s", action, target)
    if action == "open_spotify":
        return _speak_only_on_failure(controller.open_spotify())
    if action == "close_spotify":
        return _speak_only_on_failure(controller.close_spotify())
    if action == "spotify_maximize":
        return _speak_only_on_failure(controller.maximize())
    if action == "spotify_minimize":
        return _speak_only_on_failure(controller.minimize())
    if action == "battery_status":
        return battery_charge_response()
    if action == "search_and_play":
        result = controller.search_and_play(str(target or text))
        if result.startswith("I sent the play command"):
            return ""
        return SPOTIFY_PLAY_FAILURE
    if action == "play":
        if str(target or "").strip().lower() in {"play", "spotify", "music", "song"}:
            target = None
        if target:
            result = controller.play_song(str(target))
            if result.startswith("I sent the play command"):
                return ""
            return SPOTIFY_PLAY_FAILURE
        return _speak_only_on_failure(controller.play_pause())
    if action == "resume":
        return _speak_only_on_failure(controller.play_pause())
    if action == "pause":
        return _speak_only_on_failure(controller.play_pause())
    if action == "next":
        return _speak_only_on_failure(controller.next_track())
    if action == "previous":
        return _speak_only_on_failure(controller.previous_track())
    if action == "increase_volume":
        return _speak_only_on_failure(controller.increase_volume())
    if action == "decrease_volume":
        return _speak_only_on_failure(controller.decrease_volume())
    if action == "mute":
        return _speak_only_on_failure(controller.mute())
    if action == "unmute":
        return _speak_only_on_failure(controller.unmute())
    if action == "shuffle_on":
        return _speak_only_on_failure(controller.shuffle_on())
    if action == "shuffle_off":
        return _speak_only_on_failure(controller.shuffle_off())
    if action == "repeat_on":
        return _speak_only_on_failure(controller.repeat_on())
    if action == "repeat_off":
        return _speak_only_on_failure(controller.repeat_off())
    if action == "repeat_track":
        return _speak_only_on_failure(controller.repeat_track())
    if action == "repeat_playlist":
        return _speak_only_on_failure(controller.repeat_playlist())
    if action == "set_volume":
        return _speak_only_on_failure(controller.set_volume(int(target or 0)))
    if action == "like_song":
        return _speak_only_on_failure(controller.like_current_song())
    if action == "unlike_song":
        return _speak_only_on_failure(controller.unlike_current_song())
    if action == "play_liked_songs":
        return _speak_only_on_failure(controller.play_liked_songs())
    if action == "play_playlist":
        return _speak_only_on_failure(controller.play_playlist(str(target or text)))
    if action == "search":
        return _speak_only_on_failure(controller.search(text))
    if action == "current_song":
        return controller.current_song()
    if action == "spotify_status":
        state = controller.spotify_state()
        return f"Spotify is {state.replace('_', ' ')}."
    if action == "play_top_result":
        return _speak_only_on_failure("attempted" in controller.play_top_result().lower(), SPOTIFY_PLAY_FAILURE)
    return GENERIC_FAILURE


def _run_system_info_action(action: str, target: Any) -> str:
    if action == "battery_status":
        return battery_charge_response()
    if action == "time_status":
        return time_response()
    if action == "date_status":
        return date_response()
    if action == "mute_system_volume":
        return _speak_only_on_failure(mute_system_volume())
    if action == "unmute_system_volume":
        return _speak_only_on_failure(unmute_system_volume())
    if action == "set_system_volume":
        return _speak_only_on_failure(set_system_volume(int(target or 0)))
    return GENERIC_FAILURE


def _run_assistant_self_action(action: str, memory: LearningMemory, target: Any = None) -> str:
    if action == "capabilities":
        return (
            "Spotify for music, Chrome and WhatsApp for browsing and messages, "
            "system controls for time, battery, volume, lock and sleep, plus app launch and close."
        )
    if action == "repeat_last_response":
        return str(memory.recall("last_spoken_response") or "Nothing to repeat.")
    if action == "cancel_pending":
        memory.remember("pending_voice_play_query", "")
        memory.remember("pending_confirmation", None)
        return "Cancelled."
    if action == "remember_preference":
        if isinstance(target, dict) and target.get("key"):
            memory.remember_preference(str(target["key"]), target.get("value"))
            return ""
        return GENERIC_FAILURE
    return GENERIC_FAILURE


def _run_app_action(app_controller: AppController, action: str, target: Any) -> str:
    if action == "open_app":
        return _speak_only_on_failure(app_controller.open_app(str(target or "")), "I couldn't find that application.")
    return GENERIC_FAILURE


def _run_confirmed_action(pending_action: dict[str, Any] | PendingAction, app_controller: AppController, logger) -> str:
    if isinstance(pending_action, PendingAction):
        action = pending_action.action
        target = pending_action.target
    else:
        action = str(pending_action.get("action") or "")
        target = pending_action.get("target")
    if action == "lock_computer":
        return _speak_only_on_failure(lock_computer())
    if action == "sleep_computer":
        return _speak_only_on_failure(sleep_computer())
    if action == "close_app":
        return _speak_only_on_failure(app_controller.close_app(str(target or "")), "I couldn't find that application.")
    if logger:
        logger.info("Unknown confirmed action: %s", action)
    return GENERIC_FAILURE


def _run_agent_plan(
    pending_plan: dict[str, Any] | AgentPlan,
    controller: SpotifyController,
    chrome_controller: ChromeController,
    app_controller: AppController,
    memory: LearningMemory,
    logger,
) -> str:
    try:
        plan = pending_plan if isinstance(pending_plan, AgentPlan) else validate_agent_plan(pending_plan)
    except Exception as exc:
        if logger:
            logger.info("Pending agent plan was invalid: %s", exc)
        return GENERIC_FAILURE
    return execute_agent_plan(
        plan,
        spotify=controller,
        chrome=chrome_controller,
        app=app_controller,
        memory=memory,
        logger=logger,
    )


def _agent_confirmation_prompt(action) -> str:
    if action.module == "system" and action.action == "lock_pc":
        return "Locking the system - say 'cancel' if that's wrong."
    if action.module == "system" and action.action == "sleep_pc":
        return "Putting the machine to sleep. Last chance to cancel."
    if action.module == "app" and action.action == "close_app":
        target = action.parameters.get("name") or action.parameters.get("app") or action.parameters.get("target")
        return f"Closing {target}. Confirm?"
    return "Confirm this automation?"


def _confirmation_prompt(action: str, target: Any) -> str:
    if action == "lock_computer":
        return "Locking the system - say 'cancel' if that's wrong."
    if action == "sleep_computer":
        return "Putting the machine to sleep. Last chance to cancel."
    if action == "close_app":
        return f"Closing {target}. Confirm?"
    return "Confirm?"


def _remove_spotify_suffix(command: str) -> str:
    if command.startswith(("play ", "search ", "find ")):
        command = re.sub(r"\s+on spotify$", "", command).strip()
        command = re.sub(r"\s+in spotify$", "", command).strip()
    return command


def _remove_false_starts(command: str) -> str:
    command = re.sub(r"\b(?:actually|no|wait|hold on|scratch that|never mind|nevermind)[,\s]+", " ", command)
    markers = [
        "actually no wait",
        "actually wait",
        "no wait",
        "wait actually",
        "scratch that",
    ]
    lowered = command.lower()
    best_index = -1
    best_marker = ""
    for marker in markers:
        index = lowered.rfind(marker)
        if index > best_index:
            best_index = index
            best_marker = marker
    if best_index >= 0:
        return command[best_index + len(best_marker) :].strip(" ,.")
    return command


def _normalize_phonetic_homophones(command: str) -> str:
    replacements = [
        (r"\bwhat\s*'\s*s\s+app\b", "whatsapp"),
        (r"\bwhat\s+s\s+app\b", "whatsapp"),
        (r"\bwhat\s+sap\b", "whatsapp"),
        (r"\bwhats\s+app\b", "whatsapp"),
        (r"\bsee\s+drive\b", "c drive"),
        (r"\bsea\s+drive\b", "c drive"),
        (r"\bcee\s+drive\b", "c drive"),
        (r"\b(?:continue|resume|open|show|cancel|pause)\s+the\s+cooking\b", lambda match: match.group(0).replace("cooking", "booking")),
        (r"\bbecome\s+(?:a\s+)?movie\s+tickets?\b", "book movie tickets"),
    ]
    for pattern, replacement in replacements:
        command = re.sub(pattern, replacement, command, flags=re.IGNORECASE)
    return canonicalize_known_entities(command).lower()


def _remove_spoken_stutters(command: str) -> str:
    command = re.sub(r"\b(?:[a-z]\s*-\s*)+([a-z]{2,})\b", r"\1", command, flags=re.IGNORECASE)
    command = re.sub(r"\b([a-z])(?:\s*-\s*\1)+\s*-\s*([a-z]+)\b", r"\1\2", command, flags=re.IGNORECASE)
    command = re.sub(r"\b([a-z])\s+\1\s+([a-z]+)\b", r"\1\2", command, flags=re.IGNORECASE)
    return command


def _collapse_repeated_command_words(command: str) -> str:
    command = re.sub(r"\b(play|open|close|search|find|pause|resume|next|previous|stop)\s+\1\b", r"\1", command)
    words = command.split()
    collapsed = []
    for word in words:
        if collapsed and word == collapsed[-1] and word in {"play", "open", "close", "search", "find"}:
            continue
        collapsed.append(word)
    return " ".join(collapsed)


def _is_listening_check(command: str) -> bool:
    if command in LISTENING_CHECKS:
        return True
    return bool(
        re.search(r"\b(are|r|do|can)\s+(you\s+)?listen(?:ing)?\b", command)
        or re.search(r"\b((can\s+you|do\s+you)\s+)?hear\s+me\b", command)
        or re.search(r"\bare\s+you\s+there\b", command)
    )


def _listening_response(command: str) -> str:
    if re.search(r"\bhear\s+me\b", command):
        return "Yes, I can hear you."
    if re.search(r"\bare\s+you\s+there\b", command):
        return "I'm here."
    return "Yes, I'm listening."


def _speak_only_on_failure(success: bool, failure_message: str = GENERIC_FAILURE) -> str:
    return "" if success else failure_message


def _extract_embedded_play_command(command: str) -> str:
    matches = list(re.finditer(r"\bplay\s+(.+?)(?=\s+\bplay\b|$)", command))
    if matches:
        query = matches[-1].group(1).strip()
        query = re.sub(r"^(the\s+)?song\s+", "", query).strip()
        query = re.sub(r"^spotify\s+(?:and\s+|then\s+)?", "", query).strip()
        return f"play {query}" if query else "play"
    match = re.search(r"\bopen\s+spotify\s+(?:and\s+|then\s+)?play\s+(.+)$", command)
    if match:
        return f"play {match.group(1).strip()}"
    return command


def _normalize_confirmation(command: str) -> str:
    if command in {
        "that s the song",
        "thats the song",
        "that is the song",
        "this is the song",
        "yes you can open",
        "yes open it",
        "yes you can",
        "go ahead",
    }:
        return "yes"
    return command


def _maybe_song_query(command: str) -> str:
    command = command.strip()
    if not command:
        return ""
    if len(command.split()) > 6:
        return ""
    blocked = {
        "thank you",
        "thanks",
        "hello",
        "hi",
        "okay",
        "ok",
        "bye",
        "goodbye",
    }
    if command in blocked:
        return ""
    return command


def _strip_search_words(command: str) -> str:
    return re.sub(r"^(search|find)\s+(for\s+)?", "", command).strip()


def _voice_app_for_action(action: str) -> str:
    normalized = str(action or "")
    if normalized.startswith("youtube_"):
        return "youtube"
    if normalized.startswith("whatsapp_") or normalized.startswith("chrome_whatsapp"):
        return "whatsapp"
    if normalized.startswith("booking_"):
        return "booking"
    if normalized.startswith(("chrome_", "browser_", "web_")):
        return "chrome"
    if normalized in APP_ACTIONS:
        return "system"
    if normalized == "unknown":
        return ""
    return "spotify"


def _speech_resolver() -> SpeechIntentResolver:
    global _RESOLVER
    if _RESOLVER is None:
        _RESOLVER = SpeechIntentResolver()
    return _RESOLVER


def _target_from_resolution(resolution: TranscriptResolution) -> Any:
    if not resolution.selected:
        return None
    arguments = resolution.selected.arguments
    for key in ("query", "name", "text", "message", "level", "target"):
        if key in arguments:
            return arguments[key]
    return None


def _build_clarification(command: str) -> dict[str, str] | None:
    clean = str(command or "").strip().lower()
    if len(clean) < 4:
        return None
    ranked = sorted(
        ((SequenceMatcher(None, clean, candidate).ratio(), candidate) for candidate in CLARIFY_COMMANDS),
        reverse=True,
    )
    if len(ranked) < 2 or ranked[0][0] < 0.72:
        return None
    primary = ranked[0][1]
    secondary = ranked[1][1]
    if primary.startswith("play "):
        secondary = "open spotify"
    return {"primary": primary, "secondary": secondary}


def _generate_voice_reply(
    text: str,
    memory: LearningMemory,
    brain_backend: str = "none",
    brain_model: str | None = None,
    logger=None,
) -> str:
    try:
        reply = generate_reply(
            text,
            backend=brain_backend,
            model=brain_model,
            context=memory.recall("conversation_context", []),
            preferences=memory.preferences(),
        )
    except TypeError:
        reply = generate_reply(text, backend=brain_backend, model=brain_model)
    except BrainError as exc:
        if logger:
            logger.info("Voice brain backend failed: %s", exc)
        reply = None
    if reply:
        memory.append_exchange(text, reply)
        return reply
    return "I need a brain backend for that."
