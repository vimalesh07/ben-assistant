from __future__ import annotations

import argparse
import atexit
import json
import os
import re
import sys
import time
from pathlib import Path

from ben_assistant.agent_executor import execute_agent_plan
from ben_assistant.agent_router import route_agent_command
from ben_assistant.app_controller import AppController
from ben_assistant.brain import BrainError, generate_reply
from ben_assistant.chrome_controller import ChromeController
from ben_assistant.command_parser import parse_command
from ben_assistant.config import BenConfig
from ben_assistant.conversational_intents import handle_intent, match_intent
from ben_assistant.interactive import InteractiveSession
from ben_assistant.logger import get_logger
from ben_assistant.memory import LearningMemory
from ben_assistant.pipeline import AssistantPipeline, PipelineResponse
from ben_assistant.news import NewsService, RssNewsProvider
from ben_assistant.response import ResponseType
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


def _configure_console_encoding(streams=None) -> None:
    """Keep Unicode research summaries from terminating a Windows voice session.

    Some Windows consoles still use cp1252.  Source text may contain characters
    such as non-breaking hyphens, which must never prevent the subsequent TTS
    response from being queued.
    """
    for stream in streams or (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(errors="replace")
        except (OSError, ValueError):
            # Keep command execution usable for redirected or closed streams.
            continue


STARTUP_GREETING = "Ben online. Systems are ready. Tell me what you need."


def _run_action(
    controller: SpotifyController,
    action: str,
    target: object,
    original_text: str,
    logger,
    chrome_controller: ChromeController | None = None,
    app_controller: AppController | None = None,
) -> str:
    logger.info("Parsed action: %s target=%s", action, target)
    logger.info("Parsed intent: %s", action)
    logger.info("Target: %s", target)
    if action == "listening_status":
        return "Yes, I'm listening."
    if action == "chrome_open":
        chrome = chrome_controller or ChromeController(logger=logger)
        return "Opening Chrome." if chrome.open_chrome() else "I couldn't open Chrome."
    if action == "chrome_close":
        chrome = chrome_controller or ChromeController(logger=logger)
        return "Closed Chrome." if chrome.close_chrome() else "Chrome didn't respond."
    if action == "chrome_search":
        chrome = chrome_controller or ChromeController(logger=logger)
        query = str(target or original_text)
        return f"Searching Chrome for {query}." if chrome.search(query) else "I couldn't search Chrome."
    if action == "chrome_maximize":
        chrome = chrome_controller or ChromeController(logger=logger)
        return "Maximized Chrome." if chrome.maximize() else "I couldn't maximize Chrome."
    if action == "chrome_minimize":
        chrome = chrome_controller or ChromeController(logger=logger)
        return "Minimized Chrome." if chrome.minimize() else "I couldn't minimize Chrome."
    if action == "chrome_open_whatsapp":
        chrome = chrome_controller or ChromeController(logger=logger)
        return "Opening WhatsApp." if chrome.open_whatsapp() else "I couldn't open WhatsApp."
    if action == "chrome_close_whatsapp":
        chrome = chrome_controller or ChromeController(logger=logger)
        return "Closed WhatsApp." if chrome.close_whatsapp() else "I couldn't close WhatsApp."
    if action == "chrome_whatsapp_message_self":
        chrome = chrome_controller or ChromeController(logger=logger)
        return "Message sent." if chrome.message_self(str(target or "")) else "I couldn't send that WhatsApp message."
    if action == "open_spotify":
        success = controller.open_spotify()
        return _format_result(success, original_text, "open Spotify")
    if action == "close_spotify":
        success = controller.close_spotify()
        return "Closed Spotify." if success else "I couldn't close Spotify."
    if action == "spotify_maximize":
        success = controller.maximize()
        return "Maximized Spotify." if success else "I couldn't maximize Spotify."
    if action == "spotify_minimize":
        success = controller.minimize()
        return "Minimized Spotify." if success else "I couldn't minimize Spotify."
    if action == "spotify_status":
        return _format_status(controller.spotify_status())
    if action == "battery_status":
        return battery_charge_response()
    if action == "time_status":
        return time_response()
    if action == "date_status":
        return date_response()
    if action == "capabilities":
        return (
            "Spotify for music, Chrome and WhatsApp for browsing and messages, "
            "system controls for time, battery, volume, lock and sleep, plus app launch and close."
        )
    if action == "repeat_last_response":
        return "Repeat is available in voice mode after Ben has spoken."
    if action == "cancel_pending":
        return "Cancelled."
    if action == "remember_preference":
        if isinstance(target, dict) and target.get("key"):
            # Text mode keeps this visible for debugging; voice mode remains silent on success.
            return "Remembered."
        return "I couldn't complete that."
    if action == "open_app":
        app = app_controller or AppController(logger=logger)
        return "Opened application." if app.open_app(str(target or "")) else "I couldn't find that application."
    if action == "close_app":
        app = app_controller or AppController(logger=logger)
        return "Closed application." if app.close_app(str(target or "")) else "I couldn't find that application."
    if action == "lock_computer":
        return "Locked computer." if lock_computer() else "I couldn't complete that."
    if action == "sleep_computer":
        return "Sleeping computer." if sleep_computer() else "I couldn't complete that."
    if action == "mute_system_volume":
        return "Muted system volume." if mute_system_volume() else "I couldn't complete that."
    if action == "unmute_system_volume":
        return "Unmuted system volume." if unmute_system_volume() else "I couldn't complete that."
    if action == "set_system_volume":
        return "Set system volume." if set_system_volume(int(target or 0)) else "I couldn't complete that."
    if action == "play_top_result":
        return controller.play_top_result()
    if action == "search_and_play":
        return controller.search_and_play(str(target or original_text))
    if action == "play":
        if target:
            return controller.play_song(str(target))
        success = controller.play_pause()
        return "I sent the play command to Spotify." if success else _format_result(False, original_text, "play")
    if action == "resume":
        success = controller.play_pause()
        return "I sent the play command to Spotify." if success else _format_result(False, original_text, "resume")
    if action == "pause":
        success = controller.play_pause()
        return "I attempted to pause Spotify." if success else _format_result(False, original_text, "pause")
    if action == "next":
        success = controller.next_track()
        return "I sent the next-track command to Spotify." if success else _format_result(False, original_text, "next")
    if action == "previous":
        success = controller.previous_track()
        return "I sent the previous-track command to Spotify." if success else _format_result(False, original_text, "previous")
    if action == "shuffle_on":
        success = controller.shuffle_on()
        return "I sent the shuffle command to Spotify." if success else _format_result(False, original_text, "shuffle")
    if action == "shuffle_off":
        success = controller.shuffle_off()
        return "I sent the shuffle command to Spotify." if success else _format_result(False, original_text, "shuffle")
    if action == "repeat_on":
        success = controller.repeat_on()
        return "I sent the repeat command to Spotify." if success else _format_result(False, original_text, "repeat")
    if action == "repeat_off":
        success = controller.repeat_off()
        return "I sent the repeat command to Spotify." if success else _format_result(False, original_text, "repeat")
    if action == "repeat_track":
        success = controller.repeat_track()
        return "I sent the repeat-track command to Spotify." if success else _format_result(False, original_text, "repeat track")
    if action == "repeat_playlist":
        success = controller.repeat_playlist()
        return "I sent the repeat-playlist command to Spotify." if success else _format_result(False, original_text, "repeat playlist")
    if action == "like_song":
        success = controller.like_current_song()
        return _format_result(success, original_text, "like current song")
    if action == "unlike_song":
        success = controller.unlike_current_song()
        return _format_result(success, original_text, "unlike current song")
    if action == "set_volume":
        success = controller.set_volume(int(target))
        return _format_result(success, original_text, f"set volume to {target}%")
    if action == "increase_volume":
        success = controller.increase_volume()
        return "I sent the volume-up command." if success else _format_result(False, original_text, "increase volume")
    if action == "decrease_volume":
        success = controller.decrease_volume()
        return "I sent the volume-down command." if success else _format_result(False, original_text, "decrease volume")
    if action == "play_liked_songs":
        success = controller.play_liked_songs()
        return _format_result(success, original_text, "play liked songs")
    if action == "play_playlist":
        success = controller.play_playlist(str(target or original_text))
        return _format_result(success, original_text, f"play playlist/library {target or original_text}")
    if action == "search":
        success = controller.search(original_text)
        return _format_result(success, original_text, "search")
    if action == "mute":
        success = controller.mute()
        return "I sent the mute command." if success else _format_result(False, original_text, "mute")
    if action == "unmute":
        success = controller.unmute()
        return "I sent the mute command." if success else _format_result(False, original_text, "unmute")
    if action == "current_song":
        message = controller.current_song()
        return message
    logger.info("Unknown command: %s", original_text)
    return f"I could not interpret the command: {original_text}"


def process_text(
    text: str,
    controller: SpotifyController,
    memory: LearningMemory,
    logger,
    chrome_controller: ChromeController | None = None,
    app_controller: AppController | None = None,
    brain_backend: str = "none",
    brain_model: str | None = None,
    pipeline: AssistantPipeline | None = None,
    allow_pending_confirmation: bool = False,
) -> str:
    logger.info("Command received: %s", text)
    pipeline = pipeline or _build_pipeline(
        controller, memory, logger, chrome_controller, app_controller, brain_backend, brain_model
    )
    response = pipeline.process(
        text,
        channel="text",
        allow_pending_confirmation=allow_pending_confirmation,
    )
    memory.remember("last_command", text)
    return response.text


def _build_pipeline(
    controller: SpotifyController,
    memory: LearningMemory,
    logger,
    chrome_controller: ChromeController | None = None,
    app_controller: AppController | None = None,
    brain_backend: str = "none",
    brain_model: str | None = None,
) -> AssistantPipeline:
    config = BenConfig.from_env()
    chrome = chrome_controller or ChromeController(logger=logger)
    return AssistantPipeline(
        parser=parse_command,
        spotify=controller,
        chrome=chrome,
        app=app_controller or AppController(logger=logger),
        memory=memory,
        system_operations={
            "battery": battery_charge_response,
            "time": time_response,
            "date": date_response,
            "lock": lock_computer,
            "sleep": sleep_computer,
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
        news=NewsService(
            provider=RssNewsProvider(timeout_seconds=5.0),
            cache_seconds=config.news_cache_seconds,
            chrome=chrome,
        ),
    )


def _remember_action(memory: LearningMemory, action: str, target: object = None) -> None:
    if action in {"unknown", "listening_status", "battery_status", "time_status", "date_status", "capabilities", "repeat_last_response"}:
        return
    if action.startswith("chrome_"):
        memory.remember_action("chrome_action", target or action)
    elif action.startswith("open_app"):
        memory.remember_action("app_open", target or "")
    elif action.startswith("close_app"):
        memory.remember_action("app_close", target or "")
    elif action in {"set_system_volume", "mute_system_volume", "unmute_system_volume", "lock_computer", "sleep_computer"}:
        memory.remember_action("system_action", target or action)
    elif action == "play_playlist":
        memory.remember_action("spotify_playlist", target or "")
    elif action.startswith("play") or action in {"pause", "resume", "next", "previous", "shuffle_on", "repeat_on"}:
        memory.remember_action("spotify_play", target or action)


def _format_result(success: bool, original_text: str, action: str) -> str:
    if success:
        return f"I attempted to {action} on Spotify desktop app."
    return f"I attempted to {action} on Spotify desktop app, but I could not fully confirm the desktop action."


def _format_status(status: dict) -> str:
    chrome_label = "Chrome running"
    lines = [
        f"Spotify installed: {'yes' if status.get('spotify_installed') else 'no'}",
        f"Spotify running: {'yes' if status.get('spotify_running') else 'no'}",
        f"Spotify window found: {'yes' if status.get('spotify_window_found') else 'no'}",
        f"Spotify focused: {'yes' if status.get('spotify_focused') else 'no'}",
        f"Active window title: {status.get('active_window_title') or '<none>'}",
        f"Active process name: {status.get('active_process_name') or '<none>'}",
        f"{chrome_label}: {'yes' if status.get('browser_running') else 'no'}",
        f"Last error: {status.get('last_error') or '<none>'}",
    ]
    return "\n".join(lines)


def main() -> int:
    _configure_console_encoding()
    config = BenConfig.from_env()
    parser = argparse.ArgumentParser(description="Ben assistant")
    parser.add_argument("--text", help="Text command to process")
    parser.add_argument("--interactive", action="store_true", help="Run interactive command mode")
    parser.add_argument("--voice", action="store_true", help="Run microphone voice mode")
    parser.add_argument(
        "--brain",
        choices=["none", "ollama"],
        default="none",
        help="Optional local Ollama fallback brain for non-command replies",
    )
    parser.add_argument("--brain-model", help="Model name for the selected fallback brain")
    parser.add_argument("--stt-model", default=config.stt_model, help="faster-whisper model size for voice mode")
    parser.add_argument("--stt-device", default=config.stt_device, help="faster-whisper device: auto, cpu, or cuda")
    parser.add_argument("--stt-compute-type", default=config.stt_compute_type, help="faster-whisper compute type")
    parser.add_argument("--language", default=config.language, help="STT language code; use auto for detection")
    parser.add_argument(
        "--capture-mode",
        choices=["auto", "fixed"],
        default="auto",
        help="Voice capture mode: auto uses silence detection; fixed records a fixed-length phrase",
    )
    parser.add_argument("--fixed-capture-seconds", type=float, default=5.0, help="Seconds to record per phrase in fixed capture mode")
    parser.add_argument("--mic-threshold", type=float, help="Lower values make voice capture more sensitive")
    parser.add_argument("--silence-seconds", type=float, help="Seconds of quiet before Ben stops recording a phrase")
    parser.add_argument("--listen-timeout", type=float, help="Seconds Ben waits for speech before listening again")
    parser.add_argument("--mic-device", help="Microphone device index or name to use for voice mode")
    parser.add_argument("--list-mics", action="store_true", help="List available microphone input devices and exit")
    parser.add_argument("--wake-word", default="ben", help="Wake word trimmed from voice commands")
    parser.add_argument("--ui", action="store_true", help="Launch the primary BEN desktop application")
    parser.add_argument("--no-hud", action="store_true", help="Run without launching visual UI overlays")
    parser.add_argument("--hud-demo", action="store_true", help="Show the desktop UI with sample mascot state events")
    parser.add_argument("--hud-style", choices=["companion", "capsule"], default="companion", help="Deprecated legacy HUD option")
    parser.add_argument("--companion", action="store_true", help="Launch the BEN desktop companion UI in demo mode")
    parser.add_argument("--hud-x", type=int, default=32, help="Deprecated legacy HUD X position")
    parser.add_argument("--hud-y", type=int, default=44, help="Deprecated legacy HUD Y position")
    parser.add_argument("--tts-test", help="Speak a short test phrase and exit")
    parser.add_argument("--debug-voice", action="store_true", help="Log voice state transitions and timing without recording raw audio")
    parser.add_argument("--parse-only", help="Resolve a transcript without executing any action")
    parser.add_argument("--voice-diagnostics", action="store_true", help="Capture and diagnose one spoken command without executing it")
    parser.add_argument("--calibrate-mic", action="store_true", help="Measure local microphone noise without saving audio")
    parser.add_argument("--pre-roll-seconds", type=float, default=0.8, help="Audio retained before detected speech")
    args = parser.parse_args()

    logger = get_logger()
    voice_instance_lock = None
    if args.voice:
        from ben_assistant.voice import VoiceInstanceLock

        voice_instance_lock = VoiceInstanceLock()
        if not voice_instance_lock.acquire():
            message = "BEN voice mode is already running. Stop the existing session before starting another."
            logger.info(message)
            print(message)
            return 2
        atexit.register(voice_instance_lock.release)
    if args.parse_only is not None:
        from ben_assistant.speech_resolution import SpeechIntentResolver, format_resolution

        print(format_resolution(SpeechIntentResolver().resolve(args.parse_only)))
        return 0

    if args.calibrate_mic:
        from ben_assistant.voice import Microphone, VoiceConfig

        mic = Microphone(
            VoiceConfig(
                input_device=args.mic_device,
                energy_threshold=(
                    args.mic_threshold
                    if args.mic_threshold is not None
                    else config.energy_threshold
                ),
                pre_roll_seconds=args.pre_roll_seconds,
            )
        )
        try:
            result = mic.calibrate(2.0)
            print(f"Microphone: {mic.input_device}")
            print(f"Environment: {getattr(mic, 'environment', 'unknown')} (noise suppression: {'enabled' if getattr(mic, 'noise_suppression', False) else 'disabled'})")
            print(f"VAD engine: {getattr(result, 'vad_engine', 'unknown')} ({getattr(result, 'vad_frame_samples', 0)} samples)")
            print(f"Sample rate: {result.sample_rate} Hz mono float32 (device: {getattr(result, 'device_sample_rate', result.sample_rate)} Hz, resampled: {'yes' if getattr(result, 'resampler_used', False) else 'no'})")
            print(f"Noise RMS: {result.rms:.6f}")
            print(f"Noise floor: {result.noise_floor:.6f}")
            print(f"Recommended threshold: {mic.energy_threshold:.6f}")
            print(f"Clipping: {result.clipping_percentage:.4f}%")
            print(f"Queue overflows: {result.queue_overflows}")
            print("Raw audio was not saved.")
        finally:
            mic.close()
        return 0

    if args.voice_diagnostics:
        from ben_assistant.speech_resolution import SpeechIntentResolver, format_resolution
        from ben_assistant.voice import Microphone, SpeechToText, VoiceConfig

        voice_config = VoiceConfig(
            model_size=args.stt_model,
            device=args.stt_device,
            compute_type=args.stt_compute_type,
            language=None if str(args.language).lower() == "auto" else args.language,
            input_device=args.mic_device,
            energy_threshold=(
                args.mic_threshold
                if args.mic_threshold is not None
                else config.energy_threshold
            ),
            silence_seconds=(
                args.silence_seconds
                if args.silence_seconds is not None
                else config.silence_seconds
            ),
            listen_timeout_seconds=(
                args.listen_timeout
                if args.listen_timeout is not None
                else 10.0
            ),
            pre_roll_seconds=args.pre_roll_seconds,
            debug_voice=True,
        )
        mic = None
        stt = None
        try:
            mic = Microphone(voice_config)
            stt = SpeechToText(voice_config)
            print("Say one BEN command. Audio is analyzed in memory and is not saved.")
            audio = mic.listen_once()
            transcription = stt.transcribe_detailed(audio, allow_second_pass=True)
            resolution = SpeechIntentResolver().resolve(transcription.text)
            capture = mic.last_diagnostics
            vad_engine = "Silero VAD (ONNX)" if getattr(getattr(mic, "vad", None), "_silero_vad", None) is not None else "WebRTC VAD" if getattr(getattr(mic, "vad", None), "_webrtcvad", None) is not None else "Energy fallback"
            print(f"Microphone: {mic.input_device}")
            print(f"Environment: {getattr(mic, 'environment', 'unknown')} (speaker ducking: {'enabled' if getattr(mic, 'speaker_ducking', False) else 'disabled'}, noise suppression: {'enabled' if getattr(mic, 'noise_suppression', False) else 'disabled'})")
            print(f"VAD engine: {vad_engine} ({getattr(capture, 'vad_frame_samples', 512)} samples)")
            print(f"Sample rate: {capture.sample_rate} Hz mono float32 (device: {getattr(mic, 'device_sample_rate', capture.sample_rate)} Hz, resampled: {'yes' if getattr(capture, 'resampler_used', False) else 'no'})")
            print(f"Duration: {capture.recorded_duration_seconds:.3f}s")
            print(f"Pre-roll: {capture.pre_roll_seconds:.3f}s")
            print(f"Post-roll: {capture.post_roll_seconds:.3f}s")
            print(f"RMS/noise: {capture.rms:.6f}/{capture.noise_floor:.6f} (post-filter RMS: {getattr(capture, 'post_filter_rms', capture.rms):.6f}, SNR: {getattr(capture, 'snr_estimate_db', 0.0):.1f} dB)")
            print(f"Noise suppression applied: {'yes' if getattr(capture, 'noise_suppression_applied', False) else 'no'}")
            print(f"Clipping: {capture.clipping_percentage:.4f}%")
            print(f"Transcription duration: {transcription.duration_ms:.1f} ms")
            print(f"Second STT pass: {'yes' if transcription.second_pass_used else 'no'}")
            print(format_resolution(resolution))
        except Exception as exc:
            print(f"Voice diagnostics could not start: {exc}")
            return 2
        finally:
            if mic is not None:
                mic.close()
            if stt is not None:
                stt.close()
        return 0

    if args.list_mics:
        from ben_assistant.voice import format_input_devices

        print(format_input_devices())
        return 0

    if args.tts_test:
        from ben_assistant.voice import TextToSpeech

        TextToSpeech().say(args.tts_test)
        print(args.tts_test)
        return 0

    if args.hud_demo or args.companion:
        from ben_assistant.desktop_app import launch_desktop_app

        return launch_desktop_app(
            brain_backend=args.brain,
            brain_model=args.brain_model,
            demo=True,
            logger=logger,
        )

    should_launch_desktop = bool(
        args.ui
        or (
            not args.text
            and not args.interactive
            and not args.voice
        )
    )
    if should_launch_desktop:
        from ben_assistant.desktop_app import launch_desktop_app

        # Desktop mode owns its single VoiceRuntime; release pre-acquired CLI lock first if --ui --voice was passed.
        if voice_instance_lock is not None:
            voice_instance_lock.release()
            voice_instance_lock = None
        return launch_desktop_app(
            brain_backend=args.brain,
            brain_model=args.brain_model,
            auto_voice=bool(args.voice),
            logger=logger,
        )

    memory = LearningMemory(path=str(Path(__file__).resolve().parent / "memory.json"))
    controller = SpotifyController(logger=logger)
    chrome_controller = ChromeController(logger=logger)
    app_controller = AppController(logger=logger)
    shared_pipeline = _build_pipeline(
        controller,
        memory,
        logger,
        chrome_controller,
        app_controller,
        args.brain,
        args.brain_model,
    )
    hud = None

    def handle_text(command: str) -> str:
        return process_text(
            command,
            controller=controller,
            memory=memory,
            logger=logger,
            chrome_controller=chrome_controller,
            app_controller=app_controller,
            brain_backend=args.brain,
            brain_model=args.brain_model,
            pipeline=shared_pipeline,
            allow_pending_confirmation=bool(args.interactive or not args.text),
        )

    if args.voice:
        from ben_assistant.voice import VoiceConfig, run_voice_loop
        from ben_assistant.voice_router import process_voice_text

        active_profile = shared_pipeline.profiles.active()
        voice_config_kwargs = {
            "model_size": args.stt_model,
            "device": args.stt_device,
            "compute_type": args.stt_compute_type,
            "language": None if str(args.language).lower() == "auto" else args.language,
            "capture_mode": args.capture_mode,
            "fixed_capture_seconds": args.fixed_capture_seconds,
            "input_device": args.mic_device,
            "tts_rate": active_profile.tts_rate,
            "tts_volume": active_profile.tts_volume,
            "debug_voice": args.debug_voice,
            "pre_roll_seconds": args.pre_roll_seconds,
            "silence_seconds": config.silence_seconds,
            "follow_up_window_seconds": config.follow_up_seconds,
        }
        if args.mic_threshold is not None:
            voice_config_kwargs["energy_threshold"] = args.mic_threshold
        if args.silence_seconds is not None:
            voice_config_kwargs["silence_seconds"] = args.silence_seconds
        if args.listen_timeout is not None:
            voice_config_kwargs["listen_timeout_seconds"] = args.listen_timeout

        def _build_voice_acknowledgment(command: str) -> str:
            lowered = str(command or "").lower()
            vol_match = re.search(r"\b(\d{1,3})%?\b", lowered)
            if "system" in lowered and "volume" in lowered and vol_match:
                return f"System volume set to {vol_match.group(1)} percent."
            if "volume" in lowered and vol_match:
                return f"Volume set to {vol_match.group(1)} percent."
            if "volume" in lowered and any(w in lowered for w in ("down", "decrease", "quieter", "lower")):
                return "Volume decreased."
            if "volume" in lowered and any(w in lowered for w in ("up", "increase", "louder", "higher")):
                return "Volume increased."
            if "unmute" in lowered:
                return "Unmuted."
            if "mute" in lowered:
                return "Muted."
            if any(w in lowered for w in ("pause", "stop playing", "stop music")):
                return "Paused."
            if any(w in lowered for w in ("resume", "continue playing", "continue music")):
                return "Resumed playback."
            if any(w in lowered for w in ("next song", "next track", "skip")):
                return "Next track."
            if any(w in lowered for w in ("prev song", "previous song", "prev track", "previous track", "go back")):
                return "Previous track."
            search_match = re.search(r"\b(?:search|find|google)\s+(?:for|about)?\s*(.+)$", lowered)
            if search_match:
                query = search_match.group(1).strip()
                return f"Searching Chrome for {query}."
            if "open spotify" in lowered:
                return "Opened Spotify."
            if "close spotify" in lowered:
                return "Closed Spotify."
            if "open chrome" in lowered:
                return "Opening Chrome."
            if "close chrome" in lowered:
                return "Closed Chrome."
            open_match = re.search(r"\bopen\s+([a-z0-9_\s.-]+)$", lowered)
            if open_match and not any(k in lowered for k in ("search", "find", "google")):
                app_name = open_match.group(1).strip().title()
                return f"Opening {app_name}."
            close_match = re.search(r"\b(?:close|quit|exit)\s+([a-z0-9_\s.-]+)$", lowered)
            if close_match:
                app_name = close_match.group(1).strip().title()
                return f"Closed {app_name}."
            return "Done."

        def handle_voice_text(command: str) -> tuple[object, bool]:
            shared_pipeline.last_response = None
            reply, should_exit = process_voice_text(
                command,
                controller=controller,
                memory=memory,
                logger=logger,
                wake_word=args.wake_word,
                chrome_controller=chrome_controller,
                app_controller=app_controller,
                brain_backend=args.brain,
                brain_model=args.brain_model,
                pipeline=shared_pipeline,
            )
            response = shared_pipeline.last_response
            if not reply and not should_exit:
                reply = _build_voice_acknowledgment(command)
            if response is None or response.display_text != reply:
                response = PipelineResponse(
                    reply,
                    should_speak=bool(reply),
                    response_type=ResponseType.ERROR if "couldn't" in str(reply).lower() else ResponseType.CONVERSATION,
                )
            return response, should_exit

        voice_config = VoiceConfig(**voice_config_kwargs)
        while True:
            reason = run_voice_loop(
                handle_voice_text,
                config=voice_config,
                wake_word=args.wake_word,
                logger=logger,
                startup_greeting=active_profile.startup_greeting,
                hud=hud,
                dialogue_answer_expected=shared_pipeline.booking.voice_reply_context,
            )
            if reason in {"USER_REQUESTED_STOP", "CTRL_C", "STARTUP_FAILURE"}:
                break
            logger.info("Voice loop ended unexpectedly (%s); restarting", reason)
            print("Ben: Voice input recovered. I'm still listening.")
            time.sleep(1.0)
        if hud:
            hud.stop()
        return 0

    if args.interactive:
        print(STARTUP_GREETING)
        print("Ben interactive mode. Type :help for console commands, or :quit to exit.")
        interactive_session = InteractiveSession()
        while True:
            try:
                command = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("Goodbye.")
                break
            if command.lower() in {"quit", "exit"}:  # Backward-compatible exit aliases.
                print("Goodbye.")
                break
            console_result = interactive_session.handle_console_command(command)
            if console_result.handled:
                if console_result.clear_screen:
                    print("\033[2J\033[H", end="")
                elif console_result.text:
                    print(console_result.text)
                if console_result.should_exit:
                    break
                continue
            if not command:
                print("Enter a request, or type :help for console commands.")
                continue
            interactive_session.record_request(command)
            result = handle_text(command)
            print(result)
            if hud:
                hud.update("executing" if result else "idle", result or command, "Text")
        if hud:
            hud.stop()
        return 0

    if args.text:
        result = handle_text(args.text)
        print(result)
        if hud:
            hud.update("executing", args.text, "Terminal")
            time.sleep(2)
            hud.stop()
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
