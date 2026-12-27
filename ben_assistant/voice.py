from __future__ import annotations

import base64
import collections
import contextlib
import ctypes
import gc
import inspect
import os
import platform
import queue
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Callable, Iterator

from ben_assistant.models import VoiceState
from ben_assistant.pipeline import TranscriptDeduplicator
from ben_assistant.response import AssistantResponse, ResponseType, sanitize_speech


_PORTAUDIO_LIFECYCLE_LOCK = threading.RLock()


class AudioEnvironment:
    HEADSET = "headset"
    OPEN_ROOM = "open_room"


@dataclass(frozen=True)
class VoiceConfig:
    model_size: str = "base"
    device: str = "auto"
    compute_type: str = "int8"
    sample_rate: int = 16000
    input_device: int | str | None = None
    capture_mode: str = "auto"
    fixed_capture_seconds: float = 5.0
    silence_seconds: float = 2.0
    max_phrase_seconds: float = 10.0
    energy_threshold: float = 0.0018
    listen_timeout_seconds: float = 10.0
    calibration_seconds: float = 0.5
    pre_roll_seconds: float = 0.8
    speech_start_ratio: float = 1.18
    speech_continue_ratio: float = 0.92
    speech_start_frames: int = 3
    fallback_speech_frames: int = 8
    min_phrase_seconds: float = 0.25
    fallback_capture_seconds: float = 4.0
    vad_frame_ms: int = 32
    vad_aggressiveness: int = 2
    silero_threshold: float = 0.45
    silero_continue_threshold: float = 0.30
    open_room_noise_suppression: bool = True
    noise_suppression_floor: float = 0.30
    noise_suppression_oversub: float = 0.85
    highpass_hz: float = 70.0
    speaker_ducking: bool = True
    ducking_cooldown_seconds: float = 0.25
    barge_in_enabled: bool = False
    barge_in_grace_seconds: float = 0.9
    barge_in_required_frames: int = 10
    earcons_enabled: bool = True
    processing_earcon_hz: int = 330
    wake_earcon_hz: int = 660
    error_earcon_hz: int = 180
    normalize_audio: bool = True
    beam_size: int = 1
    best_of: int = 1
    second_pass_enabled: bool = True
    second_pass_beam_size: int = 3
    second_pass_confidence_threshold: float = 0.76
    unclear_response_cooldown: float = 30.0
    unclear_response_after_misses: int = 3
    tts_rate: int = 175
    tts_volume: float = 1.0
    language: str | None = "en"
    max_no_speech_probability: float = 0.72
    min_avg_log_probability: float = -1.25
    audio_queue_blocks: int = 256
    duplicate_window_seconds: float = 2.0
    follow_up_window_seconds: float = 12.0
    microphone_reconnect_attempts: int = 3
    debug_voice: bool = False


class VoiceDependencyError(RuntimeError):
    """Raised when optional voice dependencies are not installed."""


class VoiceInstanceLock:
    """Own the microphone once across all BEN voice-mode processes."""

    def __init__(self, name: str = "Local\\BENVoiceMicrophoneOwner") -> None:
        self.name = name
        self._handle = None

    def acquire(self) -> bool:
        if self._handle is not None:
            return True
        if os.name != "nt":
            return True
        kernel32 = ctypes.windll.kernel32
        kernel32.CreateMutexW.restype = ctypes.c_void_p
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel32.CreateMutexW(None, False, self.name)
        if not handle:
            return False
        if kernel32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
            kernel32.CloseHandle(handle)
            return False
        self._handle = handle
        return True

    def release(self) -> None:
        handle, self._handle = self._handle, None
        if handle is not None and os.name == "nt":
            ctypes.windll.kernel32.CloseHandle(handle)


@dataclass(frozen=True)
class TranscriptionDiagnostics:
    text: str
    average_log_probability: float = -10.0
    no_speech_probability: float = 1.0
    duration_ms: float = 0.0
    second_pass_used: bool = False
    first_pass_text: str = ""


@dataclass(frozen=True)
class AudioCaptureDiagnostics:
    speech_started_at: float | None = None
    speech_ended_at: float | None = None
    recorded_duration_seconds: float = 0.0
    pre_roll_seconds: float = 0.0
    post_roll_seconds: float = 0.0
    rms: float = 0.0
    noise_floor: float = 0.0
    clipping_percentage: float = 0.0
    queue_overflows: int = 0
    sample_rate: int = 16000
    device_sample_rate: int = 16000
    vad_engine: str = "energy"
    vad_frame_samples: int = 512
    resampler_used: bool = False
    noise_suppression_applied: bool = False
    post_filter_rms: float = 0.0
    snr_estimate_db: float = 0.0


class SpeechToText:
    def __init__(self, config: VoiceConfig) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._closed = False
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise VoiceDependencyError(
                "Install voice dependencies first: pip install -e .[voice]"
            ) from exc

        self._model = WhisperModel(
            config.model_size,
            device=config.device,
            compute_type=config.compute_type,
        )
        try:
            sig_params = inspect.signature(self._model.transcribe).parameters
            self._supports_hotwords = "hotwords" in sig_params
            self._supports_no_repeat = "no_repeat_ngram_size" in sig_params
            self._supports_hallucination_silence = "hallucination_silence_threshold" in sig_params
        except (TypeError, ValueError):
            self._supports_hotwords = False
            self._supports_no_repeat = False
            self._supports_hallucination_silence = False
        from ben_assistant.speech_resolution import SpeechIntentResolver

        self._intent_resolver = SpeechIntentResolver()

    def transcribe(self, audio) -> str:
        return self.transcribe_detailed(audio, allow_second_pass=False).text

    def transcribe_detailed(self, audio, allow_second_pass: bool = True) -> TranscriptionDiagnostics:
        try:
            if getattr(audio, "size", 1) == 0:
                return TranscriptionDiagnostics("")
        except Exception:
            pass
        started = time.monotonic()
        with self._lock:
            if self._closed or self._model is None:
                raise RuntimeError("Speech recognition is closed.")
            prepared = self._prepare_audio(audio)
            first_text, first_log, first_no_speech = self._transcribe_pass(
                prepared,
                beam_size=self.config.beam_size,
                best_of=self.config.best_of,
                strong_bias=False,
            )
            chosen_text, chosen_log, chosen_no_speech = first_text, first_log, first_no_speech
            used_second = False
            if allow_second_pass and self.config.second_pass_enabled and self._needs_second_pass(first_text, first_log):
                second_text, second_log, second_no_speech = self._transcribe_pass(
                    prepared,
                    beam_size=max(self.config.beam_size, self.config.second_pass_beam_size),
                    best_of=max(self.config.best_of, self.config.second_pass_beam_size),
                    strong_bias=True,
                )
                if self._transcript_quality(second_text, second_log) > self._transcript_quality(first_text, first_log):
                    chosen_text, chosen_log, chosen_no_speech = second_text, second_log, second_no_speech
                used_second = True
            return TranscriptionDiagnostics(
                chosen_text,
                chosen_log,
                chosen_no_speech,
                (time.monotonic() - started) * 1000.0,
                used_second,
                first_text,
            )

    def _transcribe_pass(self, audio, *, beam_size: int, best_of: int, strong_bias: bool) -> tuple[str, float, float]:
        vocabulary = (
            "BEN, entertainment, technology, business, science, sports, Tamil Nadu, Tirunelveli, "
            "Thirunelveli, India, "
            "Spotify, YouTube, WhatsApp, Chrome, Ollama, play, pause, resume, video, playlist, "
            "shuffle, repeat, calculator, battery, headlines"
        )
        prompt = (
            "BEN is a Windows voice assistant. Short commands can ask for news categories, system status, "
            "applications, Spotify music, Chrome, or WhatsApp. Vocabulary: " + vocabulary
        )
        kwargs = {
            "language": self.config.language or None,
            "vad_filter": True,
            "vad_parameters": {
                "min_silence_duration_ms": 350 if strong_bias else 450,
                "speech_pad_ms": 350 if strong_bias else 250,
            },
            "beam_size": beam_size,
            "best_of": best_of,
            "temperature": 0.0,
            "condition_on_previous_text": False,
            "initial_prompt": prompt,
        }
        if strong_bias and self._supports_hotwords:
            kwargs["hotwords"] = vocabulary
        if getattr(self, "_supports_no_repeat", False):
            kwargs["no_repeat_ngram_size"] = 3
        if getattr(self, "_supports_hallucination_silence", False):
            kwargs["hallucination_silence_threshold"] = 2.0
        segments, _info = self._model.transcribe(audio, **kwargs)
        accepted: list[str] = []
        log_probabilities: list[float] = []
        no_speech_probabilities: list[float] = []
        for segment in segments:
            no_speech = float(getattr(segment, "no_speech_prob", 0.0) or 0.0)
            log_probability = float(getattr(segment, "avg_logprob", 0.0) or 0.0)
            no_speech_probabilities.append(no_speech)
            if no_speech > self.config.max_no_speech_probability:
                continue
            if log_probability < self.config.min_avg_log_probability:
                continue
            accepted.append(segment.text.strip())
            log_probabilities.append(log_probability)
        text = " ".join(accepted).strip()
        if is_repetitive_transcript(text):
            text = ""
            log_probabilities = []
        average_log = sum(log_probabilities) / len(log_probabilities) if log_probabilities else -10.0
        average_no_speech = (
            sum(no_speech_probabilities) / len(no_speech_probabilities)
            if no_speech_probabilities
            else 1.0
        )
        return text, average_log, average_no_speech

    def _needs_second_pass(self, text: str, average_log_probability: float) -> bool:
        if not text or average_log_probability < -0.72:
            return True
        try:
            resolution = self._intent_resolver.resolve(text)
            return resolution.selected is None or resolution.confidence < self.config.second_pass_confidence_threshold
        except Exception:
            return False

    def _transcript_quality(self, text: str, average_log_probability: float) -> tuple[int, float]:
        if not text:
            return (0, average_log_probability)
        try:
            resolution = self._intent_resolver.resolve(text)
            return (1 if resolution.selected else 0, resolution.confidence + max(-2.0, average_log_probability) * 0.05)
        except Exception:
            return (1, average_log_probability)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            model = self._model
            self._model = None
        if model is not None:
            del model
            gc.collect()

    def transcribe_stream(self, audio_segments: Iterator[object]) -> Iterator[str]:
        """Yield final transcripts for speech segments from a streaming microphone source."""
        for audio in audio_segments:
            text = self.transcribe(audio)
            if text:
                yield text

    def _prepare_audio(self, audio):
        try:
            import numpy as np

            prepared = sanitize_audio_for_stt(audio, np, remove_dc=False)
            if not self.config.normalize_audio:
                return prepared
            peak = float(np.max(np.abs(prepared))) if getattr(prepared, "size", 0) else 0.0
            if peak <= 0:
                return prepared
            target_peak = 0.85
            gain = min(12.0, target_peak / peak)
            return np.ascontiguousarray(np.clip(prepared * gain, -1.0, 1.0), dtype=np.float32)
        except Exception:
            return audio


def is_repetitive_transcript(text: str) -> bool:
    """Reject long, low-information loops commonly hallucinated from noise."""
    words = re.findall(r"[a-z0-9']+", str(text).lower())
    if len(words) < 6:
        return False

    counts = collections.Counter(words)
    longest_run = 1
    current_run = 1
    for previous, current in zip(words, words[1:]):
        if current == previous:
            current_run += 1
            longest_run = max(longest_run, current_run)
        else:
            current_run = 1

    dominant_count = max(counts.values(), default=0)
    low_information = len(words) >= 16 and len(counts) / len(words) <= 0.25
    repeated_short_loop = len(words) >= 6 and len(counts) == 1

    has_repeated_ngram = False
    for n in (2, 3, 4, 5):
        if len(words) >= n * 3:
            ngrams = [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]
            ngram_counts = collections.Counter(ngrams)
            if any(cnt >= 3 for cnt in ngram_counts.values()):
                has_repeated_ngram = True
                break

    return (
        repeated_short_loop
        or longest_run >= 6
        or (len(words) >= 8 and dominant_count / len(words) >= 0.60)
        or low_information
        or has_repeated_ngram
    )


def reject_unreliable_transcript(
    text: str,
    diagnostics: TranscriptionDiagnostics | None,
    *,
    wake_word: str | None = "ben",
    follow_up_expected: bool = False,
    booking_follow_up_expected: bool = False,
    booking_reply_context: str = "",
    last_spoken_text: str = "",
) -> str:
    """Return a stable reason when a transcript is unsafe to route."""
    value = " ".join(str(text or "").strip().split())
    if not value:
        return "empty"
    if is_repetitive_transcript(value):
        return "repetitive"
    expected_booking_reply = bool(
        booking_reply_context
        and _matches_expected_booking_reply(value, booking_reply_context)
    )
    if last_spoken_text and is_probable_tts_echo(value, last_spoken_text) and not expected_booking_reply:
        return "tts_echo"
    wake_word_pattern = _wake_word_pattern(wake_word)
    has_wake_word = bool(wake_word and re.search(rf"\b{wake_word_pattern}\b", value, re.I))
    if diagnostics is not None:
        # A wake-word-prefixed command has already passed a strong acoustic
        # signal. Whisper's confidence is often slightly lower for names and
        # short commands, so retain it down to -1.25 for normal routing. Risky
        # actions still require their existing confirmation step.
        minimum_log_probability = -1.25 if has_wake_word else -0.95
        if diagnostics.average_log_probability < minimum_log_probability:
            relaxed_booking_reply = (
                booking_follow_up_expected
                and diagnostics.average_log_probability >= -1.10
                and diagnostics.no_speech_probability <= 0.20
                and _is_structured_booking_reply(value)
            )
            if not relaxed_booking_reply:
                return "low_log_probability"
        if diagnostics.no_speech_probability > 0.60:
            return "high_no_speech_probability"
    if has_wake_word:
        return ""
    if expected_booking_reply:
        return ""
    # A clear, high-confidence dialogue answer must survive slow provider work
    # and TTS playback. The short follow-up timer can expire before the user is
    # able to answer. These words do not initiate an action by themselves; the
    # pipeline still requires an actual pending confirmation/booking state.
    try:
        from ben_assistant.confirmation import is_cancel, is_confirmation

        normalized_answer = " ".join(value.casefold().strip(" .?!,").split())
        if is_confirmation(value) or is_cancel(value) or normalized_answer in {"no", "no thanks", "not now"}:
            return ""
    except Exception:
        pass
    try:
        from ben_assistant.speech_resolution import SpeechIntentResolver

        resolution = SpeechIntentResolver().resolve(value)
        if (
            resolution.selected
            and resolution.confidence >= 0.84
            and not resolution.clarification_required
            and resolution.selected.source != "exact-parser"
        ):
            return ""
    except Exception:
        pass
    return "no_wake_word_for_unknown_command"


def _wake_word_pattern(wake_word: str | None) -> str:
    """Return known leading STT variants for the configured wake word."""
    if str(wake_word or "").casefold() == "ben":
        # "Benario" is an observed Whisper rendering of "Ben, are you ...".
        return r"(?:ben|men|benario)"
    return re.escape(str(wake_word or ""))


def normalize_expected_booking_reply(text: str) -> str:
    """Repair only narrow, structured replies while a booking answer is pending."""
    value = " ".join(str(text or "").strip().split())
    tokens = re.findall(r"[A-Za-z0-9]+", value)
    lowered = [token.casefold() for token in tokens]
    if 2 <= len(tokens) <= 8 and len(tokens) % 2 == 0:
        midpoint = len(tokens) // 2
        if lowered[:midpoint] == lowered[midpoint:]:
            return " ".join(tokens[:midpoint])
    yes_words = {"yes", "yeah", "yep"}
    if (
        len(tokens) <= 8
        and sum(token in yes_words for token in lowered) >= 2
        and lowered[0] in yes_words
        and lowered[-1] in yes_words
        and not ({"no", "cancel", "stop", "abort"} & set(lowered))
    ):
        return "yes"
    return value


def _is_structured_booking_reply(text: str) -> bool:
    value = normalize_expected_booking_reply(text).casefold().strip(" .?!,")
    if value in {"yes", "yeah", "yep", "no", "no thanks", "not now"}:
        return True
    if re.fullmatch(
        r"(?:english|tamil|hindi|telugu|malayalam|kannada)(?:\s*[-,]?\s*)"
        r"(?:2d|3d|4dx|imax(?:\s+2d|\s+3d)?|screenx)",
        value,
    ):
        return True
    if re.fullmatch(r"(?:the\s+)?(?:first|second|third|fourth|\d+)(?:\s+(?:one|option|show))?", value):
        return True
    if re.fullmatch(r"(?:click|open)(?:\s+the)?\s+book\s+tickets", value):
        return True
    if re.fullmatch(r"(?:[a-z]{1,3}\s*\d{1,3})(?:\s*(?:and|,)\s*[a-z]{1,3}\s*\d{1,3})*", value):
        return True
    if re.fullmatch(r"(?:around\s+)?\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)", value):
        return True
    return False


def _matches_expected_booking_reply(text: str, context: str) -> bool:
    value = normalize_expected_booking_reply(text).casefold().strip(" .?!,")
    if context == "confirmation":
        return value in {
            "yes", "yeah", "yep", "confirm", "go ahead", "continue", "no", "no thanks", "not now",
            "click book tickets", "open book tickets", "click the book tickets button",
        }
    if context in {"movie_option", "show_option"} and re.fullmatch(
        r"(?:option\s+)?(?:first|second|third|fourth|fifth|one|two|three|four|five|\d+)(?:\s+(?:one|option|show|movie))?",
        value,
    ):
        return True
    if context == "language_option":
        return bool(re.fullmatch(
            r"(?:english|tamil|hindi|telugu|malayalam|kannada)"
            r"(?:\s*[-,]?\s*(?:2d|3d|4dx|imax(?:\s+2d|\s+3d)?|screenx))?",
            value,
        ))
    if context == "show_option":
        return bool(re.fullmatch(r"(?:around\s+)?\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)", value))
    if context == "seat_selection":
        return bool(re.fullmatch(r"(?:[a-z]{1,3}\s*\d{1,3})(?:\s*(?:and|,)\s*[a-z]{1,3}\s*\d{1,3})*", value))
    if context == "field:city":
        return bool(re.fullmatch(r"(?:tirunelveli|(?:internal|interval|internet) valley|(?:thiru|tiru) nel (?:veli|valley))", value))
    if context == "field:ticket_count":
        return bool(re.fullmatch(r"(?:for\s+)?(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)(?:\s+tickets?)?", value))
    if context == "field:theatre_preference":
        return value in {"any", "any theatre", "no theatre preference"} or bool(
            re.search(r"\b(?:multiplex|cinema|theatre)\b", value)
        )
    if context == "field:resolved_date":
        return bool(re.search(
            r"\b(?:today|tomorrow|weekend|monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
            r"january|february|march|april|may|june|july|august|september|october|november|december|\d{1,2}[/-]\d{1,2})\b",
            value,
        ))
    if context == "field:time_preference":
        return bool(re.fullmatch(
            r"(?:morning|afternoon|evening|night|any evening show|(?:around\s+)?\d{1,2}(?::\d{2})?\s*(?:am|pm))",
            value,
        ))
    # Free-form movie titles and revisions require the wake word so a stale
    # booking cannot consume ambient speech as user data.
    return False


def is_probable_tts_echo(transcript: str, spoken_text: str) -> bool:
    """Reject a transcript made mostly from BEN's immediately preceding speech."""
    stop_words = {
        "a", "an", "and", "are", "can", "for", "i", "in", "is", "it", "me", "my",
        "not", "of", "on", "or", "out", "s", "that", "the", "there", "this", "to", "was", "what", "you", "your",
    }
    def tokens(value: str) -> list[str]:
        result = []
        for token in re.findall(r"[a-z0-9]+", value.casefold()):
            if token.endswith("pack") and len(token) > 4:
                token = token[:-4]
            if token and token not in stop_words:
                result.append(token)
        return result

    heard = tokens(transcript)
    spoken = tokens(spoken_text)
    if len(heard) < 2 or len(spoken) < 2:
        return False
    heard_set, spoken_set = set(heard), set(spoken)
    overlap = heard_set & spoken_set
    return len(overlap) >= 2 and (
        heard_set <= spoken_set
        or len(overlap) / len(heard_set) >= 0.60
    )


class _AudioResampler:
    """Streaming anti-aliased mono resampler using a Blackman-windowed sinc FIR low-pass filter."""

    def __init__(self, source_rate: int, target_rate: int, np_module, num_taps: int = 31) -> None:
        self.source_rate = max(1, int(source_rate))
        self.target_rate = max(1, int(target_rate))
        self._np = np_module
        self.num_taps = max(5, int(num_taps) | 1)
        self._tail = np_module.zeros(self.num_taps - 1, dtype=np_module.float32)
        self._kernel = self._build_lowpass_kernel()

    def _build_lowpass_kernel(self):
        if self.source_rate <= self.target_rate:
            return None
        cutoff_hz = min(0.45 * self.target_rate, 0.45 * self.source_rate)
        fc = cutoff_hz / float(self.source_rate)
        n = self._np.arange(self.num_taps, dtype=self._np.float64) - (self.num_taps - 1) / 2.0
        sinc = 2.0 * fc * self._np.sinc(2.0 * fc * n)
        window = self._np.blackman(self.num_taps)
        kernel = sinc * window
        kernel /= self._np.sum(kernel)
        return kernel.astype(self._np.float32)

    def reset(self) -> None:
        self._tail = self._np.zeros(self.num_taps - 1, dtype=self._np.float32)

    def process(self, mono_block):
        mono = self._np.asarray(mono_block, dtype=self._np.float32).reshape(-1)
        if mono.size == 0:
            return mono
        if self.source_rate == self.target_rate:
            return self._np.ascontiguousarray(mono, dtype=self._np.float32)

        if self._kernel is not None:
            extended = self._np.concatenate((self._tail, mono))
            filtered = self._np.convolve(extended, self._kernel, mode="valid").astype(self._np.float32)
            tail_len = self.num_taps - 1
            self._tail = (
                extended[-tail_len:].copy()
                if extended.size >= tail_len
                else self._np.pad(extended, (tail_len - extended.size, 0)).astype(self._np.float32)
            )
        else:
            filtered = mono

        if self.source_rate % self.target_rate == 0:
            step = self.source_rate // self.target_rate
            return self._np.ascontiguousarray(filtered[::step], dtype=self._np.float32)

        new_len = max(1, int(round(len(filtered) * self.target_rate / self.source_rate)))
        positions = self._np.linspace(0, len(filtered), new_len, endpoint=False)
        resampled = self._np.interp(positions, self._np.arange(len(filtered)), filtered)
        return self._np.ascontiguousarray(resampled, dtype=self._np.float32)


def sanitize_audio_for_stt(audio, np_module=None, *, remove_dc: bool = False):
    """Ensure captured audio is finite, 1D contiguous float32 in [-1.0, 1.0]."""
    if np_module is None:
        import numpy as np_module

    samples = np_module.asarray(audio, dtype=np_module.float32)
    if samples.ndim > 1:
        samples = samples[:, 0]
    else:
        samples = samples.reshape(-1)
    if samples.size == 0:
        return np_module.ascontiguousarray(samples, dtype=np_module.float32)
    if not bool(np_module.all(np_module.isfinite(samples))):
        samples = np_module.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
    if remove_dc and samples.size >= 32:
        mean = float(np_module.mean(samples))
        if abs(mean) > 1e-4 and float(np_module.std(samples)) > 1e-7:
            samples = samples - mean
    samples = np_module.clip(samples, -1.0, 1.0)
    return np_module.ascontiguousarray(samples, dtype=np_module.float32)


def suppress_open_room_noise(
    audio,
    noise_psd,
    *,
    sample_rate: int = 16000,
    floor: float = 0.30,
    oversub: float = 0.85,
    highpass_hz: float = 70.0,
    np_module=None,
):
    """Apply lightweight overlap-add spectral Wiener gating + rumble high-pass in pure NumPy."""
    if np_module is None:
        import numpy as np_module

    samples = sanitize_audio_for_stt(audio, np_module, remove_dc=True)
    n_fft = 512
    hop = 256
    if samples.size < n_fft or noise_psd is None:
        return samples
    psd = np_module.asarray(noise_psd, dtype=np_module.float32).reshape(-1)
    if psd.size != (n_fft // 2 + 1):
        return samples

    win = np_module.hanning(n_fft).astype(np_module.float32)
    freqs = np_module.fft.rfftfreq(n_fft, 1.0 / float(max(1, sample_rate)))
    hp_low = max(10.0, float(highpass_hz) - 20.0)
    hp_span = max(20.0, float(highpass_hz) * 0.6)
    hp_mask = np_module.clip((freqs - hp_low) / hp_span, 0.0, 1.0).astype(np_module.float32)

    tail_pad = (hop - (samples.size % hop)) % hop
    padded = np_module.concatenate(
        (
            np_module.zeros(hop, dtype=np_module.float32),
            samples,
            np_module.zeros(tail_pad + hop, dtype=np_module.float32),
        )
    )
    out = np_module.zeros_like(padded)
    wsum = np_module.zeros_like(padded)
    safe_floor = max(0.05, min(0.9, float(floor)))
    safe_oversub = max(0.0, float(oversub))
    win_sq = win * win

    for start in range(0, padded.size - n_fft + 1, hop):
        frame = padded[start : start + n_fft] * win
        spec = np_module.fft.rfft(frame)
        mag2 = (spec.real * spec.real) + (spec.imag * spec.imag)
        gain = np_module.maximum(
            safe_floor,
            (mag2 - safe_oversub * psd) / np_module.maximum(mag2, 1e-12),
        ) * hp_mask
        filtered = np_module.fft.irfft(spec * gain, n=n_fft).astype(np_module.float32)
        out[start : start + n_fft] += filtered * win
        wsum[start : start + n_fft] += win_sq

    valid = wsum > 1e-8
    out[valid] /= wsum[valid]
    cleaned = out[hop : hop + samples.size]
    return sanitize_audio_for_stt(cleaned, np_module, remove_dc=False)


class Microphone:
    def __init__(
        self,
        config: VoiceConfig,
        is_speaking_fn: Callable[[], bool] | None = None,
        on_audio_level: Callable[[float], None] | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.config = config
        try:
            import numpy as np
            import sounddevice as sd
        except ImportError as exc:
            raise VoiceDependencyError(
                "Install voice dependencies first: pip install -e .[voice]"
            ) from exc
        self._np = np
        self._sd = sd
        self.energy_threshold = config.energy_threshold
        self.input_device = self._resolve_input_device(config.input_device)
        self.device_sample_rate = self._resolve_device_sample_rate(self.input_device, config.sample_rate)
        self.environment = detect_audio_environment(self._sd, self.input_device)
        self.speaker_ducking = config.speaker_ducking and (self.environment == AudioEnvironment.OPEN_ROOM)
        self.noise_suppression = bool(getattr(config, "open_room_noise_suppression", True)) and (
            self.environment == AudioEnvironment.OPEN_ROOM
        )
        self._resampler = (
            _AudioResampler(self.device_sample_rate, config.sample_rate, np)
            if self.device_sample_rate != config.sample_rate
            else None
        )
        self._is_speaking_fn = is_speaking_fn
        self._on_audio_level = on_audio_level
        self._stop_event = stop_event
        self._last_level_emit = 0.0
        self.vad = VoiceActivityDetector(config, np)
        self._state_lock = threading.RLock()
        self._callback_condition = threading.Condition(self._state_lock)
        self._active_stream = None
        self._callbacks_active = 0
        self._accept_callbacks = False
        self._closed = False
        self.last_diagnostics = AudioCaptureDiagnostics(
            sample_rate=config.sample_rate,
            device_sample_rate=self.device_sample_rate,
            vad_engine=self.vad.vad_engine,
            vad_frame_samples=self.vad.window_samples,
            resampler_used=self.device_sample_rate != config.sample_rate,
        )

    def listen_once(self) -> object:
        if self.config.capture_mode == "fixed":
            return self._listen_fixed()
        for segment in self.iter_speech_segments():
            return segment
        return self._np.array([], dtype=self._np.float32)

    def iter_speech_segments(self) -> Iterator[object]:
        if self.config.capture_mode == "fixed":
            yield self._listen_fixed()
            return
        yield from self._listen_auto_segments()

    def _resolve_input_device(self, requested_device: int | str | None) -> int | str | None:
        if requested_device is not None:
            device = _coerce_input_device(requested_device)
            if _input_device_supports(self._sd, device, self.config.sample_rate):
                return device
            dev_sr = self._resolve_device_sample_rate(device, self.config.sample_rate)
            if _input_device_supports(self._sd, device, dev_sr):
                return device
            raise VoiceDependencyError(
                f"Microphone {device!r} cannot record at {self.config.sample_rate} Hz. "
                "Run --list-mics and choose a BEN-compatible input, or omit --mic-device."
            )
        try:
            return choose_input_device(self._sd, sample_rate=self.config.sample_rate)
        except Exception:
            return None

    def _resolve_device_sample_rate(self, device: int | str | None, desired_rate: int) -> int:
        if device is None:
            return desired_rate
        if _input_device_supports(self._sd, device, desired_rate):
            return desired_rate
        try:
            dev_info = self._sd.query_devices(device)
            default_sr = int(float(dev_info.get("default_samplerate") or 48000))
            if _input_device_supports(self._sd, device, default_sr):
                return default_sr
        except Exception:
            pass
        for sr in (48000, 44100, 32000, 24000, 16000, 8000):
            if _input_device_supports(self._sd, device, sr):
                return sr
        return desired_rate

    def _listen_fixed(self) -> object:
        duration = max(1.0, float(self.config.fixed_capture_seconds))
        samplerate = getattr(self, "device_sample_rate", self.config.sample_rate)
        target_sr = self.config.sample_rate
        try:
            with self._input_stream(
                samplerate=samplerate,
                channels=1,
                dtype="float32",
                device=self.input_device,
            ) as stream:
                audio, overflowed = stream.read(int(duration * samplerate))
                if overflowed:
                    raise VoiceDependencyError("Microphone input overflowed during fixed capture.")
            mono = audio[:, 0].astype(self._np.float32)
            resampler_used = samplerate != target_sr and mono.size > 0
            if resampler_used:
                resampler = getattr(self, "_resampler", None)
                if resampler is not None:
                    resampler.reset()
                    mono = resampler.process(mono)
                else:
                    mono = _AudioResampler(samplerate, target_sr, self._np).process(mono)
            cleaned = sanitize_audio_for_stt(mono, self._np, remove_dc=True)
            rms = float(self._np.sqrt(self._np.mean(cleaned**2))) if cleaned.size else 0.0
            clipping = float(self._np.count_nonzero(self._np.abs(cleaned) >= 0.98)) / max(1, cleaned.size) * 100.0
            self.last_diagnostics = AudioCaptureDiagnostics(
                recorded_duration_seconds=float(cleaned.size) / float(target_sr),
                rms=rms,
                noise_floor=self.energy_threshold / 2.0,
                clipping_percentage=clipping,
                sample_rate=target_sr,
                device_sample_rate=samplerate,
                vad_engine=getattr(self.vad, "vad_engine", "energy"),
                vad_frame_samples=int(getattr(self.vad, "window_samples", 512)),
                resampler_used=resampler_used,
                post_filter_rms=rms,
            )
            return cleaned
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            raise VoiceDependencyError(f"Microphone fixed capture failed: {exc}") from exc

    def _listen_auto(self) -> object:
        for segment in self._listen_auto_segments():
            return segment
        return self._np.array([], dtype=self._np.float32)

    def _listen_auto_segments(self) -> Iterator[object]:
        audio_queue: queue.Queue[object] = queue.Queue(maxsize=max(8, self.config.audio_queue_blocks))
        sample_rate = self.config.sample_rate
        device_sample_rate = int(getattr(self, "device_sample_rate", sample_rate))
        block_seconds = max(0.01, self.config.vad_frame_ms / 1000.0)
        block_size = max(1, int(round(sample_rate * block_seconds)))
        pre_roll_blocks = max(1, round(self.config.pre_roll_seconds / block_seconds))
        fallback_seconds = self.config.fallback_capture_seconds
        fallback_blocks = max(1, round(fallback_seconds / block_seconds))
        queue_overflows = 0
        vad_engine = getattr(
            self.vad,
            "vad_engine",
            "silero" if getattr(self.vad, "_silero_vad", None) is not None else "energy",
        )
        vad_frame_samples = int(getattr(self.vad, "window_samples", block_size))
        resampler_used = device_sample_rate != sample_rate
        noise_suppression_enabled = bool(getattr(self, "noise_suppression", False))

        def callback(indata, _frames, _time_info, status) -> None:
            nonlocal queue_overflows
            if status:
                queue_overflows += 1
            try:
                audio_queue.put_nowait(indata.copy())
            except queue.Full:
                queue_overflows += 1
                try:
                    audio_queue.get_nowait()
                    audio_queue.put_nowait(indata.copy())
                except queue.Empty:
                    pass

        frames = []
        pre_roll = collections.deque(maxlen=pre_roll_blocks)
        fallback_audio = collections.deque(maxlen=fallback_blocks)
        started = False
        speech_start_frames = 0
        fallback_speech_frames = 0
        max_fallback_speech_frames = 0
        max_fallback_level = 0.0
        last_voice_at = time.monotonic()
        started_at = 0.0
        listen_started_at = time.monotonic()
        noise_floor = max(self.energy_threshold / 2.0, 0.0006)
        noise_psd = None
        hann_512 = self._np.hanning(512).astype(self._np.float32) if noise_suppression_enabled else None
        levels: list[float] = []
        clipping_samples = 0
        total_samples = 0
        speech_ended_at = 0.0
        ducking_cooldown_until = 0.0

        with self._input_stream(
            channels=1,
            samplerate=sample_rate,
            blocksize=block_size,
            dtype="float32",
            device=self.input_device,
            callback=callback,
        ):
            while True:
                stop_event = getattr(self, "_stop_event", None)
                if stop_event is not None and stop_event.is_set():
                    break
                try:
                    frame = audio_queue.get(timeout=0.25)
                except queue.Empty:
                    if time.monotonic() - listen_started_at >= self.config.listen_timeout_seconds:
                        break
                    continue
                now = time.monotonic()

                # Speaker ducking: during open-room TTS playback, mute/drain mic
                if getattr(self, "speaker_ducking", False) and getattr(self, "_is_speaking_fn", None) and self._is_speaking_fn():
                    pre_roll.clear()
                    frames.clear()
                    started = False
                    speech_start_frames = 0
                    ducking_cooldown_until = now + getattr(self.config, "ducking_cooldown_seconds", 0.25)
                    continue
                if now < ducking_cooldown_until:
                    pre_roll.clear()
                    frames.clear()
                    started = False
                    speech_start_frames = 0
                    continue

                mono_frame = self._np.asarray(frame[:, 0], dtype=self._np.float32)
                level = float(self._np.sqrt(self._np.mean(mono_frame**2))) if mono_frame.size else 0.0
                on_audio_level = getattr(self, "_on_audio_level", None)
                if on_audio_level is not None and (now - getattr(self, "_last_level_emit", 0.0)) >= 0.04:
                    self._last_level_emit = now
                    try:
                        on_audio_level(min(1.0, max(0.0, level * 14.0)))
                    except Exception:
                        pass
                levels.append(level)
                clipping_samples += int(self._np.count_nonzero(self._np.abs(mono_frame) >= 0.98))
                total_samples += int(mono_frame.size)
                speech_detected = self.vad.is_speech(mono_frame, level, noise_floor)
                pre_roll.append(mono_frame)
                fallback_audio.append(mono_frame)
                fallback_threshold = max(
                    self.energy_threshold * 0.55,
                    noise_floor * self.config.speech_start_ratio,
                )
                if level >= fallback_threshold:
                    fallback_speech_frames += 1
                    max_fallback_level = max(max_fallback_level, level)
                    max_fallback_speech_frames = max(
                        max_fallback_speech_frames, fallback_speech_frames
                    )
                else:
                    fallback_speech_frames = 0
                if not started:
                    silero_prob = getattr(self.vad, "last_speech_probability", None)
                    stationary_non_speech = silero_prob is not None and silero_prob < 0.25
                    noise_update_ceiling = (
                        max(self.energy_threshold * 4.0, noise_floor * 2.5)
                        if stationary_non_speech
                        else max(self.energy_threshold * 1.8, noise_floor * 1.75)
                    )
                    if not speech_detected and level < noise_update_ceiling:
                        if level < noise_floor:
                            noise_floor = (noise_floor * 0.94) + (level * 0.06)
                        elif stationary_non_speech and len(levels) <= 12:
                            noise_floor = (noise_floor * 0.85) + (level * 0.15)
                        else:
                            alpha_up = 0.02 if stationary_non_speech else 0.01
                            noise_floor = (noise_floor * (1.0 - alpha_up)) + (level * alpha_up)
                        if noise_suppression_enabled and hann_512 is not None and mono_frame.size >= 256:
                            fft_chunk = (
                                mono_frame[:512]
                                if mono_frame.size >= 512
                                else self._np.pad(mono_frame, (0, 512 - mono_frame.size))
                            )
                            spec = self._np.fft.rfft(fft_chunk * hann_512)
                            frame_psd = (spec.real * spec.real) + (spec.imag * spec.imag)
                            noise_psd = frame_psd if noise_psd is None else (noise_psd * 0.92 + frame_psd * 0.08)
                # Do not cap these thresholds at a tiny multiple of the base
                # threshold. In a noisy room that turns every ambient frame
                # into speech, producing long empty Whisper transcripts.
                start_threshold = max(
                    self.energy_threshold,
                    noise_floor * self.config.speech_start_ratio,
                )
                continue_threshold = max(
                    self.energy_threshold * 0.55,
                    noise_floor * self.config.speech_continue_ratio,
                )

                if getattr(self.vad, "_silero_vad", None) is not None:
                    speech_candidate = speech_detected
                else:
                    speech_candidate = speech_detected or level >= start_threshold

                if not started:
                    if speech_candidate:
                        speech_start_frames += 1
                    else:
                        speech_start_frames = 0

                just_started = not started and speech_start_frames >= max(
                    1, int(self.config.speech_start_frames)
                )
                if just_started:
                    frames.extend(list(pre_roll))
                    started_at = now
                    started = True
                    last_voice_at = now
                elif started:
                    silero_prob = getattr(self.vad, "last_speech_probability", None)
                    silero_continue = (
                        silero_prob is not None
                        and silero_prob >= float(getattr(self.config, "silero_continue_threshold", 0.30))
                    )
                    if speech_detected or silero_continue or level >= continue_threshold:
                        last_voice_at = now

                if started and not just_started:
                    frames.append(mono_frame)

                heard_enough_silence = started and now - last_voice_at >= self.config.silence_seconds
                phrase_too_long = started and now - started_at >= self.config.max_phrase_seconds
                heard_nothing = not started and now - listen_started_at >= self.config.listen_timeout_seconds
                phrase_too_short = started and now - started_at < self.config.min_phrase_seconds
                if (heard_enough_silence and not phrase_too_short) or phrase_too_long or heard_nothing:
                    speech_ended_at = now
                    break

        if hasattr(self.vad, "reset"):
            self.vad.reset()

        if not frames:
            avg_rms = sum(levels) / len(levels) if levels else 0.0
            self.last_diagnostics = AudioCaptureDiagnostics(
                recorded_duration_seconds=0.0,
                rms=avg_rms,
                noise_floor=noise_floor,
                clipping_percentage=(clipping_samples / total_samples * 100.0) if total_samples else 0.0,
                queue_overflows=queue_overflows,
                sample_rate=sample_rate,
                device_sample_rate=device_sample_rate,
                vad_engine=vad_engine,
                vad_frame_samples=vad_frame_samples,
                resampler_used=resampler_used,
                noise_suppression_applied=False,
                post_filter_rms=avg_rms,
                snr_estimate_db=0.0,
            )
            if fallback_audio:
                final_fallback_threshold = max(
                    self.energy_threshold * 0.55,
                    noise_floor * self.config.speech_start_ratio,
                )
                fallback = sanitize_audio_for_stt(self._np.concatenate(list(fallback_audio)), self._np, remove_dc=False)
                if (
                    max_fallback_speech_frames
                    >= max(
                        int(self.config.speech_start_frames),
                        int(self.config.fallback_speech_frames),
                    )
                    and max_fallback_level >= final_fallback_threshold
                ):
                    yield fallback
            return

        raw_captured = sanitize_audio_for_stt(self._np.concatenate(frames), self._np, remove_dc=False)
        recorded_duration = float(raw_captured.size) / float(sample_rate)
        raw_rms = float(self._np.sqrt(self._np.mean(raw_captured**2))) if raw_captured.size else 0.0
        snr_db = (
            float(10.0 * self._np.log10((raw_rms * raw_rms + 1e-12) / (noise_floor * noise_floor + 1e-12)))
            if raw_captured.size
            else 0.0
        )

        noise_suppression_applied = False
        captured = raw_captured
        if noise_suppression_enabled and noise_psd is not None and raw_captured.size >= 512:
            captured = suppress_open_room_noise(
                raw_captured,
                noise_psd,
                sample_rate=sample_rate,
                floor=float(getattr(self.config, "noise_suppression_floor", 0.30)),
                oversub=float(getattr(self.config, "noise_suppression_oversub", 0.85)),
                highpass_hz=float(getattr(self.config, "highpass_hz", 70.0)),
                np_module=self._np,
            )
            noise_suppression_applied = True

        post_filter_rms = float(self._np.sqrt(self._np.mean(captured**2))) if captured.size else 0.0
        self.last_diagnostics = AudioCaptureDiagnostics(
            speech_started_at=started_at,
            speech_ended_at=speech_ended_at or time.monotonic(),
            recorded_duration_seconds=recorded_duration,
            pre_roll_seconds=min(self.config.pre_roll_seconds, recorded_duration),
            post_roll_seconds=max(0.0, (speech_ended_at or time.monotonic()) - last_voice_at),
            rms=raw_rms,
            noise_floor=noise_floor,
            clipping_percentage=(clipping_samples / total_samples * 100.0) if total_samples else 0.0,
            queue_overflows=queue_overflows,
            sample_rate=sample_rate,
            device_sample_rate=device_sample_rate,
            vad_engine=vad_engine,
            vad_frame_samples=vad_frame_samples,
            resampler_used=resampler_used,
            noise_suppression_applied=noise_suppression_applied,
            post_filter_rms=post_filter_rms,
            snr_estimate_db=snr_db,
        )
        yield captured

    def _calibrate_noise(self, audio_queue: queue.Queue[object]) -> None:
        levels = []
        deadline = time.monotonic() + self.config.calibration_seconds
        while time.monotonic() < deadline:
            try:
                frame = audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            levels.append(float(self._np.sqrt(self._np.mean(frame**2))))
        if levels:
            floor = float(self._np.percentile(self._np.array(levels), 65))
            self.energy_threshold = max(self.config.energy_threshold, floor * self.config.speech_start_ratio)

    def calibrate(self, seconds: float = 2.0) -> AudioCaptureDiagnostics:
        audio_queue: queue.Queue[object] = queue.Queue(maxsize=max(8, self.config.audio_queue_blocks))
        block_size = int(self.config.sample_rate * max(0.01, self.config.vad_frame_ms / 1000.0))
        overflows = 0

        def callback(indata, _frames, _time_info, status) -> None:
            nonlocal overflows
            if status:
                return
            try:
                audio_queue.put_nowait(indata.copy())
            except queue.Full:
                overflows += 1

        frames = []
        deadline = time.monotonic() + max(0.25, float(seconds))
        with self._input_stream(
            channels=1,
            samplerate=self.config.sample_rate,
            blocksize=block_size,
            dtype="float32",
            device=self.input_device,
            callback=callback,
        ):
            while time.monotonic() < deadline:
                try:
                    frames.append(audio_queue.get(timeout=0.1)[:, 0])
                except queue.Empty:
                    continue
        audio = self._np.concatenate(frames).astype(self._np.float32) if frames else self._np.array([], dtype=self._np.float32)
        rms = float(self._np.sqrt(self._np.mean(audio**2))) if audio.size else 0.0
        frame_levels = [
            float(self._np.sqrt(self._np.mean(frame**2)))
            for frame in frames
            if frame.size
        ]
        floor = float(self._np.percentile(frame_levels, 65)) if frame_levels else 0.0
        self.energy_threshold = max(self.config.energy_threshold, floor * self.config.speech_start_ratio)
        device_sr = int(getattr(self, "device_sample_rate", self.config.sample_rate))
        diagnostics = AudioCaptureDiagnostics(
            recorded_duration_seconds=float(audio.size) / self.config.sample_rate,
            rms=rms,
            noise_floor=floor,
            clipping_percentage=float(self._np.count_nonzero(self._np.abs(audio) >= 0.98)) / max(1, audio.size) * 100.0,
            queue_overflows=overflows,
            sample_rate=self.config.sample_rate,
            device_sample_rate=device_sr,
            vad_engine=getattr(self.vad, "vad_engine", "energy"),
            vad_frame_samples=int(getattr(self.vad, "window_samples", 512)),
            resampler_used=device_sr != self.config.sample_rate,
            post_filter_rms=rms,
        )
        self.last_diagnostics = diagnostics
        return diagnostics

    def wait_for_speech(
        self,
        stop_event: threading.Event,
        timeout_seconds: float | None = None,
        grace_seconds: float = 0.0,
        required_frames: int = 1,
    ) -> bool:
        audio_queue: queue.Queue[object] = queue.Queue(maxsize=max(8, self.config.audio_queue_blocks))
        sample_rate = self.config.sample_rate
        block_seconds = max(0.01, self.config.vad_frame_ms / 1000.0)
        block_size = int(sample_rate * block_seconds)
        deadline = time.monotonic() + timeout_seconds if timeout_seconds else None
        ignore_until = time.monotonic() + max(0.0, grace_seconds)
        noise_floor = max(self.energy_threshold / 2.0, 0.0006)
        speech_frames = 0

        def callback(indata, _frames, _time_info, status) -> None:
            if not status:
                try:
                    audio_queue.put_nowait(indata.copy())
                except queue.Full:
                    pass

        with self._input_stream(
            channels=1,
            samplerate=sample_rate,
            blocksize=block_size,
            dtype="float32",
            device=self.input_device,
            callback=callback,
        ):
            while not stop_event.is_set():
                if deadline and time.monotonic() >= deadline:
                    return False
                try:
                    frame = audio_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                mono_frame = frame[:, 0]
                level = float(self._np.sqrt(self._np.mean(frame**2)))
                if time.monotonic() < ignore_until:
                    noise_floor = (noise_floor * 0.985) + (level * 0.015)
                    continue
                if self.vad.is_speech(mono_frame, level, noise_floor):
                    speech_frames += 1
                    if speech_frames >= max(1, int(required_frames)):
                        return True
                else:
                    speech_frames = 0
                noise_floor = (noise_floor * 0.985) + (level * 0.015)
        return False

    @contextlib.contextmanager
    def _input_stream(self, **kwargs):
        """Own one PortAudio stream from open through callback quiescence."""
        callback = kwargs.pop("callback", None)
        samplerate = getattr(self, "device_sample_rate", self.config.sample_rate)
        target_sr = self.config.sample_rate

        if samplerate != target_sr and callback is not None:
            orig_cb = callback
            resampler = getattr(self, "_resampler", None)
            if resampler is None or resampler.source_rate != samplerate or resampler.target_rate != target_sr:
                resampler = _AudioResampler(samplerate, target_sr, self._np)
            else:
                resampler.reset()

            def resampled_callback(indata, frames, time_info, status):
                mono = indata[:, 0] if indata.ndim > 1 else indata
                down = resampler.process(mono).reshape(-1, 1)
                orig_cb(down, len(down), time_info, status)

            callback = resampled_callback

        kwargs["samplerate"] = samplerate
        if "blocksize" in kwargs and samplerate != target_sr:
            kwargs["blocksize"] = int(round(kwargs["blocksize"] * (samplerate / target_sr)))

        with _PORTAUDIO_LIFECYCLE_LOCK:
            with self._state_lock:
                if self._closed:
                    raise VoiceDependencyError("Microphone is closed.")
                if self._active_stream is not None:
                    raise VoiceDependencyError("Microphone stream is already active.")
                self._accept_callbacks = True

            wrapped_callback = self._wrap_callback(callback) if callback else None
            stream = None
            try:
                stream = self._sd.InputStream(callback=wrapped_callback, **kwargs)
                with self._state_lock:
                    if self._closed:
                        raise VoiceDependencyError("Microphone closed during stream startup.")
                    self._active_stream = stream
                stream.start()
                yield stream
            finally:
                if stream is not None:
                    self._close_stream_once(stream)
                else:
                    with self._state_lock:
                        self._accept_callbacks = False
                        self._callback_condition.notify_all()

    def _wrap_callback(self, callback):
        def guarded_callback(*args) -> None:
            with self._state_lock:
                if not self._accept_callbacks or self._closed:
                    return
                self._callbacks_active += 1
            try:
                callback(*args)
            finally:
                with self._state_lock:
                    self._callbacks_active -= 1
                    if self._callbacks_active == 0:
                        self._callback_condition.notify_all()

        return guarded_callback

    def _close_stream_once(self, stream) -> None:
        with self._state_lock:
            if self._active_stream is not stream:
                return
            self._active_stream = None
            self._accept_callbacks = False
        try:
            if getattr(stream, "active", False):
                stream.stop()
        finally:
            stream.close()
        with self._state_lock:
            self._callback_condition.wait_for(lambda: self._callbacks_active == 0, timeout=2.0)

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            self._accept_callbacks = False
            stream = self._active_stream
        if stream is not None:
            self._close_stream_once(stream)
        with self._state_lock:
            self._callback_condition.wait_for(lambda: self._callbacks_active == 0, timeout=2.0)


class VoiceActivityDetector:
    """Neural VAD with Silero VAD (ONNX), webrtcvad, and energy fallback."""

    def __init__(self, config: VoiceConfig, np_module) -> None:
        self.config = config
        self._np = np_module
        self._silero_vad = None
        self._webrtcvad = None
        self._silero_buffer = np_module.array([], dtype=np_module.float32)
        self._webrtc_buffer = np_module.array([], dtype=np_module.float32)
        self.last_speech_probability: float | None = None

        try:
            from silero_vad import load_silero_vad

            self._silero_vad = load_silero_vad(onnx=True)
        except Exception:
            self._silero_vad = None

        if self._silero_vad is None:
            try:
                import webrtcvad

                self._webrtcvad = webrtcvad.Vad(max(0, min(3, int(config.vad_aggressiveness))))
            except Exception:
                self._webrtcvad = None

    @property
    def vad_engine(self) -> str:
        if self._silero_vad is not None:
            return "silero"
        if self._webrtcvad is not None:
            return "webrtc"
        return "energy"

    @property
    def window_samples(self) -> int:
        if self._silero_vad is not None:
            return 256 if int(self.config.sample_rate) == 8000 else 512
        if self._webrtcvad is not None:
            return max(1, int(round(self.config.sample_rate * 0.020)))
        return max(1, int(round(self.config.sample_rate * max(0.01, self.config.vad_frame_ms / 1000.0))))

    def is_speech(self, frame, level: float, noise_floor: float) -> bool:
        if self._silero_vad is not None:
            try:
                import torch

                vad_sr = 8000 if int(self.config.sample_rate) == 8000 else 16000
                win_len = 256 if vad_sr == 8000 else 512
                samples = self._np.asarray(frame, dtype=self._np.float32).reshape(-1)
                if self._silero_buffer.size == 0 and samples.size == win_len:
                    tensor = torch.from_numpy(self._np.ascontiguousarray(samples))
                    prob = float(self._silero_vad(tensor, vad_sr))
                    self.last_speech_probability = prob
                    return prob >= float(getattr(self.config, "silero_threshold", 0.45))

                combined = (
                    self._np.concatenate((self._silero_buffer, samples))
                    if self._silero_buffer.size
                    else samples
                )
                if combined.size < win_len:
                    self._silero_buffer = combined
                    return False

                max_prob = 0.0
                offset = 0
                while offset + win_len <= combined.size:
                    chunk = self._np.ascontiguousarray(combined[offset : offset + win_len], dtype=self._np.float32)
                    prob = float(self._silero_vad(torch.from_numpy(chunk), vad_sr))
                    if prob > max_prob:
                        max_prob = prob
                    offset += win_len
                self._silero_buffer = combined[offset:]
                self.last_speech_probability = max_prob
                return max_prob >= float(getattr(self.config, "silero_threshold", 0.45))
            except Exception:
                self.last_speech_probability = None

        if self._webrtcvad is not None:
            try:
                sr = int(self.config.sample_rate)
                subframe_len = max(1, sr // 100)  # Exact 10 ms frame supported by webrtcvad
                samples = self._np.asarray(frame, dtype=self._np.float32).reshape(-1)
                combined = (
                    self._np.concatenate((self._webrtc_buffer, samples))
                    if self._webrtc_buffer.size
                    else samples
                )
                if combined.size < subframe_len:
                    self._webrtc_buffer = combined
                    return False
                speech_hit = False
                offset = 0
                while offset + subframe_len <= combined.size:
                    pcm = self._float32_to_pcm16(combined[offset : offset + subframe_len])
                    if self._webrtcvad.is_speech(pcm, sr):
                        speech_hit = True
                    offset += subframe_len
                self._webrtc_buffer = combined[offset:]
                return speech_hit
            except Exception:
                pass

        dynamic_threshold = max(self.config.energy_threshold, noise_floor * self.config.speech_start_ratio)
        return level >= dynamic_threshold

    def reset(self) -> None:
        self._silero_buffer = self._np.array([], dtype=self._np.float32)
        self._webrtc_buffer = self._np.array([], dtype=self._np.float32)
        self.last_speech_probability = None
        if self._silero_vad is not None:
            try:
                self._silero_vad.reset_states()
            except Exception:
                pass

    def _float32_to_pcm16(self, frame) -> bytes:
        clipped = self._np.clip(frame, -1.0, 1.0)
        return (clipped * 32767).astype(self._np.int16).tobytes()


def _coerce_input_device(device: int | str) -> int | str:
    if isinstance(device, int):
        return device
    text = str(device).strip()
    if text.lstrip("-").isdigit():
        return int(text)
    return text


def list_input_devices(sd_module=None) -> list[dict]:
    sd_module = _sounddevice_module(sd_module)
    raw_devices = sd_module.query_devices()
    devices = []
    for index, device in enumerate(raw_devices):
        max_inputs = int(device.get("max_input_channels") or 0)
        if max_inputs <= 0:
            continue
        devices.append(
            {
                "index": index,
                "name": str(device.get("name") or f"Input {index}"),
                "max_input_channels": max_inputs,
                "default_samplerate": device.get("default_samplerate"),
            }
        )
    return devices


def choose_input_device(sd_module=None, sample_rate: int = 16000) -> int | None:
    sd_module = _sounddevice_module(sd_module)
    devices = list_input_devices(sd_module)
    if not devices:
        return None

    default_index = _default_input_device_index(sd_module)
    if default_index is not None:
        for device in devices:
            if (
                device["index"] == default_index
                and _device_score(device["name"], is_default=True) >= 0
                and _input_device_supports(sd_module, device["index"], sample_rate)
            ):
                return default_index

    compatible = [
        device for device in devices
        if _input_device_supports(sd_module, device["index"], sample_rate)
    ]
    if not compatible:
        return None
    ranked = sorted(
        compatible,
        key=lambda device: (
            _device_score(device["name"], is_default=device["index"] == default_index),
            -int(device["index"]),
        ),
        reverse=True,
    )
    return int(ranked[0]["index"])


def _input_device_supports(sd_module, device: int | str, sample_rate: int) -> bool:
    """Check the exact mono format BEN opens, without starting a stream."""
    checker = getattr(sd_module, "check_input_settings", None)
    if not callable(checker):
        return True
    try:
        checker(device=device, channels=1, samplerate=sample_rate, dtype="float32")
    except Exception:
        return False
    return True


def _default_input_device_index(sd_module) -> int | None:
    try:
        default_device = sd_module.default.device
    except Exception:
        return None
    try:
        index = default_device[0]
    except (TypeError, IndexError, KeyError):
        index = default_device
    try:
        return int(index)
    except (TypeError, ValueError):
        return None


def _device_score(name: str, is_default: bool = False) -> int:
    lowered = str(name or "").lower()
    score = 30 if is_default else 0
    if "usb" in lowered:
        score += 25
    if any(h in lowered for h in ("headset", "headphone", "earphone", "hands-free", "handsfree")):
        score += 20
    if "microphone" in lowered or "mic" in lowered:
        score += 10
    if "array" in lowered:
        score += 5
    if "realtek" in lowered:
        score += 5

    avoided_terms = (
        "stereo mix",
        "what u hear",
        "wave out",
        "loopback",
        "output",
        "speaker",
        "mapper",
    )
    for term in avoided_terms:
        if term in lowered:
            score -= 50
    return score


def is_headphone_device(name: str) -> bool:
    """Return True if device name suggests a headset, headphone, earphone, or bluetooth/USB mic."""
    lowered = str(name or "").lower()
    headphone_indicators = (
        "headset",
        "headphone",
        "headphones",
        "earphone",
        "earphones",
        "earbud",
        "earbuds",
        "airpod",
        "airpods",
        "buds",
        "hands-free",
        "handsfree",
        "bluetooth",
        "wireless",
        "usb audio",
    )
    return any(indicator in lowered for indicator in headphone_indicators)


def detect_audio_environment(sd_module=None, device_index: int | str | None = None) -> str:
    """Identify whether the active microphone environment is a headset or open room."""
    try:
        sd_module = _sounddevice_module(sd_module)
        if device_index is None:
            device_index = _default_input_device_index(sd_module)
        if device_index is not None:
            try:
                info = sd_module.query_devices(device_index)
            except (TypeError, ValueError):
                raw = sd_module.query_devices()
                info = raw[int(device_index)] if isinstance(raw, list) and int(device_index) < len(raw) else {}
            dev_name = str(info.get("name") or "")
            if is_headphone_device(dev_name):
                return AudioEnvironment.HEADSET
    except Exception:
        pass
    return AudioEnvironment.OPEN_ROOM


def format_input_devices(sd_module=None) -> str:
    sd_module = _sounddevice_module(sd_module)
    devices = list_input_devices(sd_module)
    if not devices:
        return "No microphone input devices found."
    default_index = _default_input_device_index(sd_module)
    selected_index = choose_input_device(sd_module)
    lines = ["Available microphone inputs:"]
    for device in devices:
        labels = []
        if device["index"] == default_index:
            labels.append("Windows default")
        if device["index"] == selected_index:
            labels.append("Ben auto")
        suffix = f" ({', '.join(labels)})" if labels else ""
        rate = device.get("default_samplerate")
        rate_text = f", {round(float(rate))} Hz" if rate else ""
        lines.append(
            f"  {device['index']}: {device['name']} "
            f"({device['max_input_channels']} ch{rate_text}){suffix}"
        )
    return "\n".join(lines)


def _sounddevice_module(sd_module=None):
    if sd_module is not None:
        return sd_module
    try:
        import sounddevice as sd_module
    except ImportError as exc:
        raise VoiceDependencyError(
            "Install voice dependencies first: pip install -e .[voice]"
        ) from exc
    return sd_module


class TextToSpeech:
    def __init__(self, rate: int = 175, volume: float = 1.0) -> None:
        self.rate = rate
        self.volume = max(0.0, min(1.0, volume))
        self._engine = None
        self._process: subprocess.Popen | None = None
        self._lock = threading.RLock()
        self._closed = False
        if platform.system().lower() == "windows":
            return
        try:
            import pyttsx3
        except ImportError as exc:
            raise VoiceDependencyError(
                "Install text-to-speech dependency first: pip install pyttsx3"
            ) from exc
        self._engine = pyttsx3.init()
        self._engine.setProperty("rate", rate)
        self._engine.setProperty("volume", self.volume)

    def say(self, text: str) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("Text-to-speech is closed.")
        if platform.system().lower() == "windows":
            self._say_windows_sapi(text)
            return
        if self._engine is None:
            raise VoiceDependencyError("Text-to-speech engine is not available.")
        self._engine.say(text)
        self._engine.runAndWait()

    def stop(self) -> None:
        with self._lock:
            process = self._process
            self._process = None
        if process and process.poll() is None:
            try:
                process.terminate()
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self.stop()
        if self._engine is not None:
            try:
                self._engine.stop()
            except Exception:
                pass

    def _say_windows_sapi(self, text: str) -> None:
        clean_text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", str(text or ""))
        clean_text = " ".join(clean_text.split())
        ps_text = clean_text.replace("'", "''")
        sapi_rate = max(-10, min(10, round((self.rate - 175) / 20)))
        sapi_volume = max(0, min(100, round(self.volume * 100)))
        script = (
            "$ProgressPreference = 'SilentlyContinue';"
            "Add-Type -AssemblyName System.Speech;"
            "$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
            f"$speaker.Rate = {sapi_rate};"
            f"$speaker.Volume = {sapi_volume};"
            f"$speaker.Speak('{ps_text}');"
            "$speaker.Dispose();"
        )
        encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
        process = subprocess.Popen(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-EncodedCommand", encoded],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with self._lock:
            self._process = process
        try:
            process.wait(timeout=30)
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, process.args)
        finally:
            with self._lock:
                if self._process is process:
                    self._process = None


class SafeSpeaker:
    def __init__(self, tts: TextToSpeech, logger=None) -> None:
        self.tts = tts
        self.logger = logger
        self.is_speaking = False
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._say_lock = threading.RLock()
        self._state_lock = threading.RLock()
        self._closed = False

    def say(self, text: str) -> bool:
        if not text:
            return True
        with self._say_lock:
            with self._state_lock:
                if self._closed:
                    return False
                self._stop_event.clear()
                self.is_speaking = True
            try:
                self.tts.say(text)
                return True
            except KeyboardInterrupt:
                if self.logger:
                    self.logger.info("TTS interrupted")
                return False
            except Exception as exc:
                if self.logger:
                    self.logger.info("TTS failed: %s", exc)
                return False
            finally:
                with self._state_lock:
                    self.is_speaking = False

    def say_async(self, text: str) -> threading.Thread | None:
        if not text:
            return None
        self.stop()
        self.wait()
        with self._state_lock:
            if self._closed:
                return None
        thread = threading.Thread(target=self.say, args=(text,), name="ben-tts-async", daemon=False)
        self._thread = thread
        thread.start()
        return thread

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self.tts.stop()
        except AttributeError:
            pass
        except Exception as exc:
            if self.logger:
                self.logger.info("TTS stop failed: %s", exc)

    def wait(self, timeout: float | None = None) -> None:
        thread = self._thread
        if thread and thread is not threading.current_thread() and thread.is_alive():
            thread.join(timeout=timeout)

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
        self.stop()
        self.wait()
        close = getattr(self.tts, "close", None)
        if close:
            close()


@dataclass
class _SpeechTask:
    chunks: list[str]
    done: threading.Event
    success: bool = False


class OrderedSpeechQueue:
    """One long-lived ordered TTS worker with sentence chunking and retry."""

    def __init__(self, speaker: SafeSpeaker, logger=None, max_chunk_chars: int = 280) -> None:
        self.speaker = speaker
        self.logger = logger
        self.max_chunk_chars = max(80, max_chunk_chars)
        self._queue: queue.Queue[_SpeechTask | None] = queue.Queue()
        self._state_lock = threading.RLock()
        self._closed = False
        self._worker = threading.Thread(target=self._run, name="ben-tts", daemon=False)
        self._worker.start()

    def speak(self, text: str, timeout: float | None = None) -> bool:
        task = self.enqueue(text)
        if task is None:
            return True
        task.done.wait(timeout)
        return task.done.is_set() and task.success

    def enqueue(self, text: str) -> _SpeechTask | None:
        chunks = split_speech_chunks(sanitize_speech(text), self.max_chunk_chars)
        if not chunks:
            return None
        task = _SpeechTask(chunks=chunks, done=threading.Event())
        with self._state_lock:
            if self._closed:
                raise RuntimeError("Speech queue is closed.")
            self._queue.put(task)
        return task

    def cancel_current(self, transcript: str) -> bool:
        if not is_stop_speech_command(transcript):
            return False
        self.speaker.stop()
        return True

    def close(self, drain: bool = True) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            if not drain:
                self.speaker.stop()
                self._discard_pending()
            self._queue.put(None)
        if self._worker is not threading.current_thread():
            self._worker.join()

    def _discard_pending(self) -> None:
        while True:
            try:
                task = self._queue.get_nowait()
            except queue.Empty:
                return
            if task is not None:
                task.success = False
                task.done.set()
            self._queue.task_done()

    def _run(self) -> None:
        while True:
            task = self._queue.get()
            if task is None:
                self._queue.task_done()
                return
            task.success = True
            try:
                for chunk in task.chunks:
                    if self.speaker.say(chunk):
                        continue
                    if self.logger:
                        self.logger.info("TTS chunk failed; retrying once")
                    if not self.speaker.say(chunk):
                        task.success = False
                        if self.logger:
                            self.logger.info("TTS chunk failed after retry; continuing voice session")
                        break
            except Exception as exc:
                task.success = False
                if self.logger:
                    self.logger.exception("TTS worker recovered from failure: %s", exc)
            finally:
                task.done.set()
                self._queue.task_done()


def split_speech_chunks(text: str, max_chars: int = 280) -> list[str]:
    clean = sanitize_speech(text)
    if not clean:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", clean)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > max_chars:
            words = sentence.split()
            for word in words:
                candidate = f"{current} {word}".strip()
                if current and len(candidate) > max_chars:
                    chunks.append(current)
                    current = word
                else:
                    current = candidate
            continue
        candidate = f"{current} {sentence}".strip()
        if current and len(candidate) > max_chars:
            chunks.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def is_stop_speech_command(text: str) -> bool:
    normalized = " ".join(str(text or "").lower().split())
    return normalized in {
        "ben stop", "stop speaking", "ben stop speaking", "cancel speech",
        "ben cancel speech", "be quiet",
    }


class EarconPlayer:
    def __init__(self, config: VoiceConfig, logger=None) -> None:
        self.config = config
        self.logger = logger
        self._queue: queue.Queue[tuple[int, float, float] | None] = queue.Queue(maxsize=8)
        self._state_lock = threading.RLock()
        self._closed = False
        self._worker: threading.Thread | None = None
        self._np = None
        self._sd = None
        self._winsound = None
        if platform.system().lower() == "windows":
            try:
                import winsound

                self._winsound = winsound
            except Exception:
                return
        else:
            try:
                import numpy as np
                import sounddevice as sd
            except Exception:
                return
            self._np = np
            self._sd = sd
        if config.earcons_enabled:
            self._worker = threading.Thread(target=self._run, name="ben-earcon", daemon=False)
            self._worker.start()

    def wake(self) -> None:
        self.play(self.config.wake_earcon_hz, duration=0.055, volume=0.12)

    def processing(self) -> None:
        self.play(self.config.processing_earcon_hz, duration=0.045, volume=0.10)

    def error(self) -> None:
        self.play(self.config.error_earcon_hz, duration=0.09, volume=0.12)

    def play(self, hz: int, duration: float = 0.05, volume: float = 0.10) -> None:
        if not self.config.earcons_enabled or (self._winsound is None and (self._np is None or self._sd is None)):
            return
        with self._state_lock:
            if self._closed:
                return
            try:
                self._queue.put_nowait((hz, duration, volume))
            except queue.Full:
                pass

    def _play_sync(self, hz: int, duration: float, volume: float) -> None:
        try:
            if self._winsound is not None:
                self._winsound.Beep(max(37, min(32767, int(hz))), max(1, int(duration * 1000)))
                return
            sample_rate = self.config.sample_rate
            count = max(1, int(sample_rate * duration))
            t = self._np.linspace(0, duration, count, False)
            envelope = self._np.linspace(1.0, 0.2, count)
            wave = (self._np.sin(2 * self._np.pi * hz * t) * envelope * volume).astype(self._np.float32)
            with _PORTAUDIO_LIFECYCLE_LOCK:
                self._sd.play(wave, sample_rate, blocking=True)
        except Exception as exc:
            if self.logger:
                self.logger.info("Earcon failed: %s", exc)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                self._play_sync(*item)
            finally:
                self._queue.task_done()

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            worker = self._worker
            if worker is not None:
                self._queue.put(None)
        if worker is not None and worker is not threading.current_thread():
            worker.join()


class BargeInMonitor:
    def __init__(self, mic: Microphone, speaker: SafeSpeaker, logger=None) -> None:
        self.mic = mic
        self.speaker = speaker
        self.logger = logger
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.stop()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="ben-barge-in", daemon=False)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread and thread is not threading.current_thread() and thread.is_alive():
            thread.join(timeout=2.0)

    def _run(self) -> None:
        try:
            if self.mic.wait_for_speech(
                self._stop_event,
                grace_seconds=self.mic.config.barge_in_grace_seconds,
                required_frames=self.mic.config.barge_in_required_frames,
            ):
                if self.speaker.is_speaking:
                    if self.logger:
                        self.logger.info("Barge-in detected; stopping TTS")
                    self.speaker.stop()
        except Exception as exc:
            if self.logger:
                self.logger.info("Barge-in monitor failed: %s", exc)


class VoiceRuntime:
    """Single owner for voice-mode native resources and worker lifetimes."""

    def __init__(
        self,
        config: VoiceConfig,
        logger=None,
        on_audio_level: Callable[[float], None] | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.config = config
        self.logger = logger
        self._on_audio_level = on_audio_level
        self._stop_event = stop_event
        self.mic: Microphone | None = None
        self.stt: SpeechToText | None = None
        self.speaker: SafeSpeaker | None = None
        self.speech_queue: OrderedSpeechQueue | None = None
        self.earcons: EarconPlayer | None = None
        self._state_lock = threading.RLock()
        self._started = False
        self._closed = False

    def start(self) -> "VoiceRuntime":
        with self._state_lock:
            if self._closed:
                raise RuntimeError("Voice runtime is closed.")
            if self._started:
                return self
        try:
            self._log("Voice startup: opening microphone owner")
            self.mic = Microphone(self.config)
            self._log("Voice startup: loading one faster-whisper model")
            self.stt = SpeechToText(self.config)
            self._log("Voice startup: creating ordered TTS worker")
            tts = TextToSpeech(rate=self.config.tts_rate, volume=self.config.tts_volume)
            self.speaker = SafeSpeaker(tts, logger=self.logger)
            self.speech_queue = OrderedSpeechQueue(self.speaker, logger=self.logger)
            self.earcons = EarconPlayer(self.config, logger=self.logger)
            if self.mic is not None:
                self.mic._is_speaking_fn = lambda: getattr(self.speaker, "is_speaking", False)
                if self._on_audio_level is not None:
                    self.mic._on_audio_level = self._on_audio_level
                if self._stop_event is not None:
                    self.mic._stop_event = self._stop_event
        except BaseException:
            self.close(drain_speech=False)
            raise
        with self._state_lock:
            self._started = True
        return self

    def replace_microphone(self) -> Microphone:
        self._refresh_audio_devices()
        replacement = Microphone(self.config, is_speaking_fn=lambda: getattr(self.speaker, "is_speaking", False))
        if getattr(self, "_on_audio_level", None) is not None:
            replacement._on_audio_level = self._on_audio_level
        if getattr(self, "_stop_event", None) is not None:
            replacement._stop_event = self._stop_event
        with self._state_lock:
            if self._closed:
                _close_if_supported(replacement)
                raise RuntimeError("Voice runtime is closed.")
            previous = self.mic
            self.mic = replacement
        _close_if_supported(previous)
        return replacement

    def _refresh_audio_devices(self) -> None:
        try:
            import sounddevice as sd

            sd.stop()
            terminate = getattr(sd, "_terminate", None)
            initialize = getattr(sd, "_initialize", None)
            if callable(terminate) and callable(initialize):
                terminate()
                initialize()
            self._log("Microphone reconnect: refreshed audio device inventory")
        except Exception as exc:
            self._log(f"Microphone reconnect: device refresh skipped: {exc}")

    def close(self, drain_speech: bool = True) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            mic = self.mic
            earcons = self.earcons
            speech_queue = self.speech_queue
            speaker = self.speaker
            stt = self.stt

        self._log("Voice shutdown: stopping microphone")
        self._close_resource("microphone", mic)
        self._log("Voice shutdown: joining earcon worker")
        self._close_resource("earcon worker", earcons)
        self._log("Voice shutdown: draining speech queue")
        if speech_queue is not None:
            try:
                speech_queue.close(drain=drain_speech)
            except Exception as exc:
                self._log(f"Voice shutdown: speech queue close failed: {exc}")
        self._log("Voice shutdown: closing TTS")
        self._close_resource("TTS", speaker)
        self._log("Voice shutdown: releasing STT model")
        self._close_resource("STT model", stt)
        self._log("Voice shutdown: native resources closed")

    def _log(self, message: str) -> None:
        if self.logger:
            self.logger.info(message)

    def _close_resource(self, name: str, resource) -> None:
        try:
            _close_if_supported(resource)
        except Exception as exc:
            self._log(f"Voice shutdown: {name} close failed: {exc}")


def _close_if_supported(resource) -> None:
    if resource is None:
        return
    close = getattr(resource, "close", None)
    if close:
        close()


def run_voice_loop(
    handle_text: Callable[[str], str | tuple[str, bool]],
    config: VoiceConfig | None = None,
    wake_word: str | None = "ben",
    logger=None,
    startup_greeting: str | None = None,
    hud=None,
    dialogue_answer_expected: Callable[[], bool | str] | None = None,
    stop_event: threading.Event | None = None,
    on_audio_level: Callable[[float], None] | None = None,
    on_runtime_ready: Callable[[VoiceRuntime], None] | None = None,
    on_user_speech: Callable[[str], None] | None = None,
    on_assistant_reply: Callable[[str, AssistantResponse], None] | None = None,
    tts_enabled: bool = True,
) -> str:
    config = config or VoiceConfig()
    runtime = VoiceRuntime(
        config,
        logger=logger,
        on_audio_level=on_audio_level,
        stop_event=stop_event,
    )
    try:
        runtime.start()
        mic = runtime.mic
        stt = runtime.stt
        speaker = runtime.speaker
        speech_queue = runtime.speech_queue
        earcons = runtime.earcons
        assert mic is not None and stt is not None and speaker is not None
        assert speech_queue is not None and earcons is not None
        if config.calibration_seconds > 0 and hasattr(mic, "calibrate"):
            calibration = mic.calibrate(config.calibration_seconds)
            if logger:
                logger.info(
                    "Microphone calibrated: noise=%.6f threshold=%.6f",
                    calibration.noise_floor,
                    mic.energy_threshold,
                )
        if on_runtime_ready is not None:
            on_runtime_ready(runtime)
    except VoiceDependencyError as exc:
        if logger:
            logger.info("Voice startup dependency failure: %s", exc)
            logger.info("Voice session exit reason: STARTUP_FAILURE")
        print(f"Voice mode could not start: {exc}")
        return "STARTUP_FAILURE"
    except Exception as exc:
        if logger:
            logger.info("Voice startup failed: %s", exc)
            logger.info("Voice session exit reason: STARTUP_FAILURE")
        print(f"Voice mode could not start: {exc}")
        return "STARTUP_FAILURE"

    state = VoiceStateMachine(hud=hud, logger=logger)
    deduplicator = TranscriptDeduplicator(config.duplicate_window_seconds)
    greeting = startup_greeting or "Ben online. Systems are ready. Tell me what you need."
    try:
        print("Ben voice mode. Say 'Ben stop listening' or press Ctrl+C to exit.")
        print(f"Ben: {greeting}")
        state.set(VoiceState.SPEAKING, greeting, "Voice")
        if tts_enabled:
            speech_queue.speak(greeting)
        last_unclear_at = 0.0
        consecutive_no_speech = 0
        reconnects = 0
        follow_up_until = 0.0
        last_spoken_text = greeting
        while True:
            if stop_event is not None and stop_event.is_set():
                return "USER_REQUESTED_STOP"
            print("Listening...")
            state.set(VoiceState.LISTENING, "Listening", "Voice")
            try:
                listen_started = time.monotonic()
                audio = mic.listen_once()
                if stop_event is not None and stop_event.is_set():
                    return "USER_REQUESTED_STOP"
            except Exception as exc:
                if logger:
                    logger.info("Microphone listen failed: %s", exc)
                reconnects += 1
                state.set(VoiceState.ERROR_RECOVERY, "Microphone reconnect", "Voice")
                if reconnects > config.microphone_reconnect_attempts:
                    reply = "The microphone disconnected. I'm reconnecting."
                    print(f"Ben: {reply}")
                    speaker.say(reply)
                    try:
                        mic = runtime.replace_microphone()
                        reconnects = 0
                    except Exception as reconnect_exc:
                        if logger:
                            logger.info("Microphone reconnect failed: %s", reconnect_exc)
                backoff = min(5.0, 0.5 * (2 ** min(reconnects, 3)))
                if logger:
                    logger.info("Microphone recovery backoff: %.1f seconds", backoff)
                time.sleep(backoff)
                continue
            reconnects = 0

            transcription = None
            try:
                state.set(VoiceState.TRANSCRIBING, "Transcribing", "Voice")
                transcribe_started = time.monotonic()
                if hasattr(stt, "transcribe_detailed"):
                    transcription = stt.transcribe_detailed(audio, allow_second_pass=True)
                    text = transcription.text
                else:
                    transcription = None
                    text = stt.transcribe(audio)
            except Exception as exc:
                if logger:
                    logger.info("Speech recognition failed: %s", exc)
                text = ""
            if logger:
                capture = getattr(mic, "last_diagnostics", None)
                if capture and config.debug_voice:
                    logger.info(
                        "Voice capture: speech_start=%s speech_end=%s duration=%.3fs pre_roll=%.3fs "
                        "post_roll=%.3fs rms=%.6f post_rms=%.6f noise=%.6f snr_db=%.1f vad=%s(%d) "
                        "device_sr=%d target_sr=%d resampled=%s noise_suppressed=%s "
                        "clipping=%.4f%% queue_overflows=%s",
                        capture.speech_started_at,
                        capture.speech_ended_at,
                        capture.recorded_duration_seconds,
                        capture.pre_roll_seconds,
                        capture.post_roll_seconds,
                        capture.rms,
                        getattr(capture, "post_filter_rms", capture.rms),
                        capture.noise_floor,
                        getattr(capture, "snr_estimate_db", 0.0),
                        getattr(capture, "vad_engine", "unknown"),
                        getattr(capture, "vad_frame_samples", 0),
                        getattr(capture, "device_sample_rate", capture.sample_rate),
                        capture.sample_rate,
                        getattr(capture, "resampler_used", False),
                        getattr(capture, "noise_suppression_applied", False),
                        capture.clipping_percentage,
                        capture.queue_overflows,
                    )
                if transcription:
                    logger.info(
                        "STT result: raw=%r avg_logprob=%.3f no_speech=%.3f second_pass=%s duration_ms=%.1f",
                        transcription.text,
                        transcription.average_log_probability,
                        transcription.no_speech_probability,
                        transcription.second_pass_used,
                        transcription.duration_ms,
                    )
                if config.debug_voice:
                    logger.info(
                    "Voice timing: listen_ms=%.1f transcribe_ms=%.1f",
                    (transcribe_started - listen_started) * 1000.0,
                    (time.monotonic() - transcribe_started) * 1000.0,
                    )
            persistent_follow_up = False
            booking_reply_context = ""
            if dialogue_answer_expected is not None:
                try:
                    expected_value = dialogue_answer_expected()
                    persistent_follow_up = bool(expected_value)
                    if isinstance(expected_value, str):
                        booking_reply_context = expected_value
                except Exception as exc:
                    if logger:
                        logger.info("Dialogue-state check failed safely: %s", exc)
            rejection = reject_unreliable_transcript(
                text,
                transcription,
                wake_word=wake_word,
                follow_up_expected=persistent_follow_up or time.monotonic() <= follow_up_until,
                booking_follow_up_expected=persistent_follow_up,
                booking_reply_context=booking_reply_context,
                last_spoken_text=last_spoken_text,
            )
            if rejection:
                if logger:
                    logger.info("Rejected unreliable STT transcript: reason=%s text=%r", rejection, text)
                text = ""
            if not text:
                consecutive_no_speech += 1
                if logger:
                    logger.info("No speech detected")
                continue

            if persistent_follow_up:
                normalized_reply = normalize_expected_booking_reply(text)
                if normalized_reply != text and logger:
                    logger.info("Normalized expected booking reply: %r -> %r", text, normalized_reply)
                text = normalized_reply

            consecutive_no_speech = 0
            if speaker.is_speaking:
                if speech_queue.cancel_current(text):
                    if logger:
                        logger.info("TTS cancelled by explicit spoken interruption")
                    print("Ben: Speech stopped.")
                    state.set(VoiceState.IDLE, "Speech stopped", "Voice")
                elif logger:
                    logger.info("Transcript ignored during TTS echo-protection window")
                continue
            if deduplicator.is_duplicate(text):
                if logger:
                    logger.info("Duplicate transcript ignored: %s", text)
                continue
            earcons.wake()
            print(f"You: {text}")
            if on_user_speech is not None:
                try:
                    on_user_speech(text)
                except Exception:
                    pass
            if hud:
                try:
                    hud.log(f'heard: "{text}"', "info", "Voice")
                except Exception as exc:
                    if logger:
                        logger.info("HUD log failure ignored: %s", exc)
            state.set(VoiceState.ROUTING, text, "Router")
            earcons.processing()
            try:
                route_started = time.monotonic()
                result = handle_text(text)
            except Exception as exc:
                if logger:
                    logger.exception("Voice command handling failed: %s", exc)
                reply = "I hit an internal error, but I'm still listening."
                print(f"Ben: {reply}")
                state.set(VoiceState.ERROR_RECOVERY, reply, "Ben")
                if tts_enabled:
                    speech_queue.speak(reply)
                continue
            if config.debug_voice and logger:
                logger.info("Voice timing: route_ms=%.1f", (time.monotonic() - route_started) * 1000.0)
            if isinstance(result, tuple):
                reply, should_exit = result
            else:
                reply, should_exit = result, False
            response = _coerce_voice_response(reply)
            if bool(getattr(reply, "confirmation_required", False)) or response.display_text.endswith("?"):
                follow_up_until = time.monotonic() + config.follow_up_window_seconds
            else:
                follow_up_until = 0.0
            if response.display_text:
                hud_state = "clarify" if response.display_text.endswith("?") else "error" if response.response_type == ResponseType.ERROR or _looks_like_error(response.display_text) else "speaking"
                state.set(VoiceState.WAITING_FOR_CLARIFICATION if hud_state == "clarify" else VoiceState.ERROR_RECOVERY if hud_state == "error" else VoiceState.SPEAKING, response.display_text, "Ben")
                print(f"Ben: {response.display_text}")
                if on_assistant_reply is not None:
                    try:
                        on_assistant_reply(text, response)
                    except Exception:
                        pass
                if _looks_like_error(response.display_text):
                    earcons.error()
                if tts_enabled and response.should_speak and response.speech_text:
                    if logger:
                        logger.info("TTS playback starting: response_type=%s chunks=%s", response.response_type.value, len(split_speech_chunks(response.speech_text)))
                    speech_queue.enqueue(response.speech_text)
                    last_spoken_text = response.speech_text
            else:
                state.set(VoiceState.EXECUTING, text, "Action")
            if should_exit:
                if logger:
                    logger.info("Voice session exit reason: USER_REQUESTED_STOP")
                return "USER_REQUESTED_STOP"
    except KeyboardInterrupt:
        reply = "Voice mode stopped."
        print(f"\nBen: {reply}")
        if hud:
            state.set(VoiceState.IDLE, reply, "Ben")
        if logger:
            logger.info("Voice session exit reason: CTRL_C")
        return "CTRL_C"
    except Exception as exc:
        if logger:
            logger.exception("Voice loop recovered from an unexpected failure: %s", exc)
            logger.info("Voice session exit reason: INTERNAL_FATAL_ERROR")
        return "INTERNAL_FATAL_ERROR"
    finally:
        runtime.close(drain_speech=not bool(stop_event is not None and stop_event.is_set()))


class VoiceStateMachine:
    def __init__(self, hud=None, logger=None) -> None:
        self.state = VoiceState.IDLE
        self.hud = hud
        self.logger = logger
        self._lock = threading.Lock()

    def set(self, state: VoiceState, text: str = "", module: str = "Voice") -> None:
        with self._lock:
            previous = self.state
            self.state = state
        if self.logger:
            self.logger.info("Voice state: %s -> %s", previous.value, state.value)
        if self.hud:
            hud_state = {
                VoiceState.TRANSCRIBING: "processing",
                VoiceState.ROUTING: "processing",
                VoiceState.WAITING_FOR_CONFIRMATION: "clarify",
                VoiceState.WAITING_FOR_CLARIFICATION: "clarify",
                VoiceState.ERROR_RECOVERY: "error",
            }.get(state, state.value)
            try:
                self.hud.update(hud_state, text, module)
            except Exception as exc:
                if self.logger:
                    self.logger.info("HUD state failure ignored: %s", exc)


def _speak_with_barge_in(
    speaker: SafeSpeaker,
    mic: Microphone,
    text: str,
    config: VoiceConfig,
    logger=None,
) -> None:
    if not text:
        return
    if not config.barge_in_enabled:
        speaker.say(text)
        return
    monitor = BargeInMonitor(mic, speaker, logger=logger)
    monitor.start()
    try:
        thread = speaker.say_async(text)
        if thread:
            thread.join()
    finally:
        monitor.stop()


def _looks_like_error(text: str) -> bool:
    lowered = str(text or "").lower()
    return any(
        phrase in lowered
        for phrase in (
            "couldn't",
            "could not",
            "can't",
            "cannot",
            "didn't",
            "need a brain backend",
            "failed",
        )
    )


def _coerce_voice_response(value) -> AssistantResponse:
    if isinstance(value, AssistantResponse):
        return value
    if hasattr(value, "assistant_response"):
        return value.assistant_response()
    text = str(value or "")
    return AssistantResponse(
        display_text=text,
        speech_text=text,
        should_speak=bool(text),
        response_type=ResponseType.ERROR if _looks_like_error(text) else ResponseType.CONVERSATION,
    )
