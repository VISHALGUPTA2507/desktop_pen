"""Stage 5 unit tests for VoiceManager, half-duplex audio, cancellation, and unload."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from nexa.core.config import VoiceConfig
from nexa.core.exceptions import PermissionDeniedError, SynthesisError, VoiceError
from nexa.voice.base import AudioDeviceInfo, AudioSynthesisResult, RecordedAudio
from nexa.voice.manager import VoiceManager


class _FakeCapture:
    def __init__(self, *, silent: bool = False) -> None:
        self.silent = silent
        self.active = False
        self.cancelled = False
        self.closed = False

    def list_input_devices(self) -> list[AudioDeviceInfo]:
        return [AudioDeviceInfo(0, "Fake Mic", 1, 16000)]

    def start(
        self,
        *,
        device_index: int | None = None,
        sample_rate: int = 16000,
        on_level: Callable[[float], None] | None = None,
        **_kwargs: object,
    ) -> None:
        self.active = True
        self.cancelled = False
        if on_level is not None:
            on_level(0.25)

    def stop(self) -> RecordedAudio:
        self.active = False
        if self.silent:
            return RecordedAudio(b"\x00\x00" * 8000, 16000, 1, 0.5, 0.001, 0.001)
        pcm = (np.ones(8000, dtype=np.int16) * 2000).tobytes()
        return RecordedAudio(pcm, 16000, 1, 0.5, 0.2, 0.2)

    def cancel(self) -> None:
        self.active = False
        self.cancelled = True

    def close(self) -> None:
        self.closed = True


class _FakePlayer:
    def __init__(self, *, block_until_stop: bool = False) -> None:
        self.played: list[AudioSynthesisResult] = []
        self.stopped = False
        self.closed = False
        self.block_until_stop = block_until_stop
        self.playing_started = threading.Event()

    def play_pcm(
        self,
        audio: AudioSynthesisResult,
        cancel_event: threading.Event | None = None,
    ) -> None:
        self.played.append(audio)
        self.playing_started.set()
        if self.block_until_stop:
            while not self.stopped and (cancel_event is None or not cancel_event.is_set()):
                time.sleep(0.02)

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


class _FakeSTT:
    def __init__(self, text: str = "Hello NEXA") -> None:
        self.text = text
        self.loaded = False
        self.calls = 0

    @property
    def engine_name(self) -> str:
        return "fake_stt"

    @property
    def is_loaded(self) -> bool:
        return self.loaded

    def load(self) -> None:
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False

    def transcribe(
        self,
        audio: RecordedAudio,
        *,
        language: str = "en",
        cancel_event: threading.Event | None = None,
    ) -> str:
        self.loaded = True
        self.calls += 1
        return self.text


class _FakeTTS:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.loaded = False
        self.synthesized: list[str] = []

    @property
    def engine_name(self) -> str:
        return "fake_tts"

    @property
    def is_loaded(self) -> bool:
        return self.loaded

    def load(self) -> None:
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False

    def list_voices(self) -> list[str]:
        return ["en_US-lessac-medium"]

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float = 1.0,
        cancel_event: threading.Event | None = None,
    ) -> AudioSynthesisResult:
        if self.fail:
            raise SynthesisError("primary failed")
        self.loaded = True
        self.synthesized.append(text)
        return AudioSynthesisResult(pcm_int16=b"\x01\x00" * 500, sample_rate=22050)


def test_voice_manager_requires_explicit_mic_action_and_rejects_silence(tmp_path: Path) -> None:
    cfg = VoiceConfig(models_dir=tmp_path / "models")
    stt = _FakeSTT()
    vm = VoiceManager(
        cfg,
        capture=_FakeCapture(silent=True),
        player=_FakePlayer(),
        stt_engine=stt,
        tts_engine=_FakeTTS(),
        fallback_tts_engine=_FakeTTS(),
    )

    with pytest.raises(PermissionDeniedError):
        vm.start_recording(explicit_user_action=False)

    vm.start_recording(explicit_user_action=True)
    rec = vm.stop_recording()
    assert vm.transcribe_audio(rec) == ""
    assert stt.calls == 0  # silence gate prevented wasted STT call
    vm.shutdown()


def test_voice_manager_half_duplex_stops_speech_on_mic_start(tmp_path: Path) -> None:
    cfg = VoiceConfig(models_dir=tmp_path / "models")
    player = _FakePlayer(block_until_stop=True)
    tts = _FakeTTS()
    capture = _FakeCapture()
    vm = VoiceManager(
        cfg,
        capture=capture,
        player=player,
        stt_engine=_FakeSTT(),
        tts_engine=tts,
        fallback_tts_engine=_FakeTTS(),
    )

    done = threading.Event()
    vm.begin_speech_session(on_finished=done.set)
    vm.enqueue_speech_sentence("Speaking now.")
    assert player.playing_started.wait(timeout=1.5)
    assert vm.is_speaking is True

    # Cannot begin new speech session while mic is recording; and starting mic stops speech!
    vm.start_recording(explicit_user_action=True)
    assert done.wait(timeout=1.5)
    assert vm.is_speaking is False
    assert player.stopped is True
    assert vm.is_recording is True

    with pytest.raises(VoiceError):
        vm.begin_speech_session()

    vm.cancel_recording()
    assert capture.cancelled is True
    vm.shutdown()


def test_voice_manager_mute_fallback_and_idle_unload(tmp_path: Path) -> None:
    cfg = VoiceConfig(models_dir=tmp_path / "models")
    stt = _FakeSTT("Test prompt")
    primary_tts = _FakeTTS(fail=True)
    fallback_tts = _FakeTTS(fail=False)
    player = _FakePlayer()
    vm = VoiceManager(
        cfg,
        capture=_FakeCapture(silent=False),
        player=player,
        stt_engine=stt,
        tts_engine=primary_tts,
        fallback_tts_engine=fallback_tts,
    )

    vm.start_recording(explicit_user_action=True)
    rec = vm.stop_recording()
    assert vm.transcribe_audio(rec) == "Test prompt"
    assert stt.is_loaded is True

    done = threading.Event()
    vm.begin_speech_session(on_finished=done.set)
    vm.enqueue_speech_sentence("Fallback test.")
    vm.finish_speech_session()
    assert done.wait(timeout=1.5)
    assert fallback_tts.synthesized == ["Fallback test."]
    assert len(player.played) == 1

    # Mute skips playback completely
    vm.set_muted(True)
    done2 = threading.Event()
    vm.begin_speech_session(on_finished=done2.set)
    assert done2.is_set()
    vm.enqueue_speech_sentence("Muted text.")
    assert len(player.played) == 1

    assert vm.unload_idle_models(force=True) is True
    assert stt.is_loaded is False
    assert fallback_tts.is_loaded is False
    vm.shutdown()
