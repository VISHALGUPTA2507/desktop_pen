"""Stage 2 unit tests for audio capture, RMS/silence checks, resampling, and playback."""

from __future__ import annotations

import math
import threading
from typing import Any

import numpy as np
import pytest

from nexa.core.exceptions import MicrophoneUnavailableError
from nexa.voice.audio_capture import (
    SoundDeviceCapture,
    compute_rms_int16,
    is_silence,
    resample_int16_mono,
)
from nexa.voice.audio_playback import SoundDevicePlayer
from nexa.voice.base import AudioSynthesisResult, RecordedAudio


def _make_sine_pcm(freq_hz: float, duration_s: float, rate: int = 16000, amp: float = 0.3) -> bytes:
    count = int(rate * duration_s)
    t = np.arange(count, dtype=np.float32) / rate
    wave = np.sin(2.0 * math.pi * freq_hz * t) * (32767.0 * amp)
    return wave.astype(np.int16).tobytes()


class _FakeInputStream:
    def __init__(self, *, callback: Any, **_kwargs: Any) -> None:
        self.callback = callback
        self.started = False
        self.stopped = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


class _FakeOutputStream:
    def __init__(self, **_kwargs: Any) -> None:
        self.written_frames = 0
        self.aborted = False
        self.stopped = False
        self.closed = False

    def start(self) -> None:
        pass

    def write(self, data: np.ndarray) -> None:
        self.written_frames += len(data)

    def abort(self) -> None:
        self.aborted = True

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


class _FakeSoundDevice:
    def __init__(self, *, with_input: bool = True, out_channels: int = 1) -> None:
        self.with_input = with_input
        self.out_channels = out_channels
        self.last_in_stream: _FakeInputStream | None = None
        self.last_out_stream: _FakeOutputStream | None = None
        self.last_out_kwargs: dict[str, Any] = {}

    def query_devices(self, kind: str | None = None) -> Any:
        if kind == "output":
            return {
                "name": "Fake Speaker",
                "max_output_channels": self.out_channels,
                "default_samplerate": 48000,
            }
        if not self.with_input:
            return [{"name": "Speaker Only", "max_input_channels": 0, "max_output_channels": 2}]
        return [
            {
                "name": "Fake Mic",
                "max_input_channels": 1,
                "max_output_channels": 0,
                "default_samplerate": 16000,
            }
        ]

    def InputStream(self, **kwargs: Any) -> _FakeInputStream:  # noqa: N802
        self.last_in_stream = _FakeInputStream(**kwargs)
        return self.last_in_stream

    def OutputStream(self, **kwargs: Any) -> _FakeOutputStream:  # noqa: N802
        self.last_out_kwargs = kwargs
        self.last_out_stream = _FakeOutputStream(**kwargs)
        return self.last_out_stream


def test_rms_silence_detection_and_resampling() -> None:
    silent_pcm = b"\x00\x00" * 8000
    assert compute_rms_int16(silent_pcm) == 0.0

    speech_pcm = _make_sine_pcm(440.0, 0.5, rate=16000, amp=0.25)
    rms = compute_rms_int16(speech_pcm)
    assert rms > 0.15

    silent_rec = RecordedAudio(silent_pcm, 16000, 1, 0.5, 0.0, 0.0)
    speech_rec = RecordedAudio(speech_pcm, 16000, 1, 0.5, rms, rms)
    assert is_silence(silent_rec) is True
    assert is_silence(speech_rec) is False

    pcm_48k = _make_sine_pcm(440.0, 0.5, rate=48000, amp=0.2)
    downsampled = resample_int16_mono(pcm_48k, 48000, 16000)
    assert abs((len(downsampled) / 2) - 8000) <= 2


def test_sounddevice_capture_records_levels_caps_duration_and_cancels() -> None:
    fake_sd = _FakeSoundDevice(with_input=True)
    levels: list[float] = []
    max_hit = threading.Event()

    capture = SoundDeviceCapture(max_record_seconds=5, sd_module=fake_sd)
    devices = capture.list_input_devices()
    assert len(devices) == 1
    assert devices[0].name == "Fake Mic"

    capture.start(
        device_index=0,
        sample_rate=16000,
        on_level=levels.append,
        on_max_duration=max_hit.set,
    )
    assert fake_sd.last_in_stream is not None
    pcm = np.frombuffer(_make_sine_pcm(300.0, 1.0, rate=16000), dtype=np.int16)
    fake_sd.last_in_stream.callback(pcm, len(pcm), None, None)

    recorded = capture.stop()
    assert recorded.duration_seconds == pytest.approx(1.0, abs=0.02)
    assert recorded.peak_rms > 0.1
    assert len(levels) == 1

    # Verify max duration cap (5 seconds = 80000 frames)
    capture.start(device_index=0, sample_rate=16000, on_max_duration=max_hit.set)
    assert fake_sd.last_in_stream is not None
    long_pcm = np.zeros(96000, dtype=np.int16)
    fake_sd.last_in_stream.callback(long_pcm, len(long_pcm), None, None)
    assert max_hit.is_set()
    capped = capture.stop()
    assert capped.duration_seconds == pytest.approx(5.0, abs=0.01)

    # Verify cancel discards buffers
    capture.start(device_index=0, sample_rate=16000)
    assert fake_sd.last_in_stream is not None
    fake_sd.last_in_stream.callback(pcm, len(pcm), None, None)
    capture.cancel()
    assert capture._chunks == []


def test_sounddevice_capture_raises_when_no_microphone() -> None:
    capture = SoundDeviceCapture(sd_module=_FakeSoundDevice(with_input=False))
    with pytest.raises(MicrophoneUnavailableError):
        capture.start()


def test_sounddevice_player_plays_stereo_and_cancels() -> None:
    fake_sd = _FakeSoundDevice(out_channels=2)
    player = SoundDevicePlayer(sd_module=fake_sd)
    audio = AudioSynthesisResult(
        pcm_int16=_make_sine_pcm(440.0, 0.3, rate=16000), sample_rate=16000
    )

    player.play_pcm(audio)
    assert fake_sd.last_out_kwargs["channels"] == 2
    assert fake_sd.last_out_stream is not None
    assert fake_sd.last_out_stream.written_frames > 4800
    assert fake_sd.last_out_stream.closed is True

    cancel_event = threading.Event()
    cancel_event.set()
    player.play_pcm(audio, cancel_event=cancel_event)
