"""Stage 4 unit tests for SentenceChunker, PiperTTS, and SapiTTS."""

from __future__ import annotations

import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nexa.core.exceptions import SynthesisError
from nexa.voice.sentence_chunker import SentenceChunker, clean_text_for_speech
from nexa.voice.tts_piper import PiperTTS
from nexa.voice.tts_sapi import SapiTTS


@dataclass
class _FakeAudioChunk:
    sample_rate: int
    sample_channels: int
    audio_int16_bytes: bytes


class _FakePiperVoice:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def synthesize(self, text: str, syn_config: Any = None) -> list[_FakeAudioChunk]:
        self.calls.append((text, syn_config))
        pcm = (np.ones(1000, dtype=np.int16) * 200).tobytes()
        return [_FakeAudioChunk(sample_rate=22050, sample_channels=1, audio_int16_bytes=pcm)]


def test_sentence_chunker_splits_stream_and_cleans_markdown() -> None:
    assert clean_text_for_speech("**Hello** `NEXA`!") == "Hello NEXA!"

    chunker = SentenceChunker(min_chunk_chars=12)
    out: list[str] = []
    for token in ["**Hi** ", "there, ", "Vishal. ", "How are ", "you today? ", "Let's go"]:
        out.extend(chunker.push(token))
    out.extend(chunker.flush())

    assert out == ["Hi there, Vishal.", "How are you today?", "Let's go"]


def test_piper_tts_lazy_loads_downloads_and_synthesizes(tmp_path: Path) -> None:
    downloaded: list[str] = []
    loaded_voices: list[_FakePiperVoice] = []

    def fake_downloader(voice_name: str, tts_dir: Path) -> str:
        downloaded.append(voice_name)
        onnx = tts_dir / f"{voice_name}.onnx"
        cfg = tts_dir / f"{voice_name}.onnx.json"
        onnx.write_bytes(b"fake-onnx")
        cfg.write_text("{}", encoding="utf-8")
        return str(onnx)

    def fake_loader(onnx_path: Path, **_kwargs: Any) -> _FakePiperVoice:
        assert onnx_path.exists()
        voice = _FakePiperVoice()
        loaded_voices.append(voice)
        return voice

    tts = PiperTTS(
        tmp_path / "models",
        default_voice="en_US-lessac-medium",
        voice_loader=fake_loader,
        voice_downloader=fake_downloader,
    )
    assert tts.is_loaded is False

    res = tts.synthesize("Hello from Piper!", speed=1.25)
    assert tts.is_loaded is True
    assert downloaded == ["en_US-lessac-medium"]
    assert res.sample_rate == 22050
    assert len(res.pcm_int16) == 2000
    assert loaded_voices[0].calls[0][1].length_scale == pytest.approx(0.8)

    # Cancel before synthesis returns empty audio cleanly
    cancel_event = threading.Event()
    cancel_event.set()
    cancelled = tts.synthesize("Ignored", cancel_event=cancel_event)
    assert cancelled.pcm_int16 == b""

    tts.unload()
    assert tts.is_loaded is False


def test_piper_tts_raises_synthesis_error_on_failure(tmp_path: Path) -> None:
    def failing_downloader(_voice: str, _dir: Path) -> str:
        raise RuntimeError("network error")

    tts = PiperTTS(tmp_path / "models", voice_downloader=failing_downloader)
    with pytest.raises(SynthesisError):
        tts.synthesize("Fail")


def test_sapi_tts_fallback_with_fake_pyttsx3() -> None:
    @dataclass
    class _FakeVoiceInfo:
        id: str
        name: str

    class _FakeEngine:
        def __init__(self) -> None:
            self.props: dict[str, Any] = {
                "rate": 200,
                "voices": [_FakeVoiceInfo("id1", "Microsoft Zira Desktop")],
            }
            self._out_path: str | None = None

        def getProperty(self, key: str) -> Any:  # noqa: N802
            return self.props.get(key)

        def setProperty(self, key: str, value: Any) -> None:  # noqa: N802
            self.props[key] = value

        def save_to_file(self, _text: str, filename: str) -> None:
            self._out_path = filename

        def runAndWait(self) -> None:  # noqa: N802
            assert self._out_path is not None
            with wave.open(self._out_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(22050)
                wf.writeframes(b"\x01\x00" * 100)

    class _FakePyttsx3:
        def init(self) -> _FakeEngine:
            return _FakeEngine()

    sapi = SapiTTS(pyttsx3_module=_FakePyttsx3())
    assert sapi.list_voices() == ["Microsoft Zira Desktop"]
    res = sapi.synthesize("Hello", voice="Zira", speed=1.1)
    assert res.sample_rate == 22050
    assert len(res.pcm_int16) == 200
