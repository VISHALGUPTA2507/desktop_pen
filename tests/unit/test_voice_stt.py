"""Stage 3 unit tests for FasterWhisperSTT using deterministic offline fakes."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nexa.core.exceptions import TranscriptionError
from nexa.voice.base import RecordedAudio
from nexa.voice.stt_faster_whisper import FasterWhisperSTT


@dataclass
class _FakeSegment:
    text: str


class _FakeWhisperModel:
    def __init__(self, model_name: str, **kwargs: Any) -> None:
        self.model_name = model_name
        self.kwargs = kwargs
        self.calls: list[dict[str, Any]] = []

    def transcribe(self, samples: np.ndarray, **kwargs: Any) -> tuple[list[_FakeSegment], dict]:
        self.calls.append({"samples": samples, "kwargs": kwargs})
        return ([_FakeSegment(" Hello "), _FakeSegment("NEXA ")], {"language": "en"})


def test_faster_whisper_stt_lazy_loads_transcribes_and_unloads(tmp_path: Path) -> None:
    created: list[_FakeWhisperModel] = []

    def factory(model_name: str, **kwargs: Any) -> _FakeWhisperModel:
        inst = _FakeWhisperModel(model_name, **kwargs)
        created.append(inst)
        return inst

    stt = FasterWhisperSTT(tmp_path / "models", model_name="tiny.en", model_factory=factory)
    assert stt.is_loaded is False

    pcm = (np.ones(8000, dtype=np.int16) * 1000).tobytes()
    rec = RecordedAudio(pcm, 16000, 1, 0.5, 0.1, 0.1)

    text = stt.transcribe(rec, language="en")
    assert text == "Hello NEXA"
    assert stt.is_loaded is True
    assert len(created) == 1
    assert created[0].kwargs["device"] == "cpu"
    assert created[0].kwargs["compute_type"] == "int8"

    stt.set_model_name("base.en")
    assert stt.is_loaded is False

    stt.unload()
    assert stt.is_loaded is False


def test_faster_whisper_stt_handles_cancellation_and_errors(tmp_path: Path) -> None:
    def failing_factory(_name: str, **_kwargs: Any) -> Any:
        raise RuntimeError("corrupt model")

    stt_err = FasterWhisperSTT(tmp_path / "models", model_factory=failing_factory)
    pcm = (np.ones(4000, dtype=np.int16) * 500).tobytes()
    rec = RecordedAudio(pcm, 16000, 1, 0.25, 0.05, 0.05)
    with pytest.raises(TranscriptionError):
        stt_err.transcribe(rec)

    cancel_event = threading.Event()
    cancel_event.set()
    stt_ok = FasterWhisperSTT(tmp_path / "models", model_factory=_FakeWhisperModel)
    assert stt_ok.transcribe(rec, cancel_event=cancel_event) == ""
    assert stt_ok.is_loaded is False
