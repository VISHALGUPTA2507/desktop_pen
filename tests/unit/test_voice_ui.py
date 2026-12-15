"""Stage 6 UI tests for voice buttons, recording banner, LISTENING state, and TTS sync."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from nexa.ai.context_builder import ContextBuilder
from nexa.ai.manager import ProviderManager
from nexa.core.chat_controller import ChatController
from nexa.core.config import AIConfig, AppConfig
from nexa.storage.db import DatabaseManager
from nexa.storage.repositories import ConversationRepository
from nexa.ui.companion.settings_dialog import CompanionSettingsDialog
from nexa.ui.companion.state_machine import CompanionState
from nexa.voice.base import AudioDeviceInfo
from nexa.voice.manager import VoiceManager
from tests.conftest import FakeAIProvider
from tests.unit.test_voice_manager import _FakeCapture, _FakePlayer, _FakeSTT, _FakeTTS


def test_voice_ui_flow_in_main_window_and_quick_chat(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    from nexa.app import DesktopApplicationSession

    app = QApplication.instance()
    assert isinstance(app, QApplication)

    config = AppConfig(data_dir=tmp_path, ai=AIConfig(provider_name="fake"))
    db = DatabaseManager(config.storage.db_path)
    db.initialize()
    repo = ConversationRepository(db)

    provider = FakeAIProvider(chunks=("Hello! ", "How can I help?"))
    manager = ProviderManager(default_provider="fake")
    manager.register(provider, set_active=True)
    controller = ChatController(
        provider_manager=manager,
        repository=repo,
        context_builder=ContextBuilder(),
        ai_config=config.ai,
    )

    fake_player = _FakePlayer()
    fake_tts = _FakeTTS()
    fake_stt = _FakeSTT("Explain local AI")
    voice_manager = VoiceManager(
        config.voice,
        capture=_FakeCapture(silent=False),
        player=fake_player,
        stt_engine=fake_stt,
        tts_engine=fake_tts,
        fallback_tts_engine=_FakeTTS(),
    )

    session = DesktopApplicationSession(
        app=app,
        config=config,
        controller=controller,
        db_manager=db,
        voice_manager=voice_manager,
        auto_check_health=True,
    )
    session.start()

    try:
        qtbot.waitUntil(lambda: "Ready" in session.main_window.status_pill.text(), timeout=2000)

        # Start recording from MainWindow Mic button -> visible banner + LISTENING mascot
        session.main_window.mic_button.click()
        assert voice_manager.is_recording is True
        assert session.state_machine.state == CompanionState.LISTENING
        assert not session.main_window.recording_banner.isHidden()

        # Stop recording -> transcribes -> sends to AI -> speaks sentences -> syncs QuickChat
        session.main_window.mic_button.click()
        qtbot.waitUntil(
            lambda: (
                not session.coordinator.is_busy
                and not voice_manager.is_speaking
                and session.main_window.transcript.bubble_count == 2
            ),
            timeout=4000,
        )
        assert fake_stt.calls == 1
        assert len(fake_tts.synthesized) >= 1
        assert len(fake_player.played) >= 1

        # Mute syncs across both MainWindow and QuickChatPopup
        session.main_window.mute_button.click()
        assert voice_manager.is_muted is True
        assert session.main_window.mute_button.text() == "Speak: OFF"
        assert session.quick_chat.mute_button.text() == "TTS: OFF"

        # Recording cancel button discards audio without calling STT
        session.open_quick_chat()
        session.quick_chat.mic_button.click()
        assert voice_manager.is_recording is True
        session.quick_chat.recording_banner.cancel_button.click()
        assert voice_manager.is_recording is False
        assert fake_stt.calls == 1
    finally:
        session.shutdown()
        app.setQuitOnLastWindowClosed(True)


def test_settings_dialog_includes_voice_controls(qtbot: QtBot, tmp_path: Path) -> None:
    from nexa.ui.companion.settings import CompanionSettings

    dialog = CompanionSettingsDialog(
        CompanionSettings(),
        input_devices=[AudioDeviceInfo(3, "Realtek Mic", 1, 16000)],
        tts_voices=["en_US-lessac-medium", "en_US-amy-low"],
    )
    qtbot.addWidget(dialog)

    dialog.mic_combo.setCurrentIndex(1)
    dialog.stt_combo.setCurrentIndex(dialog.stt_combo.findData("base.en"))
    dialog.tts_combo.setCurrentIndex(dialog.tts_combo.findData("en_US-amy-low"))
    dialog.speed_slider.setValue(125)
    dialog.voice_response_checkbox.setChecked(False)

    with qtbot.waitSignal(dialog.settings_applied, timeout=1000) as blocker:
        dialog.save_button.click()

    updated = blocker.args[0]
    assert updated.input_device_index == 3
    assert updated.stt_model == "base.en"
    assert updated.tts_voice == "en_US-amy-low"
    assert updated.speech_speed == 1.25
    assert updated.voice_response_enabled is False


def test_voice_bridge_ignores_stale_session_finish_and_stops_immediately(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    from nexa.core.config import VoiceConfig
    from nexa.ui.companion.coordinator import CompanionCoordinator
    from nexa.ui.companion.state_machine import MascotStateMachine
    from nexa.ui.voice_controls import VoiceBridge

    player = _FakePlayer(block_until_stop=True)
    tts = _FakeTTS()
    vm = VoiceManager(
        VoiceConfig(models_dir=tmp_path / "models"),
        capture=_FakeCapture(),
        player=player,
        stt_engine=_FakeSTT(),
        tts_engine=tts,
        fallback_tts_engine=_FakeTTS(),
    )
    coord = CompanionCoordinator(MascotStateMachine())
    bridge = VoiceBridge(vm, coordinator=coord)

    # Start session 1, then immediately start session 2 (stale finish must not kill session 2)
    bridge.begin_tts_stream()
    old_session = bridge._speech_session_id
    bridge.begin_tts_stream()
    assert bridge._speech_session_id > old_session
    bridge._on_speech_finished(old_session)
    assert bridge._speech_active is True

    bridge.push_tts_token("Speaking sentence two. ")
    bridge.finish_tts_stream()
    assert player.playing_started.wait(timeout=1.5)

    bridge.stop_speaking()
    assert bridge._speech_active is False
    assert vm.is_speaking is False
    bridge.shutdown()
    coord.state_machine.set_active(False)
    vm.shutdown()
    qtbot.wait(20)


def test_voice_bridge_stop_speaking_does_not_block_gui_thread(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    import threading
    import time

    from nexa.core.config import VoiceConfig
    from nexa.ui.companion.coordinator import CompanionCoordinator
    from nexa.ui.companion.state_machine import MascotStateMachine
    from nexa.ui.voice_controls import VoiceBridge
    from nexa.voice.base import AudioSynthesisResult

    synth_started = threading.Event()
    release_synth = threading.Event()
    played_after_stop: list[str] = []

    class _SlowNonInterruptibleTTS(_FakeTTS):
        def synthesize(
            self,
            text: str,
            *,
            voice: str | None = None,
            speed: float = 1.0,
            cancel_event: threading.Event | None = None,
        ) -> AudioSynthesisResult:
            synth_started.set()
            release_synth.wait(timeout=0.6)
            return AudioSynthesisResult(pcm_int16=b"\x01\x00" * 200, sample_rate=22050)

    class _SpyPlayer(_FakePlayer):
        def play_pcm(
            self,
            audio: AudioSynthesisResult,
            cancel_event: threading.Event | None = None,
        ) -> None:
            played_after_stop.append("played")
            super().play_pcm(audio, cancel_event=cancel_event)

    player = _SpyPlayer()
    vm = VoiceManager(
        VoiceConfig(models_dir=tmp_path / "models"),
        capture=_FakeCapture(),
        player=player,
        stt_engine=_FakeSTT(),
        tts_engine=_SlowNonInterruptibleTTS(),
        fallback_tts_engine=_FakeTTS(),
    )
    coord = CompanionCoordinator(MascotStateMachine())
    bridge = VoiceBridge(vm, coordinator=coord)

    bridge.begin_tts_stream()
    bridge.push_tts_token("Slow sentence. ")
    bridge.finish_tts_stream()
    assert synth_started.wait(timeout=1.5)

    t0 = time.monotonic()
    bridge.stop_speaking()
    elapsed = time.monotonic() - t0
    assert elapsed < 0.25
    assert vm.is_speaking is False
    assert player.stopped is True

    release_synth.set()
    bridge.shutdown()
    coord.state_machine.set_active(False)
    vm.shutdown()
    assert played_after_stop == []
    qtbot.wait(20)
