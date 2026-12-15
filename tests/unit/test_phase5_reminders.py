"""Stage 5.4 unit tests for ReminderService, ReminderScheduler, tray alerts, and VoiceManager."""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from nexa.ai.context_builder import ContextBuilder
from nexa.ai.manager import ProviderManager
from nexa.core.chat_controller import ChatController
from nexa.core.config import AIConfig, AppConfig, VoiceConfig
from nexa.core.exceptions import PermissionDeniedError, ValidationError
from nexa.reminders.scheduler import (
    DEFAULT_POLL_INTERVAL_MS,
    MAX_POLL_INTERVAL_MS,
    MIN_POLL_INTERVAL_MS,
    ReminderScheduler,
)
from nexa.reminders.service import ReminderDeliveryPayload, ReminderService
from nexa.security.permissions import PermissionGate
from nexa.storage.db import DatabaseManager
from nexa.storage.repositories import (
    ConversationRepository,
    ReminderRepository,
    TaskRepository,
)
from nexa.tasks.service import TaskService
from nexa.ui.companion.coordinator import CompanionCoordinator
from nexa.ui.companion.state_machine import CompanionState, MascotStateMachine
from nexa.ui.companion.tray import TrayManager
from nexa.ui.main_window import MainWindow
from nexa.voice.base import AudioDeviceInfo, AudioSynthesisResult, RecordedAudio
from nexa.voice.manager import VoiceManager
from tests.conftest import FakeAIProvider

IST = ZoneInfo("Asia/Kolkata")


class _FakeCapture:
    def __init__(self) -> None:
        self.running = False

    def list_input_devices(self) -> list[AudioDeviceInfo]:
        return [
            AudioDeviceInfo(
                index=0, name="Fake Mic", max_input_channels=1, default_sample_rate=16000
            )
        ]

    def start(self, **kwargs: object) -> None:
        self.running = True

    def stop(self) -> RecordedAudio:
        self.running = False
        return RecordedAudio(b"\x01\x00" * 1600, 16000, 1, 0.5, 0.05, 0.05)

    def cancel(self) -> None:
        self.running = False

    def close(self) -> None:
        self.running = False


class _FakeSTT:
    @property
    def engine_name(self) -> str:
        return "fake-stt"

    @property
    def is_loaded(self) -> bool:
        return False

    def load(self) -> None:
        return None

    def transcribe(
        self, audio: RecordedAudio, *, language: str = "en", cancel_event: object = None
    ) -> str:
        return "test"

    def unload(self) -> None:
        return None


class _FakeTTS:
    def __init__(self) -> None:
        self.spoken_texts: list[str] = []

    @property
    def engine_name(self) -> str:
        return "fake-tts"

    @property
    def is_loaded(self) -> bool:
        return True

    def load(self) -> None:
        return None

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
        self.spoken_texts.append(text)
        return AudioSynthesisResult(b"\x02\x00" * 400, sample_rate=22050, channels=1)

    def unload(self) -> None:
        return None


class _FakePlayer:
    def __init__(self, hold_event: threading.Event | None = None) -> None:
        self.played_count = 0
        self.stop_calls = 0
        self._hold_event = hold_event

    def play_pcm(
        self, audio: AudioSynthesisResult, cancel_event: threading.Event | None = None
    ) -> None:
        self.played_count += 1
        if self._hold_event is not None:
            while not self._hold_event.is_set():
                if cancel_event is not None and cancel_event.is_set():
                    break
                time.sleep(0.01)

    def stop(self) -> None:
        self.stop_calls += 1

    def close(self) -> None:
        self.stop()


class _SpyTrayManager(TrayManager):
    def __init__(self, *, available: bool = True) -> None:
        super().__init__(companion_visible=True)
        self.available = available
        self.notifications: list[tuple[str, str]] = []

    @property
    def is_available(self) -> bool:
        return self.available

    def show_notification(self, title: str, message: str, *, duration_ms: int = 8000) -> bool:
        if not self.available:
            return False
        self.notifications.append((title, message))
        return True


def _build_env(
    tmp_path: Path,
    *,
    muted: bool = False,
    hold_playback: threading.Event | None = None,
) -> tuple[
    DatabaseManager,
    TaskService,
    ReminderService,
    VoiceManager,
    _FakeTTS,
    _FakePlayer,
    CompanionCoordinator,
]:
    db = DatabaseManager(tmp_path / "reminders_stage54.db")
    db.initialize()
    task_repo = TaskRepository(db)
    rem_repo = ReminderRepository(db)
    gate = PermissionGate(allow_system_actions=False)
    task_service = TaskService(task_repo, permission_gate=gate, timezone_name=IST)
    rem_service = ReminderService(
        rem_repo,
        task_repository=task_repo,
        permission_gate=gate,
        timezone_name=IST,
    )
    fake_tts = _FakeTTS()
    fake_player = _FakePlayer(hold_event=hold_playback)
    voice_cfg = VoiceConfig(models_dir=tmp_path / "models", voice_response_enabled=not muted)
    voice_mgr = VoiceManager(
        voice_cfg,
        permission_gate=gate,
        capture=_FakeCapture(),
        player=fake_player,
        stt_engine=_FakeSTT(),
        tts_engine=fake_tts,
        fallback_tts_engine=fake_tts,
    )
    machine = MascotStateMachine(happy_duration_ms=150)
    coordinator = CompanionCoordinator(machine)
    return db, task_service, rem_service, voice_mgr, fake_tts, fake_player, coordinator


def test_reminder_lifecycle_task_relations_confirmation_and_log_privacy(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    db, task_svc, rem_svc, _, _, _, _ = _build_env(tmp_path)
    try:
        ref = datetime(2026, 12, 14, 10, 0, 0, tzinfo=IST)
        task = task_svc.create_task(
            "Submit quarterly budget",
            description="Attach Q4 CSV",
            priority="high",
            due_at="tomorrow at 5 PM",
            reference_now=ref,
        ).task
        assert task is not None

        with caplog.at_level(logging.INFO):
            created = rem_svc.create_reminder(
                "Secret medical appointment reminder",
                "in 2 hours",
                message="Private clinic on MG Road",
                task_id=task.id,
                reference_now=ref,
            )
        assert created.status == "created" and created.reminder is not None
        rem = created.reminder
        # 2026-12-14 12:00+05:30 == 2026-12-14T06:30:00+00:00
        assert rem.remind_at == "2026-12-14T06:30:00+00:00"
        assert rem.status == "scheduled"
        assert rem.task_id == task.id

        # Duplicate active reminder at same title+time rejected cleanly
        dup = rem_svc.create_reminder(
            "secret medical appointment reminder",
            "in 2 hours",
            reference_now=ref,
        )
        assert dup.status == "duplicate"

        # Invalid or past inputs rejected before DB write
        with pytest.raises(ValidationError):
            rem_svc.create_reminder("", "in 1 hour", reference_now=ref)
        with pytest.raises(ValidationError):
            rem_svc.create_reminder("Past test", "today at 8 AM", reference_now=ref)
        with pytest.raises(ValidationError):
            rem_svc.create_reminder("Bad task", "in 1 hour", task_id=99_999, reference_now=ref)

        # Claiming when due delivers task context and prevents duplicate claims
        due_time = ref + timedelta(hours=2, minutes=1)
        claimed = rem_svc.claim_due_reminders(now=due_time)
        assert len(claimed) == 1
        assert claimed[0].reminder.status == "notified"
        assert "Submit quarterly budget" in claimed[0].tray_body
        assert rem_svc.claim_due_reminders(now=due_time) == []
        assert len(rem_svc.list_reminders(status="triggered")) == 1

        # Snooze reschedules cleanly and preserves task_id
        snoozed = rem_svc.snooze_reminder(rem.id, snooze_minutes=15, reference_now=due_time)
        assert snoozed.status == "snoozed" and snoozed.reminder is not None
        assert snoozed.reminder.snooze_count == 1
        assert snoozed.reminder.task_id == task.id

        # Completed linked task still renders safe context on trigger
        task_svc.complete_task(task.id)
        reclaimed = rem_svc.claim_due_reminders(now=due_time + timedelta(minutes=20))
        assert len(reclaimed) == 1
        assert "completed" in reclaimed[0].tray_body.lower()

        # Deleted linked task sets task_id=NULL via FK cleanly without breaking reminder
        assert task_svc.delete_task(task.id, user_confirmed=True).status == "deleted"
        after_del = rem_svc.get_reminder(rem.id)
        assert after_del is not None and after_del.task_id is None

        # Dismiss / delete require explicit user confirmation
        assert (
            rem_svc.dismiss_reminder(rem.id, user_confirmed=False).status == "confirmation_required"
        )
        dismissed = rem_svc.cancel_reminder(rem.id, user_confirmed=True)
        assert dismissed.status == "dismissed"
        assert len(rem_svc.list_reminders(status="cancelled")) == 1

        with pytest.raises(ValidationError):
            rem_svc.complete_reminder(rem.id)

        assert (
            rem_svc.delete_reminder(rem.id, user_confirmed=False).status == "confirmation_required"
        )
        assert rem_svc.delete_reminder(rem.id, user_confirmed=True).status == "deleted"

        # Sensitive title/message never leaked to logs
        logs = "\n".join(rec.getMessage() for rec in caplog.records)
        assert "Secret medical appointment reminder" not in logs
        assert "Private clinic on MG Road" not in logs
    finally:
        db.close()


def test_atomic_concurrent_claim_and_restart_overdue_recovery(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    # Phase A: schedule an overdue reminder in DB (allow_past=True simulates earlier schedule)
    db1, _, rem_svc1, _, _, _, _ = _build_env(tmp_path)
    past_due = datetime.now(UTC) - timedelta(minutes=15)
    rem = rem_svc1.create_reminder(
        "Missed backup reminder",
        past_due,
        message="Run offline SQLite backup",
        allow_past=True,
    ).reminder
    assert rem is not None
    db1.close()

    # Phase B: reopen fresh DB/service after simulated app restart
    db2 = DatabaseManager(tmp_path / "reminders_stage54.db")
    db2.initialize()
    rem_svc2 = ReminderService(
        ReminderRepository(db2),
        task_repository=TaskRepository(db2),
        permission_gate=PermissionGate(allow_system_actions=False),
    )
    try:
        # Concurrent claim attempts must yield exactly one delivery total
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(rem_svc2.claim_due_reminders) for _ in range(4)]
            results = [fut.result() for fut in futures]
        flat = [item for batch in results for item in batch]
        assert len(flat) == 1
        assert flat[0].reminder.id == rem.id

        # Create a second overdue reminder and verify QTimer scheduler recovers it on start()
        rem2 = rem_svc2.create_reminder(
            "Startup recovered reminder",
            datetime.now(UTC) - timedelta(minutes=5),
            allow_past=True,
        ).reminder
        assert rem2 is not None

        tray = _SpyTrayManager(available=True)
        machine = MascotStateMachine()
        coord = CompanionCoordinator(machine)
        scheduler = ReminderScheduler(
            rem_svc2,
            tray=tray,
            coordinator=coord,
            poll_interval_ms=20_000,
        )
        triggered: list[ReminderDeliveryPayload] = []
        scheduler.reminder_triggered.connect(triggered.append)
        scheduler.start(check_immediately=True)

        qtbot.waitUntil(lambda: len(triggered) == 1, timeout=2000)
        assert triggered[0].reminder.id == rem2.id
        assert len(tray.notifications) == 1
        assert "Startup recovered reminder" in tray.notifications[0][0]
        scheduler.shutdown()
        assert not scheduler.is_running
    finally:
        db2.close()


def test_scheduler_polling_interval_tray_unavailable_and_in_app_banner(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    db, _, rem_svc, voice_mgr, fake_tts, _, coord = _build_env(tmp_path, muted=True)
    conv_repo = ConversationRepository(db)
    provider = FakeAIProvider(chunks=("Hello",))
    mgr = ProviderManager(default_provider="fake")
    mgr.register(provider, set_active=True)
    controller = ChatController(
        provider_manager=mgr,
        repository=conv_repo,
        context_builder=ContextBuilder(),
        ai_config=AIConfig(provider_name="fake"),
    )
    main_win = MainWindow(
        controller, coordinator=coord, voice_manager=voice_mgr, auto_check_health=False
    )
    qtbot.addWidget(main_win)
    main_win.show()

    try:
        # Interval bounds enforced (15,000-30,000 ms)
        sched_low = ReminderScheduler(rem_svc, poll_interval_ms=1000)
        sched_high = ReminderScheduler(rem_svc, poll_interval_ms=90_000)
        assert sched_low.poll_interval_ms == MIN_POLL_INTERVAL_MS
        assert sched_high.poll_interval_ms == MAX_POLL_INTERVAL_MS
        sched_low.shutdown()
        sched_high.shutdown()

        # Unavailable system tray handled gracefully without failure + banner appears in MainWindow
        unavailable_tray = _SpyTrayManager(available=False)
        assert unavailable_tray.show_notification("Title", "Body") is False

        rem = rem_svc.create_reminder(
            "Check disk free space",
            datetime.now(UTC) - timedelta(seconds=10),
            message="Verify 20 GB free",
            allow_past=True,
        ).reminder
        assert rem is not None

        scheduler = ReminderScheduler(
            rem_svc,
            tray=unavailable_tray,
            coordinator=coord,
            voice_manager=voice_mgr,
            poll_interval_ms=DEFAULT_POLL_INTERVAL_MS,
        )
        deliveries = scheduler.check_due_reminders()
        assert len(deliveries) == 1
        assert unavailable_tray.notifications == []
        # Muted VoiceManager never synthesizes speech
        assert fake_tts.spoken_texts == []

        # In-app notification banner displays reminder title & body, and dismiss hides it
        qtbot.waitUntil(lambda: not main_win.reminder_banner.isHidden(), timeout=1500)
        assert "Check disk free space" in main_win.reminder_label.text()
        assert "Verify 20 GB free" in main_win.reminder_label.text()
        main_win.hide_reminder_notification()
        assert main_win.reminder_banner.isHidden()

        scheduler.shutdown()
    finally:
        main_win.close()
        db.close()


def test_voice_announcements_defer_on_recording_busy_and_active_speech(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    release_playback = threading.Event()
    db, _, rem_svc, voice_mgr, fake_tts, fake_player, coord = _build_env(
        tmp_path, muted=False, hold_playback=release_playback
    )
    scheduler = ReminderScheduler(
        rem_svc,
        coordinator=coord,
        voice_manager=voice_mgr,
        poll_interval_ms=20_000,
    )
    try:
        # 1. Recording active -> reminder triggers alert, defers speech, never touches TTS
        voice_mgr.start_recording(explicit_user_action=True)
        coord.begin_listening()
        rem1 = rem_svc.create_reminder(
            "Stretch break",
            datetime.now(UTC) - timedelta(seconds=5),
            allow_past=True,
        ).reminder
        assert rem1 is not None

        scheduler.check_due_reminders()
        assert scheduler.pending_announcement_count == 1
        assert fake_tts.spoken_texts == []

        # Once recording stops, deferred announcement speaks immediately
        voice_mgr.stop_recording()
        coord.end_listening(restore_idle=True)
        qtbot.waitUntil(lambda: len(fake_tts.spoken_texts) == 1, timeout=2000)
        assert "Stretch break" in fake_tts.spoken_texts[0]
        stops_during_rem1 = fake_player.stop_calls

        # 2. While TTS playback is actively speaking, second reminder must NOT interrupt it
        assert voice_mgr.is_speaking is True
        rem2 = rem_svc.create_reminder(
            "Drink water",
            datetime.now(UTC) - timedelta(seconds=2),
            allow_past=True,
        ).reminder
        assert rem2 is not None
        scheduler.check_due_reminders()
        assert scheduler.pending_announcement_count == 1
        assert len(fake_tts.spoken_texts) == 1  # did NOT interrupt rem1!
        assert fake_player.stop_calls == stops_during_rem1

        # Release playback -> rem1 completes, then queued rem2 plays automatically
        release_playback.set()
        qtbot.waitUntil(lambda: len(fake_tts.spoken_texts) == 2, timeout=3000)
        assert "Drink water" in fake_tts.spoken_texts[1]

        # 3. Coordinator busy (streaming chat) -> defers speech until stream finishes
        assert coord.begin_stream(1) is True
        assert coord.state_machine.state == CompanionState.THINKING
        rem3 = rem_svc.create_reminder(
            "Stand up",
            datetime.now(UTC) - timedelta(seconds=1),
            allow_past=True,
        ).reminder
        assert rem3 is not None
        scheduler.check_due_reminders()
        assert scheduler.pending_announcement_count == 1
        assert len(fake_tts.spoken_texts) == 2

        coord.end_stream_success(1)
        qtbot.waitUntil(lambda: len(fake_tts.spoken_texts) == 3, timeout=3000)
        assert "Stand up" in fake_tts.spoken_texts[2]
        assert scheduler.pending_announcement_count == 0
    finally:
        release_playback.set()
        scheduler.shutdown()
        voice_mgr.shutdown()
        db.close()


def test_desktop_session_wires_and_shuts_down_reminder_scheduler(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    app = QApplication.instance()
    assert isinstance(app, QApplication)

    from nexa.app import DesktopApplicationSession

    config = AppConfig(data_dir=tmp_path, ai=AIConfig(provider_name="fake"))
    db = DatabaseManager(config.storage.db_path)
    db.initialize()
    controller = ChatController(
        provider_manager=ProviderManager(default_provider="fake"),
        repository=ConversationRepository(db),
        context_builder=ContextBuilder(),
        ai_config=config.ai,
    )
    fake_tts = _FakeTTS()
    fake_player = _FakePlayer()
    voice_mgr = VoiceManager(
        config.voice,
        capture=_FakeCapture(),
        player=fake_player,
        stt_engine=_FakeSTT(),
        tts_engine=fake_tts,
        fallback_tts_engine=fake_tts,
    )
    session = DesktopApplicationSession(
        app=app,
        config=config,
        controller=controller,
        db_manager=db,
        voice_manager=voice_mgr,
        auto_check_health=False,
        start_reminder_scheduler=True,
    )
    session.reminder_service.create_reminder(
        "Session startup alert",
        datetime.now(UTC) - timedelta(seconds=5),
        allow_past=True,
    )
    session.start()

    try:
        assert session.reminder_scheduler.is_running is True
        qtbot.waitUntil(lambda: not session.main_window.reminder_banner.isHidden(), timeout=2500)
        assert "Session startup alert" in session.main_window.reminder_label.text()
    finally:
        session.shutdown()
        assert session.reminder_scheduler.is_running is False
        app.setQuitOnLastWindowClosed(True)


def test_reminder_service_rejects_sensitive_secrets_and_preserves_normal_reminders(
    tmp_path: Path,
) -> None:
    db, _, rem_svc, _, _, _, _ = _build_env(tmp_path, muted=True)
    try:
        due = datetime.now(UTC) + timedelta(minutes=30)
        for bad_text in (
            "My password is SecretPass123",
            "Card CVV 492",
            "API key: sk-proj-abcdefghijklmnop1234",
        ):
            with pytest.raises(PermissionDeniedError):
                rem_svc.create_reminder(bad_text, due)
            with pytest.raises(PermissionDeniedError):
                rem_svc.create_reminder("Valid reminder", due, message=bad_text)

        ok = rem_svc.create_reminder(
            "Attend ML seminar",
            due,
            message="Bring project slides",
        )
        assert ok.status == "created"
        assert ok.reminder is not None
        assert ok.reminder.status == "scheduled"
        assert ok.reminder.title == "Attend ML seminar"
    finally:
        db.close()
