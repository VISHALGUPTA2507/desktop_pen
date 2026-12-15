"""Tests for Phase 7.2C: Local Ollama model discovery, safe switching, and persistence."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from nexa.ai.base import AIHealthStatus, AIRequestOptions, AIStreamChunk, ChatMessage
from nexa.ai.context_builder import ContextBuilder
from nexa.ai.manager import ProviderManager
from nexa.app import DesktopApplicationSession
from nexa.automation.coordinator import AutomationCoordinator
from nexa.automation.intent_router import IntentRouter
from nexa.core.chat_controller import ChatController
from nexa.core.config import AIConfig, AppConfig, AutomationConfig
from nexa.core.exceptions import ProviderUnavailableError, ValidationError
from nexa.security.permissions import PermissionGate
from nexa.security.validators import validate_ollama_model_name
from nexa.storage.db import DatabaseManager
from nexa.storage.repositories import AuditLogRepository, ConversationRepository
from nexa.ui.companion.coordinator import CompanionCoordinator
from nexa.ui.companion.quick_chat_popup import QuickChatPopup
from nexa.ui.companion.settings import CompanionSettings, CompanionSettingsStore
from nexa.ui.companion.settings_dialog import CompanionSettingsDialog
from nexa.ui.companion.state_machine import MascotStateMachine
from nexa.ui.main_window import MainWindow


class _MultiModelStubProvider:
    def __init__(self, models: list[str], *, fail_list: bool = False) -> None:
        self.models = list(models)
        self.fail_list = fail_list
        self.seen_chat_models: list[str] = []
        self.seen_stream_models: list[str] = []

    @property
    def provider_name(self) -> str:
        return "ollama"

    def health_check(self, model: str) -> AIHealthStatus:
        installed = list(self.models) if not self.fail_list else []
        ready = (not self.fail_list) and (model in installed)
        return AIHealthStatus(
            available=not self.fail_list,
            provider_name="ollama",
            model=model,
            model_ready=ready,
            message="OK" if ready else "Offline",
            available_models=tuple(installed),
        )

    def list_models(self) -> list[str]:
        if self.fail_list:
            raise ProviderUnavailableError("Cannot connect to local Ollama.")
        return list(self.models)

    def chat(
        self,
        messages: list[ChatMessage],
        options: AIRequestOptions,
        cancel_event: threading.Event | None = None,
    ) -> str:
        self.seen_chat_models.append(options.model)
        return '{"intent": "chat", "arguments": {}, "confidence": 0.95}'

    def chat_stream(
        self,
        messages: list[ChatMessage],
        options: AIRequestOptions,
        cancel_event: threading.Event | None = None,
    ):
        self.seen_stream_models.append(options.model)
        yield AIStreamChunk(content=f"Reply from {options.model}", done=True)


def _build_stack(tmp_path: Path, models: list[str], *, fail_list: bool = False):
    data_dir = tmp_path / "data"
    root_docs = tmp_path / "docs"
    root_docs.mkdir(parents=True, exist_ok=True)
    cfg = AppConfig(data_dir=data_dir, ai=AIConfig(provider_name="ollama", model="qwen2.5:1.5b"))
    auto_cfg = AutomationConfig(approved_roots=(root_docs,), screenshots_dir=data_dir / "shots")
    db = DatabaseManager(cfg.storage.db_path)
    db.initialize()
    conv_repo = ConversationRepository(db)
    audit_repo = AuditLogRepository(db)
    provider = _MultiModelStubProvider(models, fail_list=fail_list)
    mgr = ProviderManager(default_provider="ollama")
    mgr.register(provider, set_active=True)
    gate = PermissionGate(allow_system_actions=True)
    router = IntentRouter(mgr, cfg.ai, auto_cfg, gate)
    auto_coord = AutomationCoordinator(
        auto_cfg,
        gate,
        audit_repo,
        provider_manager=mgr,
        ai_config=cfg.ai,
        conversation_repository=conv_repo,
    )
    controller = ChatController(
        mgr,
        conv_repo,
        ContextBuilder(max_history_messages=8),
        cfg.ai,
        intent_router=router,
        automation_coordinator=auto_coord,
    )
    return cfg, db, provider, router, auto_coord, controller


def test_validate_ollama_model_name_rejects_malicious_and_accepts_valid() -> None:
    assert validate_ollama_model_name("qwen2.5:1.5b") == "qwen2.5:1.5b"
    assert validate_ollama_model_name("llama3.2:latest") == "llama3.2:latest"
    assert validate_ollama_model_name("hf.co/user/model_v1:q4_k_m") == "hf.co/user/model_v1:q4_k_m"
    for bad in ("", "   ", "-bad", ":tag", "qwen; rm -rf", "bad name", "x" * 129, "a\nb"):
        with pytest.raises(ValidationError):
            validate_ollama_model_name(bad)


def test_model_switch_propagates_to_controller_router_and_subsystems(tmp_path: Path) -> None:
    cfg, db, provider, router, auto_coord, controller = _build_stack(
        tmp_path, ["qwen2.5:1.5b", "llama3.2:1b"]
    )
    try:
        assert controller.list_available_models() == ["qwen2.5:1.5b", "llama3.2:1b"]
        switched = controller.set_active_model("llama3.2:1b", require_installed=True)
        assert switched == "llama3.2:1b"
        assert controller.active_model == "llama3.2:1b"
        assert router._ai_config.model == "llama3.2:1b"
        assert auto_coord.file_service._ai_config.model == "llama3.2:1b"
        assert auto_coord.browser_service._ai_config.model == "llama3.2:1b"
        assert auto_coord._note_composer._ai_config.model == "llama3.2:1b"

        conv = controller.create_conversation("Model Check")
        controller.save_user_message(conv.id, "Hello")
        streamed: list[str] = []
        reply = controller.generate_assistant_reply(conv.id, streamed.append)
        assert reply is not None
        assert "".join(streamed) == "Reply from llama3.2:1b"
        assert provider.seen_stream_models[-1] == "llama3.2:1b"

        # Invalid or missing model must fail cleanly without mutating active_model.
        with pytest.raises(ValidationError):
            controller.set_active_model("not_installed:7b", require_installed=True)
        with pytest.raises(ValidationError):
            controller.set_active_model("bad;model", require_installed=False)
        assert controller.active_model == "llama3.2:1b"
    finally:
        db.close()


def test_startup_model_reconciliation_falls_back_when_persisted_model_removed(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    cfg, db, _provider, router, auto_coord, controller = _build_stack(tmp_path, ["qwen2.5:1.5b"])
    store = CompanionSettingsStore(cfg.data_dir / "companion.ini")
    store.save(CompanionSettings(ai_model="removed-model:3b"))

    qapp = QApplication.instance()
    assert isinstance(qapp, QApplication)
    session = DesktopApplicationSession(
        app=qapp,
        config=cfg,
        controller=controller,
        db_manager=db,
        auto_check_health=False,
        start_reminder_scheduler=False,
    )
    try:
        # Persisted missing model loaded initially without blocking startup.
        assert controller.active_model == "removed-model:3b"

        # Non-blocking health check arrives -> falls back cleanly and updates INI.
        session._on_health_updated(
            AIHealthStatus(
                available=True,
                provider_name="ollama",
                model="removed-model:3b",
                model_ready=False,
                message="Missing",
                available_models=("qwen2.5:1.5b",),
            )
        )
        assert controller.active_model == "qwen2.5:1.5b"
        assert router._ai_config.model == "qwen2.5:1.5b"
        assert auto_coord.file_service._ai_config.model == "qwen2.5:1.5b"
        assert store.load().ai_model == "qwen2.5:1.5b"

        # Empty installed list causes no destructive reset.
        assert session.reconcile_startup_model([]) is False
        assert controller.active_model == "qwen2.5:1.5b"
    finally:
        session.shutdown()


def test_settings_store_persists_ai_model(tmp_path: Path) -> None:
    store = CompanionSettingsStore(tmp_path / "companion.ini")
    loaded_default = store.load()
    assert loaded_default.ai_model is None

    store.save(CompanionSettings(ai_model="llama3.2:1b"))
    reloaded = store.load()
    assert reloaded.ai_model == "llama3.2:1b"


def test_settings_dialog_model_discovery_single_empty_offline_and_busy_guards(
    qtbot: QtBot,
) -> None:
    settings = CompanionSettings(ai_model="qwen2.5:1.5b")

    # 1. Single installed model renders cleanly.
    dlg_single = CompanionSettingsDialog(
        settings,
        active_model="qwen2.5:1.5b",
        installed_models=["qwen2.5:1.5b"],
    )
    qtbot.addWidget(dlg_single)
    assert dlg_single.model_combo.count() == 1
    assert "1 local model(s) ready" in dlg_single.model_status_label.text()
    dlg_single.close()

    # 2. Empty installed list shows friendly notice without crashing.
    dlg_empty = CompanionSettingsDialog(
        settings,
        active_model="qwen2.5:1.5b",
        model_lister=lambda: [],
    )
    qtbot.addWidget(dlg_empty)
    qtbot.waitUntil(
        lambda: "No locally installed Ollama models found" in dlg_empty.model_status_label.text(),
        timeout=3000,
    )
    assert dlg_empty.model_combo.count() == 1
    dlg_empty.close()

    # 3. Ollama offline error keeps current active model safely.
    def _fail_lister() -> list[str]:
        raise ProviderUnavailableError("Local Ollama is offline.")

    dlg_err = CompanionSettingsDialog(
        settings,
        active_model="qwen2.5:1.5b",
        model_lister=_fail_lister,
    )
    qtbot.addWidget(dlg_err)
    qtbot.waitUntil(
        lambda: "Keeping active model 'qwen2.5:1.5b'" in dlg_err.model_status_label.text(),
        timeout=3000,
    )
    assert dlg_err.model_combo.currentData() == "qwen2.5:1.5b"
    dlg_err.close()

    # 4. Multi-model selection blocks switching while busy, allows when idle.
    busy_flag = {"busy": True}
    emitted: list[CompanionSettings] = []
    dlg_multi = CompanionSettingsDialog(
        settings,
        active_model="qwen2.5:1.5b",
        installed_models=["qwen2.5:1.5b", "llama3.2:1b"],
        is_busy_callback=lambda: busy_flag["busy"],
    )
    qtbot.addWidget(dlg_multi)
    dlg_multi.settings_applied.connect(emitted.append)
    idx = dlg_multi.model_combo.findData("llama3.2:1b")
    assert idx >= 0
    dlg_multi.model_combo.setCurrentIndex(idx)

    dlg_multi._on_save()
    assert not emitted
    assert (
        "Cannot switch models while chat, automation, or voice is active."
        in dlg_multi.model_status_label.text()
    )

    busy_flag["busy"] = False
    dlg_multi._on_save()
    assert len(emitted) == 1
    assert emitted[0].ai_model == "llama3.2:1b"


def test_full_chat_quick_chat_and_session_model_sync_and_fallback(
    qtbot: QtBot, tmp_path: Path
) -> None:
    cfg, db, provider, router, auto_coord, controller = _build_stack(
        tmp_path, ["qwen2.5:1.5b", "llama3.2:1b"]
    )
    coord = CompanionCoordinator(MascotStateMachine())
    main_win = MainWindow(
        controller,
        coordinator=coord,
        auto_check_health=False,
    )
    quick = QuickChatPopup(controller, coord, always_on_top=False)
    qtbot.addWidget(main_win)
    qtbot.addWidget(quick)

    try:
        switched = controller.set_active_model("llama3.2:1b", require_installed=True)
        coord.notify_model_changed(switched)
        assert "llama3.2:1b" in main_win.model_badge.text()
        assert "llama3.2:1b" in quick.status_label.text()

        # Simulate failed switch rollback: trying unavailable model leaves state unchanged.
        with pytest.raises(ValidationError):
            controller.set_active_model("missing:99b", require_installed=True)
        assert controller.active_model == "llama3.2:1b"
        assert router._ai_config.model == "llama3.2:1b"
    finally:
        main_win.prepare_for_quit()
        quick.shutdown()
        db.close()
