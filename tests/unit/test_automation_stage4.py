"""Stage 4 unit and headless UI tests for NEXA Safe File & Document Manager."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pytest
from PySide6.QtCore import QRect
from pytestqt.qtbot import QtBot

from nexa.ai.context_builder import ContextBuilder
from nexa.ai.manager import ProviderManager
from nexa.automation.coordinator import AutomationCoordinator
from nexa.automation.file_service import (
    MAX_DOCUMENT_READ_BYTES,
    MAX_FILE_SEARCH_QUERY_LEN,
    SafeFileService,
)
from nexa.automation.intent_router import IntentKind, IntentRouter
from nexa.automation.models import (
    ActionRequest,
    ActionTier,
    ApprovalStatus,
    ExecutionStatus,
)
from nexa.core.chat_controller import ChatController
from nexa.core.config import AppConfig, AutomationConfig
from nexa.core.exceptions import (
    ActionValidationError,
    AutomationError,
    PermissionDeniedError,
    ValidationError,
)
from nexa.security.permissions import PermissionGate
from nexa.storage.db import DatabaseManager
from nexa.storage.repositories import AuditLogRepository, ConversationRepository
from nexa.ui.automation_dialog import AutomationConfirmationDialog
from nexa.ui.companion.coordinator import CompanionCoordinator
from nexa.ui.companion.quick_chat_popup import QuickChatPopup
from nexa.ui.companion.state_machine import CompanionState, MascotStateMachine
from nexa.ui.main_window import MainWindow
from tests.conftest import FakeAIProvider


class _StubVoiceManager:
    """Offline VoiceManager double recording Piper TTS sentences."""

    def __init__(self, *, muted: bool = False) -> None:
        self.is_muted = muted
        self.is_recording = False
        self.is_speaking = False
        self.spoken_sentences: list[str] = []
        self._on_finished = None

    def set_muted(self, muted: bool) -> None:
        self.is_muted = muted

    def begin_speech_session(self, *, on_error=None, on_finished=None) -> None:
        self.is_speaking = True
        self._on_finished = on_finished

    def enqueue_speech_sentence(self, text: str) -> None:
        self.spoken_sentences.append(text)

    def finish_speech_session(self) -> None:
        self.is_speaking = False
        if self._on_finished is not None:
            self._on_finished()

    def stop_speaking(self) -> None:
        self.is_speaking = False

    def cancel_recording(self) -> None:
        self.is_recording = False

    def shutdown(self) -> None:
        self.stop_speaking()


def _setup_workspace(tmp_path: Path) -> tuple[Path, Path, SafeFileService]:
    approved = (tmp_path / "approved").resolve()
    outside = (tmp_path / "outside").resolve()
    approved.mkdir(parents=True, exist_ok=True)
    outside.mkdir(parents=True, exist_ok=True)
    service = SafeFileService(
        approved_roots=(approved,),
        max_search_results=20,
        max_document_chars=300,
    )
    return approved, outside, service


def test_path_blocking_traversal_and_protected_directories(tmp_path: Path) -> None:
    approved, outside, service = _setup_workspace(tmp_path)
    secret = outside / "secret.txt"
    secret.write_text("do not leak", encoding="utf-8")

    # Outside approved root
    with pytest.raises(ValidationError):
        service.read_document(str(secret))

    # Relative path traversal escaping approved root
    traversal = approved / "sub" / ".." / ".." / "outside" / "secret.txt"
    with pytest.raises(ValidationError):
        service.read_document(str(traversal))
    with pytest.raises(ValidationError):
        service.create_folder(str(approved / ".." / "outside" / "evil_dir"))
    with pytest.raises(ValidationError):
        service.copy_file(str(secret), str(approved / "stolen.txt"))

    # Protected OS & user credential directories
    home = Path.home()
    for blocked in (
        Path(r"C:\Windows\System32\drivers\etc\hosts"),
        home / ".ssh" / "id_rsa",
        home / "AppData" / "Roaming" / "secret.txt",
        home / "AppData" / "Local" / "Google" / "Chrome" / "User Data" / "Default",
    ):
        with pytest.raises((PermissionDeniedError, ValidationError)):
            service.get_file_info(str(blocked))


def test_symlink_escape_attempts_blocked_across_operations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    approved, outside, service = _setup_workspace(tmp_path)
    outside_secret = outside / "credentials.txt"
    outside_secret.write_text("top-secret", encoding="utf-8")
    escape_link = approved / "escape_link.txt"
    normal_doc = approved / "normal.txt"
    normal_doc.write_text("safe text", encoding="utf-8")

    # Attempt real OS symlink first if privileges permit; otherwise simulate symlink cleanly.
    real_symlink_created = False
    try:
        os.symlink(outside_secret, escape_link)
        real_symlink_created = True
    except OSError:
        escape_link.write_text("placeholder", encoding="utf-8")
        orig_is_symlink = Path.is_symlink
        orig_readlink = os.readlink

        def _fake_is_symlink(self: Path) -> bool:
            if self == escape_link:
                return True
            return orig_is_symlink(self)

        def _fake_readlink(path: os.PathLike[str] | str) -> str:
            if Path(path) == escape_link:
                return str(outside_secret)
            return orig_readlink(path)

        monkeypatch.setattr(Path, "is_symlink", _fake_is_symlink)
        monkeypatch.setattr(os, "readlink", _fake_readlink)

    with pytest.raises(PermissionDeniedError):
        service.read_document(str(escape_link))
    with pytest.raises(PermissionDeniedError):
        service.get_file_info(str(escape_link))
    with pytest.raises(PermissionDeniedError):
        service.copy_file(str(escape_link), str(approved / "copied.txt"))

    # Listing & searching must never include symlink escaping outside approved roots
    listed = service.list_directory(str(approved))
    listed_names = {item["name"] for item in listed["items"]}  # type: ignore[index]
    assert "normal.txt" in listed_names
    assert "escape_link.txt" not in listed_names

    searched = service.search_files(query="escape", directory=str(approved))
    assert searched["count"] == 0
    assert real_symlink_created in {True, False}


def test_listing_searching_metadata_and_document_reading(tmp_path: Path) -> None:
    approved, _, service = _setup_workspace(tmp_path)
    sub = approved / "Notes"
    sub.mkdir()
    txt_file = approved / "readme.txt"
    txt_file.write_text("Hello NEXA Stage 4!", encoding="utf-8")
    md_file = sub / "roadmap.md"
    md_file.write_text("# Roadmap\n- Safe files", encoding="utf-8")
    csv_file = sub / "metrics.csv"
    csv_file.write_text("name,value\nram,50\n", encoding="utf-8")
    json_file = sub / "config.json"
    json_file.write_text('{"mode":"local","budget":0}', encoding="utf-8")
    exe_file = approved / "installer.exe"
    exe_file.write_bytes(b"MZ_BINARY")

    # Listing folders & files + extension filter
    listed_all = service.list_directory(str(approved))
    names = [item["name"] for item in listed_all["items"]]  # type: ignore[index]
    assert names[0] == "Notes"  # Folders sorted before files
    assert {"readme.txt", "installer.exe"} <= set(names)

    listed_txt = service.list_directory(str(approved), extension="txt")
    assert listed_txt["count"] == 1
    assert listed_txt["items"][0]["extension"] == ".txt"  # type: ignore[index]

    # Search by name and extension
    search_md = service.search_files(query="*", directory=str(approved), extension=".md")
    assert search_md["count"] == 1
    assert search_md["matches"][0]["name"] == "roadmap.md"  # type: ignore[index]

    search_name = service.search_files(query="metrics", directory=str(approved))
    assert search_name["count"] == 1
    match = search_name["matches"][0]  # type: ignore[index]
    assert match["extension"] == ".csv"
    assert int(match["size_bytes"]) > 0
    assert match["modified_at"]

    # File metadata reporting
    info = service.get_file_info(str(json_file))
    assert info["extension"] == ".json"
    assert int(info["size_bytes"]) > 0
    assert "modified" in str(info["message"]).lower()

    # Supported text documents read safely
    assert "Hello NEXA Stage 4!" in str(service.read_document(str(txt_file))["content"])
    assert "# Roadmap" in str(service.read_document(str(md_file))["content"])
    assert "name | value" in str(service.read_document(str(csv_file))["content"])
    json_read = service.read_document(str(json_file))
    assert '"mode": "local"' in str(json_read["content"])

    # Truncation bound respected for long text files
    long_txt = approved / "long.txt"
    long_txt.write_text("A" * 1000, encoding="utf-8")
    long_res = service.read_document(str(long_txt))
    assert long_res["truncated"] is True
    assert "[truncated]" in str(long_res["content"])

    # Unsupported / binary executable formats are rejected and NEVER executed
    with pytest.raises(ActionValidationError, match="Unsupported document format"):
        service.read_document(str(exe_file))

    # Oversized text files refused cleanly via stat size cap
    huge_file = approved / "huge.txt"
    with huge_file.open("wb") as handle:
        handle.seek(MAX_DOCUMENT_READ_BYTES + 10)
        handle.write(b"x")
    with pytest.raises(AutomationError, match="exceeds"):
        service.read_document(str(huge_file))


def test_folder_creation_copy_move_rename_and_overwrite_prevention(tmp_path: Path) -> None:
    approved, _, service = _setup_workspace(tmp_path)

    # Create folder & prevent duplicate collision
    new_dir = approved / "AI Projects"
    created = service.create_folder(str(new_dir))
    assert new_dir.is_dir()
    assert "AI Projects" in str(created["message"])
    with pytest.raises(AutomationError, match="already exists"):
        service.create_folder(str(new_dir))

    # Copy file & prevent silent overwrite
    src = approved / "draft.txt"
    src.write_text("original-v1", encoding="utf-8")
    existing_target = new_dir / "draft.txt"
    existing_target.write_text("do-not-overwrite", encoding="utf-8")

    with pytest.raises(AutomationError, match="already exists"):
        service.copy_file(str(src), str(new_dir))
    assert existing_target.read_text(encoding="utf-8") == "do-not-overwrite"

    copied = service.copy_file(str(src), str(new_dir / "draft_copy.txt"))
    copied_path = Path(str(copied["destination_path"]))
    assert copied_path.read_text(encoding="utf-8") == "original-v1"
    assert src.exists()

    # Rename file & prevent collision or traversal
    with pytest.raises(AutomationError, match="already exists"):
        service.rename_file(str(copied_path), "draft.txt")
    with pytest.raises(ActionValidationError):
        service.rename_file(str(copied_path), "../escaped.txt")

    renamed = service.rename_file(str(copied_path), "draft_renamed.txt")
    renamed_path = Path(str(renamed["destination_path"]))
    assert renamed_path.read_text(encoding="utf-8") == "original-v1"
    assert not copied_path.exists()

    # Move file & prevent collision
    with pytest.raises(AutomationError, match="already exists"):
        service.move_file(str(src), str(new_dir))
    assert src.read_text(encoding="utf-8") == "original-v1"

    moved = service.move_file(str(src), str(new_dir / "draft_moved.txt"))
    moved_path = Path(str(moved["destination_path"]))
    assert moved_path.read_text(encoding="utf-8") == "original-v1"
    assert not src.exists()


def test_stage4_boundaries_delete_and_browser_remain_disabled(tmp_path: Path) -> None:
    approved, _, _ = _setup_workspace(tmp_path)
    target_file = approved / "keep.txt"
    target_file.write_text("important", encoding="utf-8")

    cfg = AppConfig(data_dir=tmp_path)
    db = DatabaseManager(cfg.storage.db_path)
    db.initialize()
    audit_repo = AuditLogRepository(db)
    auto_cfg = AutomationConfig(
        screenshots_dir=cfg.automation.screenshots_dir,
        approved_roots=(approved,),
    )
    coordinator = AutomationCoordinator(
        automation_config=auto_cfg,
        permission_gate=PermissionGate(allow_system_actions=False),
        audit_repository=audit_repo,
    )

    # Permanent deletion stays disabled & rejected
    del_req = ActionRequest(
        action_name="delete_file", target=str(target_file), params={"path": str(target_file)}
    )
    del_res = coordinator.execute_request(del_req, user_confirmed=True)
    assert del_res.execution_status == ExecutionStatus.REJECTED
    assert del_res.approval_status == ApprovalStatus.BLOCKED
    assert target_file.exists()

    # Stage 5C browser DOM submission & file execution remain blocked
    for action_name, params in (
        ("submit_web_form", {"url": "https://example.com"}),
        ("open_file", {"path": str(target_file)}),
    ):
        req = ActionRequest(action_name=action_name, target="x", params=params)
        res = coordinator.execute_request(req, user_confirmed=True)
        assert res.execution_status == ExecutionStatus.REJECTED

    # Unconfirmed Level 2 file mutation blocked by PermissionGate
    mkdir_req = ActionRequest(
        action_name="create_folder",
        target=str(approved / "Unconfirmed"),
        params={"path": str(approved / "Unconfirmed")},
    )
    mkdir_res = coordinator.execute_request(mkdir_req, user_confirmed=False)
    assert mkdir_res.execution_status == ExecutionStatus.REJECTED
    assert mkdir_res.approval_status == ApprovalStatus.DENIED
    assert not (approved / "Unconfirmed").exists()

    db.close()


def test_stage4_full_and_quick_chat_voice_confirmation_and_audit(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    approved, _, _ = _setup_workspace(tmp_path)
    note_file = approved / "notes.txt"
    note_file.write_text("Stage 4 document body", encoding="utf-8")

    cfg = AppConfig(data_dir=tmp_path)
    db = DatabaseManager(cfg.storage.db_path)
    db.initialize()
    conv_repo = ConversationRepository(db)
    audit_repo = AuditLogRepository(db)

    provider = FakeAIProvider(chunks=("Fallback ", "chat"))
    manager = ProviderManager(default_provider="fake")
    manager.register(provider, set_active=True)

    gate = PermissionGate(allow_system_actions=False)
    auto_cfg = AutomationConfig(
        screenshots_dir=cfg.automation.screenshots_dir,
        approved_roots=(approved,),
    )
    auto_coord = AutomationCoordinator(
        automation_config=auto_cfg,
        permission_gate=gate,
        audit_repository=audit_repo,
    )
    intent_router = IntentRouter(
        provider_manager=manager,
        ai_config=cfg.ai,
        automation_config=auto_cfg,
        permission_gate=gate,
    )
    controller = ChatController(
        provider_manager=manager,
        repository=conv_repo,
        context_builder=ContextBuilder(),
        ai_config=cfg.ai,
        intent_router=intent_router,
        automation_coordinator=auto_coord,
    )

    # Confirm dialog displays Level 2 create_folder metadata cleanly
    folder_target = approved / "ConfirmedFolder"
    dlg_req = ActionRequest(
        action_name="create_folder",
        target=str(folder_target),
        params={"path": str(folder_target)},
    )
    dlg = AutomationConfirmationDialog(dlg_req, ActionTier.CONFIRM)
    qtbot.addWidget(dlg)
    assert "create_folder" in dlg.action_label.text()
    assert "ConfirmedFolder" in dlg.target_label.text()
    assert "Level 2" in dlg.tier_label.text()
    dlg.close()

    machine = MascotStateMachine(happy_duration_ms=200)
    ui_coord = CompanionCoordinator(machine)
    voice_mgr = _StubVoiceManager(muted=False)

    main_win = MainWindow(
        controller,
        coordinator=ui_coord,
        voice_manager=voice_mgr,  # type: ignore[arg-type]
        auto_check_health=False,
    )
    quick_chat = QuickChatPopup(
        controller,
        ui_coord,
        voice_manager=voice_mgr,  # type: ignore[arg-type]
    )
    qtbot.addWidget(main_win)
    qtbot.addWidget(quick_chat)
    quick_chat.show_near_anchor(QRect(420, 420, 96, 96))

    # 1. Voice command in MainWindow reads TXT document safely and speaks Piper feedback
    main_win._on_voice_transcript_ready(f"Read document {note_file}")
    qtbot.waitUntil(lambda: not main_win._is_streaming and not ui_coord.is_busy, timeout=3000)
    assert any("Stage 4 document body" in s for s in voice_mgr.spoken_sentences)
    assert machine.state == CompanionState.HAPPY

    # 2. Fast-path list_directory in QuickChat lists notes.txt safely
    quick_chat.input_edit.setPlainText(f"List files in {approved}")
    quick_chat.send_button.click()
    qtbot.waitUntil(
        lambda: not quick_chat._is_streaming_local and not ui_coord.is_busy, timeout=3000
    )
    assert any("notes.txt" in s for s in voice_mgr.spoken_sentences)

    # 3. Level 2 create_folder declined -> folder NOT created, DENIED logged
    quick_chat._turn_helper.set_confirm_callback(lambda _req, _tier: False)
    quick_chat.input_edit.setPlainText(f"Create folder {folder_target}")
    quick_chat.send_button.click()
    qtbot.waitUntil(
        lambda: not quick_chat._is_streaming_local and not ui_coord.is_busy, timeout=3000
    )
    assert not folder_target.exists()

    # 4. Level 2 create_folder approved -> folder created, CONFIRMED + SUCCESS logged
    quick_chat._turn_helper.set_confirm_callback(lambda _req, _tier: True)
    quick_chat.input_edit.setPlainText(f"Create folder {folder_target}")
    quick_chat.send_button.click()
    qtbot.waitUntil(
        lambda: not quick_chat._is_streaming_local and not ui_coord.is_busy, timeout=3000
    )
    assert folder_target.is_dir()

    # 5. Fast-path get_file_info reports metadata via IntentRouter
    info_route = controller.route_user_input(f"Get file info {note_file}")
    assert info_route.kind == IntentKind.ACTION
    assert info_route.request and info_route.request.action_name == "get_file_info"
    info_res = auto_coord.execute_request(info_route.request)
    assert info_res.execution_status == ExecutionStatus.SUCCESS
    assert info_res.data["extension"] == ".txt"

    # Verify SQLite audit log records every Stage 4 attempt
    logs = audit_repo.list_recent(limit=20)
    summary = {(rec.action_name, rec.approval_status, rec.execution_status) for rec in logs}
    assert ("read_document", "auto_allowed", "success") in summary
    assert ("list_directory", "auto_allowed", "success") in summary
    assert ("create_folder", "denied", "rejected") in summary
    assert ("create_folder", "confirmed", "success") in summary
    assert ("get_file_info", "auto_allowed", "success") in summary

    # Verify IntentRouter also recognizes natural-language LLM copy_file JSON safely
    copy_json = json.dumps(
        {
            "intent": "copy_file",
            "arguments": {
                "source_path": str(note_file),
                "destination_path": str(folder_target / "notes_copy.txt"),
            },
            "confidence": 0.96,
        }
    )
    provider._chunks = [copy_json]  # unused by chat() unless stubbed: test fast-path/router cleanly
    copy_route = intent_router._validate_payload(
        json.loads(copy_json),
        source="text",
        source_path="llm",
        user_confirmed=False,
    )
    assert copy_route.kind == IntentKind.ACTION
    assert copy_route.requires_confirmation is True

    quick_chat.close()
    main_win.close()
    db.close()


def test_safe_file_search_query_limit_and_cancellable_copy(tmp_path: Path) -> None:
    approved, _, _ = _setup_workspace(tmp_path)
    service = SafeFileService((approved,))

    with pytest.raises(ActionValidationError, match="maximum length"):
        service.search_files("x" * (MAX_FILE_SEARCH_QUERY_LEN + 1))

    src = approved / "large_sample.bin"
    dst = approved / "large_copy.bin"
    src.write_bytes(b"A" * 200_000)

    cancel_evt = threading.Event()
    cancel_evt.set()
    with pytest.raises(InterruptedError):
        service.copy_file(str(src), str(dst), cancel_event=cancel_evt)
    assert not dst.exists()
    assert list(approved.glob("*.nexa_part")) == []

    res = service.copy_file(str(src), str(dst))
    assert Path(str(res["destination_path"])).read_bytes() == src.read_bytes()
    assert list(approved.glob("*.nexa_part")) == []
