"""Masked PySide6 modal dialogs for setting and verifying the owner passcode."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from nexa.core.exceptions import NexaError
from nexa.security.owner_auth import MIN_PASSCODE_LENGTH, OwnerAuthManager


class OwnerPasscodeDialog(QDialog):
    """Masked passcode input dialog (never logs, exposes, or persists entered passcodes)."""

    def __init__(
        self,
        owner_auth: OwnerAuthManager,
        *,
        setup_mode: bool = False,
        reason: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._owner_auth = owner_auth
        self._setup_mode = setup_mode
        self._verified = False
        self.setObjectName("OwnerPasscodeDialog")
        self.setMinimumWidth(380)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        if setup_mode:
            is_changing = owner_auth.is_configured
            self.setWindowTitle("Change Owner Passcode" if is_changing else "Set Owner Passcode")
            intro = (
                "Protect private credentials and confidential files with a local owner passcode "
                f"(at least {MIN_PASSCODE_LENGTH} characters). Stored only as a salted PBKDF2 hash."
            )
            title = QLabel(self.windowTitle(), self)
            title.setObjectName("ChatTitleLabel")
            layout.addWidget(title)

            desc = QLabel(intro, self)
            desc.setObjectName("BrandSubtitle")
            desc.setWordWrap(True)
            layout.addWidget(desc)

            self.current_input: QLineEdit | None = None
            if is_changing:
                layout.addWidget(QLabel("Current Passcode:", self))
                self.current_input = QLineEdit(self)
                self.current_input.setEchoMode(QLineEdit.EchoMode.Password)
                self.current_input.setPlaceholderText("Enter current passcode")
                layout.addWidget(self.current_input)

            layout.addWidget(QLabel("New Passcode:", self))
            self.new_input = QLineEdit(self)
            self.new_input.setEchoMode(QLineEdit.EchoMode.Password)
            self.new_input.setPlaceholderText(f"Minimum {MIN_PASSCODE_LENGTH} characters")
            layout.addWidget(self.new_input)

            layout.addWidget(QLabel("Confirm New Passcode:", self))
            self.confirm_input = QLineEdit(self)
            self.confirm_input.setEchoMode(QLineEdit.EchoMode.Password)
            self.confirm_input.setPlaceholderText("Re-enter new passcode")
            layout.addWidget(self.confirm_input)

            self.status_label = QLabel("", self)
            self.status_label.setObjectName("BrandSubtitle")
            self.status_label.setWordWrap(True)
            layout.addWidget(self.status_label)

            btn_row = QHBoxLayout()
            btn_row.addStretch(1)
            cancel_btn = QPushButton("Cancel", self)
            cancel_btn.clicked.connect(self.reject)
            self.submit_btn = QPushButton("Save Passcode", self)
            self.submit_btn.setObjectName("PrimaryButton")
            self.submit_btn.setDefault(True)
            self.submit_btn.clicked.connect(self._on_save_passcode)
            btn_row.addWidget(cancel_btn)
            btn_row.addWidget(self.submit_btn)
            layout.addLayout(btn_row)
        else:
            self.setWindowTitle("Owner Authorization Required")
            title = QLabel("Owner Passcode Required", self)
            title.setObjectName("ChatTitleLabel")
            layout.addWidget(title)

            desc = QLabel(
                reason
                or "Protected information requires owner verification. "
                "Passcodes are never logged or sent to AI.",
                self,
            )
            desc.setObjectName("BrandSubtitle")
            desc.setWordWrap(True)
            layout.addWidget(desc)

            self.verify_input = QLineEdit(self)
            self.verify_input.setEchoMode(QLineEdit.EchoMode.Password)
            self.verify_input.setPlaceholderText("Enter owner passcode")
            layout.addWidget(self.verify_input)

            self.status_label = QLabel("", self)
            self.status_label.setObjectName("BrandSubtitle")
            self.status_label.setWordWrap(True)
            layout.addWidget(self.status_label)

            btn_row = QHBoxLayout()
            btn_row.addStretch(1)
            cancel_btn = QPushButton("Cancel", self)
            cancel_btn.clicked.connect(self.reject)
            self.submit_btn = QPushButton("Authorize", self)
            self.submit_btn.setObjectName("PrimaryButton")
            self.submit_btn.setDefault(True)
            self.submit_btn.clicked.connect(self._on_verify_passcode)
            btn_row.addWidget(cancel_btn)
            btn_row.addWidget(self.submit_btn)
            layout.addLayout(btn_row)
            self.verify_input.setFocus()

    @property
    def is_verified(self) -> bool:
        """Return True when passcode verification succeeded in this dialog."""
        return self._verified

    def _on_verify_passcode(self) -> None:
        entered = self.verify_input.text()
        self.verify_input.clear()
        res = self._owner_auth.verify_passcode(entered)
        if res.verified:
            self._verified = True
            self.accept()
            return
        self.status_label.setText(res.message)
        if res.locked_out:
            self.submit_btn.setEnabled(False)
        else:
            self.verify_input.setFocus()

    def _on_save_passcode(self) -> None:
        cur = self.current_input.text() if self.current_input is not None else None
        new_pw = self.new_input.text()
        confirm_pw = self.confirm_input.text()
        if new_pw != confirm_pw:
            self.status_label.setText("New passcode entries do not match.")
            return
        try:
            self._owner_auth.set_passcode(new_pw, current_passcode=cur)
        except NexaError as exc:
            self.status_label.setText(str(exc))
            return
        finally:
            if self.current_input is not None:
                self.current_input.clear()
            self.new_input.clear()
            self.confirm_input.clear()
        self._verified = True
        self.accept()

    @classmethod
    def prompt_verify(
        cls,
        owner_auth: OwnerAuthManager,
        *,
        reason: str = "",
        parent: QWidget | None = None,
    ) -> bool:
        """Display masked owner passcode prompt and return True only if verified."""
        dialog = cls(owner_auth, setup_mode=False, reason=reason, parent=parent)
        return dialog.exec() == QDialog.DialogCode.Accepted and dialog.is_verified

    @classmethod
    def prompt_setup(
        cls,
        owner_auth: OwnerAuthManager,
        *,
        parent: QWidget | None = None,
    ) -> bool:
        """Display masked owner passcode setup/change dialog."""
        dialog = cls(owner_auth, setup_mode=True, parent=parent)
        return dialog.exec() == QDialog.DialogCode.Accepted and dialog.is_verified
