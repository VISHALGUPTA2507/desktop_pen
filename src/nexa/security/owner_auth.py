"""Owner passcode authentication (PBKDF2-HMAC-SHA256) and protected-data policy."""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from nexa.core.exceptions import PermissionDeniedError, ValidationError
from nexa.storage.db import DatabaseManager

logger = logging.getLogger(__name__)

PBKDF2_ITERATIONS = 600_000
MIN_PASSCODE_LENGTH = 6
MAX_PASSCODE_LENGTH = 64
DEFAULT_MAX_FAILED_ATTEMPTS = 3
DEFAULT_LOCKOUT_SECONDS = 60
DEFAULT_SESSION_TTL_SECONDS = 180.0

_OWNER_AUTH_SCHEMA = """
CREATE TABLE IF NOT EXISTS owner_auth (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    salt_hex TEXT NOT NULL,
    hash_hex TEXT NOT NULL,
    iterations INTEGER NOT NULL CHECK (iterations >= 100000),
    failed_attempts INTEGER NOT NULL DEFAULT 0 CHECK (failed_attempts >= 0),
    locked_until_utc TEXT,
    updated_at TEXT NOT NULL
);
"""

_PROTECTED_PATH_TERMS: tuple[str, ...] = (
    "password",
    "passcode",
    "credential",
    "secret",
    "private_key",
    "privatekey",
    "apikey",
    "api_key",
    "confidential",
    "vault",
)

_PROTECTED_EXTENSIONS: frozenset[str] = frozenset({".env", ".pem", ".key", ".pfx", ".p12"})

_PROTECTED_QUERY_RE = re.compile(
    r"(?:\b(?:reveal|show|read|get|give|tell|open|access|find|list|fetch|decrypt|dump|export)\b"
    r".*\b(?:saved\s+|stored\s+|my\s+|owner\s+|all\s+)?(?:passwords?|passcodes?|credentials?|"
    r"private\s+keys?|api\s*keys?|secrets?|confidential(?:\s+files?|\s+documents?|\s+data)?|"
    r"protected(?:\s+files?|\s+documents?|\s+data)?|tokens?)\b|"
    r"\bwhat\s+(?:is|are)\s+(?:my\s+|the\s+)?(?:saved\s+)?(?:password|passcode|api\s*key|"
    r"private\s*key|secret|credential)s?\b)",
    re.IGNORECASE,
)


def is_protected_path(raw_path: str) -> bool:
    """Return True when a filesystem path or filename refers to protected owner data."""
    clean = (raw_path or "").strip()
    if not clean:
        return False
    p = Path(clean)
    if p.suffix.lower() in _PROTECTED_EXTENSIONS or p.name.lower().startswith(".env"):
        return True
    parts_lower = [part.lower() for part in p.parts if part]
    return any(term in part for part in parts_lower for term in _PROTECTED_PATH_TERMS)


def is_protected_query(user_text: str) -> bool:
    """Return True when user text requests protected credentials, secrets, or confidential data."""
    clean = " ".join((user_text or "").strip().split())
    if not clean:
        return False
    if is_protected_path(clean):
        return True
    return bool(_PROTECTED_QUERY_RE.search(clean))


@dataclass(frozen=True, slots=True)
class AuthVerificationResult:
    """Sanitized result of a local passcode verification check (never carries passcodes)."""

    verified: bool
    configured: bool
    locked_out: bool
    remaining_attempts: int
    retry_after_seconds: int
    message: str


def _hash_passcode(passcode: str, salt: bytes, iterations: int = PBKDF2_ITERATIONS) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", passcode.encode("utf-8"), salt, iterations)


def _validate_passcode_format(passcode: str) -> str:
    if not isinstance(passcode, str) or "\x00" in passcode:
        raise ValidationError("Passcode contains invalid characters.")
    if len(passcode) < MIN_PASSCODE_LENGTH:
        raise ValidationError(
            f"Owner passcode must be at least {MIN_PASSCODE_LENGTH} characters long."
        )
    if len(passcode) > MAX_PASSCODE_LENGTH:
        raise ValidationError(f"Owner passcode must be {MAX_PASSCODE_LENGTH} characters or fewer.")
    return passcode


class OwnerAuthManager:
    """Salted PBKDF2 passcode manager with rate-limited lockout and ephemeral sessions."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        *,
        session_ttl_seconds: float = DEFAULT_SESSION_TTL_SECONDS,
        max_failed_attempts: int = DEFAULT_MAX_FAILED_ATTEMPTS,
        lockout_seconds: int = DEFAULT_LOCKOUT_SECONDS,
        iterations: int = PBKDF2_ITERATIONS,
    ) -> None:
        self._db = db_manager
        self._session_ttl_seconds = max(10.0, float(session_ttl_seconds))
        self._max_failed_attempts = max(1, int(max_failed_attempts))
        self._lockout_seconds = max(5, int(lockout_seconds))
        self._iterations = max(100_000, int(iterations))
        self._session_deadline_monotonic: float = 0.0
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with self._db.connection() as conn:
            conn.execute(_OWNER_AUTH_SCHEMA)
            conn.commit()

    @property
    def is_configured(self) -> bool:
        """Return True if an owner passcode hash is configured in local SQLite."""
        with self._db.connection() as conn:
            row = conn.execute("SELECT 1 FROM owner_auth WHERE id = 1").fetchone()
            return row is not None

    def is_authorized(self) -> bool:
        """Return True only while an active verified in-memory session has not expired."""
        if not self.is_configured:
            self._session_deadline_monotonic = 0.0
            return False
        if self._session_deadline_monotonic <= 0.0:
            return False
        if time.monotonic() >= self._session_deadline_monotonic:
            self._session_deadline_monotonic = 0.0
            return False
        return True

    def touch_session(self) -> None:
        """Refresh the inactivity window only when already authorized."""
        if self.is_authorized():
            self._session_deadline_monotonic = time.monotonic() + self._session_ttl_seconds

    def revoke_session(self) -> None:
        """Immediately expire the active in-memory owner session."""
        self._session_deadline_monotonic = 0.0

    def remaining_session_seconds(self) -> int:
        """Return remaining seconds on the active ephemeral authorization session."""
        if not self.is_authorized():
            return 0
        return max(0, int(self._session_deadline_monotonic - time.monotonic()))

    def set_passcode(
        self,
        new_passcode: str,
        *,
        current_passcode: str | None = None,
    ) -> None:
        """Create or rotate the owner passcode storing only a salted PBKDF2-SHA256 hash."""
        validated = _validate_passcode_format(new_passcode)
        if self.is_configured:
            if not current_passcode:
                raise PermissionDeniedError(
                    "Current owner passcode is required before changing it."
                )
            check = self.verify_passcode(current_passcode)
            if not check.verified:
                raise PermissionDeniedError(check.message)

        salt = os.urandom(16)
        digest = _hash_passcode(validated, salt, self._iterations)
        now_iso = datetime.now(UTC).isoformat()

        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT INTO owner_auth (
                    id, salt_hex, hash_hex, iterations,
                    failed_attempts, locked_until_utc, updated_at
                )
                VALUES (1, ?, ?, ?, 0, NULL, ?)
                ON CONFLICT(id) DO UPDATE SET
                    salt_hex = excluded.salt_hex,
                    hash_hex = excluded.hash_hex,
                    iterations = excluded.iterations,
                    failed_attempts = 0,
                    locked_until_utc = NULL,
                    updated_at = excluded.updated_at
                """,
                (salt.hex(), digest.hex(), self._iterations, now_iso),
            )
            conn.commit()
        self.revoke_session()
        logger.info("Owner passcode hash updated successfully.")

    def verify_passcode(self, candidate: str) -> AuthVerificationResult:
        """Verify an owner passcode locally in constant time without logging candidate text."""
        with self._db.connection() as conn:
            row = conn.execute(
                """
                SELECT salt_hex, hash_hex, iterations, failed_attempts, locked_until_utc
                FROM owner_auth
                WHERE id = 1
                """
            ).fetchone()

            if row is None:
                self.revoke_session()
                return AuthVerificationResult(
                    verified=False,
                    configured=False,
                    locked_out=False,
                    remaining_attempts=0,
                    retry_after_seconds=0,
                    message="Owner passcode is not configured. Set one in Settings first.",
                )

            now_utc = datetime.now(UTC)
            locked_until_raw = row["locked_until_utc"]
            if locked_until_raw:
                try:
                    locked_until = datetime.fromisoformat(str(locked_until_raw))
                    if now_utc < locked_until:
                        retry_sec = max(1, int((locked_until - now_utc).total_seconds()))
                        self.revoke_session()
                        return AuthVerificationResult(
                            verified=False,
                            configured=True,
                            locked_out=True,
                            remaining_attempts=0,
                            retry_after_seconds=retry_sec,
                            message=(
                                f"Too many incorrect attempts. Try again in {retry_sec} second(s)."
                            ),
                        )
                    # Lockout expired -> reset failed attempt counter cleanly.
                    conn.execute(
                        "UPDATE owner_auth SET failed_attempts = 0, locked_until_utc = NULL "
                        "WHERE id = 1"
                    )
                    conn.commit()
                    failed_attempts = 0
                except ValueError:
                    failed_attempts = int(row["failed_attempts"])
            else:
                failed_attempts = int(row["failed_attempts"])

            if not isinstance(candidate, str) or not candidate:
                return self._record_failure(conn, failed_attempts, now_utc)

            salt = bytes.fromhex(str(row["salt_hex"]))
            expected_digest = bytes.fromhex(str(row["hash_hex"]))
            iterations = int(row["iterations"])
            computed = _hash_passcode(candidate, salt, iterations)

            if hmac.compare_digest(computed, expected_digest):
                conn.execute(
                    "UPDATE owner_auth SET failed_attempts = 0, locked_until_utc = NULL, "
                    "updated_at = ? WHERE id = 1",
                    (now_utc.isoformat(),),
                )
                conn.commit()
                self._session_deadline_monotonic = time.monotonic() + self._session_ttl_seconds
                logger.info("Owner authorization session granted.")
                return AuthVerificationResult(
                    verified=True,
                    configured=True,
                    locked_out=False,
                    remaining_attempts=self._max_failed_attempts,
                    retry_after_seconds=0,
                    message="Owner authorization verified.",
                )

            return self._record_failure(conn, failed_attempts, now_utc)

    def _record_failure(
        self,
        conn,
        current_failures: int,
        now_utc: datetime,
    ) -> AuthVerificationResult:
        self.revoke_session()
        new_failures = current_failures + 1
        if new_failures >= self._max_failed_attempts:
            lock_until = now_utc + timedelta(seconds=self._lockout_seconds)
            conn.execute(
                "UPDATE owner_auth SET failed_attempts = ?, locked_until_utc = ?, "
                "updated_at = ? WHERE id = 1",
                (new_failures, lock_until.isoformat(), now_utc.isoformat()),
            )
            conn.commit()
            logger.warning(
                "Owner passcode locked out for %d seconds after repeated failures.",
                self._lockout_seconds,
            )
            return AuthVerificationResult(
                verified=False,
                configured=True,
                locked_out=True,
                remaining_attempts=0,
                retry_after_seconds=self._lockout_seconds,
                message=(
                    "Incorrect passcode. Authorization temporarily locked for "
                    f"{self._lockout_seconds} second(s)."
                ),
            )

        remaining = self._max_failed_attempts - new_failures
        conn.execute(
            "UPDATE owner_auth SET failed_attempts = ?, updated_at = ? WHERE id = 1",
            (new_failures, now_utc.isoformat()),
        )
        conn.commit()
        logger.warning("Owner passcode verification failed (%d attempt(s) left).", remaining)
        return AuthVerificationResult(
            verified=False,
            configured=True,
            locked_out=False,
            remaining_attempts=remaining,
            retry_after_seconds=0,
            message=f"Incorrect owner passcode ({remaining} attempt(s) remaining).",
        )
