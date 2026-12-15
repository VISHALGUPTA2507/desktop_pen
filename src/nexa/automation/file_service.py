"""Safe local Windows file and document manager restricted to approved roots."""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import shutil
import threading
import uuid
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from nexa.core.exceptions import ActionValidationError, AutomationError, PermissionDeniedError
from nexa.security.validators import resolve_user_path_candidate, validate_approved_filesystem_path

logger = logging.getLogger(__name__)

SUPPORTED_DOCUMENT_EXTENSIONS: frozenset[str] = frozenset({".txt", ".csv", ".json", ".md"})
MAX_DOCUMENT_READ_BYTES = 2 * 1024 * 1024
MAX_FILE_SEARCH_QUERY_LEN = 160
_TRANSFER_CHUNK_BYTES = 65_536
_INVALID_FILENAME_CHARS = frozenset('<>:"/\\|?*\x00')


def _format_size(size_bytes: int) -> str:
    """Format byte size into a readable unit string."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024**2:
        return f"{size_bytes / 1024:.1f} KB"
    if size_bytes < 1024**3:
        return f"{size_bytes / (1024**2):.2f} MB"
    return f"{size_bytes / (1024**3):.2f} GB"


def _format_mtime(ts: float) -> str:
    """Format modification timestamp in local ISO-like minute precision."""
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def _normalize_extension(extension: str | None) -> str | None:
    """Normalize optional extension filter into '.ext' or None."""
    if extension is None:
        return None
    cleaned = extension.strip().lstrip(".").lower()
    if not cleaned:
        return None
    if not cleaned.isalnum() or len(cleaned) > 16:
        raise ActionValidationError("File extension filter must contain letters or digits only.")
    return f".{cleaned}"


def _entry_metadata(entry_path: Path) -> dict[str, object]:
    """Read safe filesystem metadata without following external symlinks."""
    stat_result = entry_path.lstat()
    is_dir = entry_path.is_dir()
    ext = "" if is_dir else entry_path.suffix.lower()
    size_bytes = 0 if is_dir else int(stat_result.st_size)
    return {
        "name": entry_path.name,
        "path": str(entry_path),
        "is_dir": is_dir,
        "extension": ext,
        "size_bytes": size_bytes,
        "size_human": "Folder" if is_dir else _format_size(size_bytes),
        "modified_at": _format_mtime(stat_result.st_mtime),
    }


class SafeFileService:
    """Bounded file & document operations strictly confined to AutomationConfig.approved_roots."""

    def __init__(
        self,
        approved_roots: Sequence[Path],
        *,
        max_search_results: int = 50,
        max_document_chars: int = 8000,
    ) -> None:
        self._approved_roots = tuple(root.expanduser().resolve() for root in approved_roots)
        self._max_search_results = max(1, int(max_search_results))
        self._max_document_chars = max(200, int(max_document_chars))

    def _require_approved_path(self, raw_path: str) -> Path:
        """Resolve and strictly validate path inside approved roots right before I/O."""
        candidate = resolve_user_path_candidate(raw_path, self._approved_roots)
        return validate_approved_filesystem_path(candidate, self._approved_roots)

    def _is_safe_child(self, child: Path) -> bool:
        """Return True when child is not a symlink escaping approved roots."""
        try:
            validate_approved_filesystem_path(child, self._approved_roots)
        except Exception:  # noqa: BLE001
            return False
        return True

    def list_directory(
        self,
        directory: str | None = None,
        extension: str | None = None,
        *,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, object]:
        """List files and folders inside an approved directory (or across approved roots)."""
        ext_filter = _normalize_extension(extension)
        items: list[dict[str, object]] = []

        if directory:
            target_dir = self._require_approved_path(directory)
            if not target_dir.exists():
                raise AutomationError(f"Directory '{target_dir}' does not exist.")
            if not target_dir.is_dir():
                raise AutomationError(f"'{target_dir}' is not a directory.")
            scan_dirs = [target_dir]
            scope_label = str(target_dir)
        else:
            scan_dirs = [r for r in self._approved_roots if r.exists() and r.is_dir()]
            scope_label = ", ".join(str(r) for r in scan_dirs) or "approved directories"

        for folder in scan_dirs:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Directory listing cancelled.")
            try:
                children = sorted(
                    folder.iterdir(),
                    key=lambda p: (not p.is_dir(), p.name.lower()),
                )
            except OSError as exc:
                raise AutomationError(f"Cannot read directory '{folder}': {exc}") from exc

            for child in children:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Directory listing cancelled.")
                if child.is_symlink() and not self._is_safe_child(child):
                    continue
                if not self._is_safe_child(child):
                    continue
                if ext_filter and (child.is_dir() or child.suffix.lower() != ext_filter):
                    continue
                try:
                    items.append(_entry_metadata(child))
                except OSError:
                    continue
                if len(items) >= self._max_search_results:
                    break
            if len(items) >= self._max_search_results:
                break

        if not items:
            msg = f"No matching files or folders found in {scope_label}."
        else:
            preview = ", ".join(
                f"{item['name']}/" if item["is_dir"] else str(item["name"]) for item in items[:8]
            )
            suffix = (
                f" (showing first {len(items)})" if len(items) >= self._max_search_results else ""
            )
            msg = f"Found {len(items)} item(s) in {scope_label}{suffix}: {preview}."

        return {
            "directory": scope_label,
            "count": len(items),
            "items": items,
            "message": msg,
        }

    def search_files(
        self,
        query: str,
        directory: str | None = None,
        extension: str | None = None,
        *,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, object]:
        """Search for files matching query and/or extension inside approved roots."""
        clean_query = query.strip()
        if not clean_query or "\x00" in clean_query:
            raise ActionValidationError("Search query cannot be empty.")
        if len(clean_query) > MAX_FILE_SEARCH_QUERY_LEN:
            raise ActionValidationError(
                f"Search query exceeds maximum length of {MAX_FILE_SEARCH_QUERY_LEN} characters."
            )

        ext_filter = _normalize_extension(extension)
        query_lower = clean_query.lower()
        wildcard_query = query_lower in {"*", "*.*"}

        if directory:
            root_dir = self._require_approved_path(directory)
            if not root_dir.exists() or not root_dir.is_dir():
                raise AutomationError(f"Search directory '{root_dir}' does not exist.")
            search_roots = [root_dir]
        else:
            search_roots = [r for r in self._approved_roots if r.exists() and r.is_dir()]

        matches: list[dict[str, object]] = []
        for root in search_roots:
            for current_dir, dirnames, filenames in os.walk(root, followlinks=False):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("File search cancelled.")

                current_path = Path(current_dir)
                # Prune symlinked or protected child directories before descending.
                safe_subdirs: list[str] = []
                for dname in sorted(dirnames):
                    sub = current_path / dname
                    if not sub.is_symlink() and self._is_safe_child(sub):
                        safe_subdirs.append(dname)
                        if (
                            not ext_filter
                            and not wildcard_query
                            and query_lower in dname.lower()
                            and len(matches) < self._max_search_results
                        ):
                            try:
                                matches.append(_entry_metadata(sub))
                            except OSError:
                                pass
                dirnames[:] = safe_subdirs

                for fname in sorted(filenames):
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("File search cancelled.")
                    file_path = current_path / fname
                    if file_path.is_symlink() and not self._is_safe_child(file_path):
                        continue
                    if not self._is_safe_child(file_path):
                        continue
                    if ext_filter and file_path.suffix.lower() != ext_filter:
                        continue
                    if not wildcard_query and query_lower not in fname.lower():
                        continue
                    try:
                        matches.append(_entry_metadata(file_path))
                    except OSError:
                        continue
                    if len(matches) >= self._max_search_results:
                        break
                if len(matches) >= self._max_search_results:
                    break
            if len(matches) >= self._max_search_results:
                break

        if not matches:
            msg = f"No files matching '{clean_query}' were found in approved folders."
        else:
            names = ", ".join(str(m["name"]) for m in matches[:6])
            msg = f"Found {len(matches)} match(es) for '{clean_query}': {names}."

        return {
            "query": clean_query,
            "extension": ext_filter,
            "count": len(matches),
            "matches": matches,
            "message": msg,
        }

    def get_file_info(self, path: str) -> dict[str, object]:
        """Validate path and report size, extension, and modification timestamp."""
        target = self._require_approved_path(path)
        if not target.exists():
            raise AutomationError(f"Path '{target}' does not exist.")
        meta = _entry_metadata(target)
        ext_display = meta["extension"] or "(none)"
        kind_label = "Folder" if meta["is_dir"] else "File"
        msg = (
            f"{kind_label} '{meta['name']}': extension {ext_display}, "
            f"size {meta['size_human']} ({meta['size_bytes']} bytes), "
            f"modified {meta['modified_at']}."
        )
        return {**meta, "message": msg}

    def read_document(
        self,
        path: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, object]:
        """Safely read bounded UTF-8 content from TXT, CSV, JSON, or MD documents."""
        target = self._require_approved_path(path)
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Document read cancelled.")

        if not target.exists():
            raise AutomationError(f"Document '{target}' does not exist.")
        if not target.is_file():
            raise AutomationError(f"'{target}' is not a regular file.")

        ext = target.suffix.lower()
        if ext not in SUPPORTED_DOCUMENT_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_DOCUMENT_EXTENSIONS))
            raise ActionValidationError(
                f"Unsupported document format '{ext or 'none'}'. "
                f"Supported formats are: {supported}."
            )

        meta = _entry_metadata(target)
        size_bytes = int(meta["size_bytes"])  # type: ignore[arg-type]
        if size_bytes > MAX_DOCUMENT_READ_BYTES:
            raise AutomationError(
                f"Document '{target.name}' ({_format_size(size_bytes)}) exceeds the "
                f"safe {_format_size(MAX_DOCUMENT_READ_BYTES)} read limit."
            )

        raw_text = target.read_text(encoding="utf-8", errors="replace")
        formatted = self._format_document_text(ext, raw_text)
        truncated = len(formatted) > self._max_document_chars
        if truncated:
            formatted = formatted[: self._max_document_chars].rstrip() + "\n... [truncated]"

        msg = (
            f"Read {target.name} ({ext}, {meta['size_human']}, "
            f"modified {meta['modified_at']}):\n{formatted}"
        )
        return {
            **meta,
            "content": formatted,
            "truncated": truncated,
            "message": msg,
        }

    def _format_document_text(self, ext: str, raw_text: str) -> str:
        """Format supported text formats safely without evaluating content."""
        if ext == ".json":
            try:
                parsed = json.loads(raw_text)
                return json.dumps(parsed, indent=2, ensure_ascii=False)
            except json.JSONDecodeError:
                return raw_text
        if ext == ".csv":
            reader = csv.reader(io.StringIO(raw_text))
            rows: list[str] = []
            for idx, row in enumerate(reader):
                if idx >= 100:
                    rows.append("... [additional CSV rows omitted]")
                    break
                rows.append(" | ".join(row))
            return "\n".join(rows) if rows else raw_text
        return raw_text

    def create_folder(self, path: str) -> dict[str, object]:
        """Create a new folder inside an approved directory after confirmation."""
        target = self._require_approved_path(path)
        # Re-validate parent chain as well before touching disk.
        self._require_approved_path(str(target.parent))
        if target.exists():
            kind = "folder" if target.is_dir() else "file"
            raise AutomationError(
                f"Cannot create folder '{target}': a {kind} already exists at that path."
            )

        try:
            target.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            raise AutomationError(f"Failed to create folder '{target}': {exc}") from exc

        logger.info("Created approved folder path=%s", target)
        return {
            "path": str(target),
            "name": target.name,
            "message": f"Created folder '{target.name}' at {target}.",
        }

    def _copy_file_cancellable(
        self,
        src: Path,
        final_dst: Path,
        *,
        cancel_event: threading.Event | None = None,
    ) -> None:
        """Copy src into final_dst in chunks via an approved temp file, honoring cancel_event."""
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("File transfer cancelled.")
        part_path = self._require_approved_path(
            str(final_dst.parent / f".{final_dst.name}.{uuid.uuid4().hex[:8]}.nexa_part")
        )
        try:
            with src.open("rb") as reader, part_path.open("wb") as writer:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("File transfer cancelled.")
                    chunk = reader.read(_TRANSFER_CHUNK_BYTES)
                    if not chunk:
                        break
                    writer.write(chunk)
            shutil.copystat(src, part_path)
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("File transfer cancelled.")
            final_checked = self._require_approved_path(str(final_dst))
            if final_checked.exists():
                raise AutomationError(
                    f"Destination '{final_checked}' already exists. Silent overwriting is blocked."
                )
            part_path.replace(final_checked)
        except BaseException:
            part_path.unlink(missing_ok=True)
            raise

    def copy_file(
        self,
        source_path: str,
        destination_path: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, object]:
        """Copy an existing file within approved directories without overwriting."""
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("File copy cancelled.")
        src, dst = self._prepare_transfer_paths(source_path, destination_path, verb="copy")
        try:
            self._copy_file_cancellable(src, dst, cancel_event=cancel_event)
        except InterruptedError:
            raise
        except AutomationError:
            raise
        except OSError as exc:
            raise AutomationError(f"Failed to copy file: {exc}") from exc

        logger.info("Copied file src=%s dst=%s", src, dst)
        return {
            "source_path": str(src),
            "destination_path": str(dst),
            "message": f"Copied '{src.name}' to {dst}.",
        }

    def move_file(
        self,
        source_path: str,
        destination_path: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, object]:
        """Move an existing file within approved directories without overwriting."""
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("File move cancelled.")
        src, dst = self._prepare_transfer_paths(source_path, destination_path, verb="move")
        try:
            try:
                src.rename(dst)
            except OSError:
                self._copy_file_cancellable(src, dst, cancel_event=cancel_event)
                if cancel_event is not None and cancel_event.is_set():
                    dst.unlink(missing_ok=True)
                    raise InterruptedError("File move cancelled.") from None
                src.unlink()
        except InterruptedError:
            raise
        except AutomationError:
            raise
        except OSError as exc:
            raise AutomationError(f"Failed to move file: {exc}") from exc

        logger.info("Moved file src=%s dst=%s", src, dst)
        return {
            "source_path": str(src),
            "destination_path": str(dst),
            "message": f"Moved '{src.name}' to {dst}.",
        }

    def rename_file(self, path: str, new_name: str) -> dict[str, object]:
        """Rename a file inside its approved directory without overwriting existing entries."""
        src = self._require_approved_path(path)
        if not src.exists():
            raise AutomationError(f"File '{src}' does not exist.")
        if src.is_dir():
            raise AutomationError("Only files can be renamed with rename_file.")

        cleaned_name = new_name.strip()
        if (
            not cleaned_name
            or cleaned_name in {".", ".."}
            or any(ch in _INVALID_FILENAME_CHARS for ch in cleaned_name)
        ):
            raise ActionValidationError(
                "New filename must be a plain valid filename without path separators."
            )

        dst = self._require_approved_path(str(src.parent / cleaned_name))
        if dst == src:
            raise AutomationError("New filename matches the current filename.")
        if dst.exists():
            raise AutomationError(
                f"Cannot rename '{src.name}' to '{cleaned_name}': target already exists."
            )

        try:
            src.rename(dst)
        except OSError as exc:
            raise AutomationError(f"Failed to rename file: {exc}") from exc

        logger.info("Renamed file src=%s dst=%s", src, dst)
        return {
            "source_path": str(src),
            "destination_path": str(dst),
            "new_name": cleaned_name,
            "message": f"Renamed '{src.name}' to '{cleaned_name}'.",
        }

    def _prepare_transfer_paths(
        self,
        source_path: str,
        destination_path: str,
        *,
        verb: str,
    ) -> tuple[Path, Path]:
        """Validate source, resolved target file, parent, and overwrite collision."""
        src = self._require_approved_path(source_path)
        if not src.exists():
            raise AutomationError(f"Source file '{src}' does not exist.")
        if not src.is_file():
            raise AutomationError(f"Only regular files can be {verb}d ('{src}' is not a file).")

        dst_candidate = self._require_approved_path(destination_path)
        if dst_candidate.exists() and dst_candidate.is_dir():
            final_dst = self._require_approved_path(str(dst_candidate / src.name))
        else:
            final_dst = dst_candidate
            if not final_dst.parent.exists() or not final_dst.parent.is_dir():
                raise AutomationError(f"Destination directory '{final_dst.parent}' does not exist.")

        if src == final_dst:
            raise AutomationError(f"Cannot {verb} a file onto itself ('{src}').")
        if final_dst.exists():
            raise AutomationError(
                f"Destination '{final_dst}' already exists. Silent overwriting is blocked."
            )
        if not self._is_safe_child(final_dst):
            raise PermissionDeniedError(f"Destination '{final_dst}' failed safety checks.")
        return src, final_dst
