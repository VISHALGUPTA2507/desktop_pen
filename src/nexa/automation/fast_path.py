"""Deterministic fast-path parser for common NEXA automation commands."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

_POLITE_PREFIX_RE = re.compile(
    r"^(?:(?:hey|hi)\s+nexa[,:\s]+|nexa[,:\s]+|(?:please\s+)?(?:can|could|would)\s+you\s+|please\s+)+",
    re.IGNORECASE,
)

_TRAILING_PUNCT_RE = re.compile(r"[\s.?!]+$")

_EXPLICIT_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_BARE_DOMAIN_RE = re.compile(
    r"^(?:www\.)?[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z]{2,})+(?:/\S*)?$",
    re.IGNORECASE,
)
_TRAILING_DATETIME_RE = re.compile(
    r"^(?P<head>.+?)(?:\s+(?:on|by|for|before))?\s+"
    r"(?P<when>(?:day\s+after\s+tomorrow|today|tomorrow|"
    r"next\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|month)|"
    r"(?:in|after)\s+\d+\s+(?:minute|minutes|min|mins|hour|hours|hr|hrs|day|days|week|weeks)|"
    r"\d{1,2}\s+[a-z]+\s+\d{4}|[a-z]+\s+\d{1,2},?\s+\d{4}|\d{4}-\d{2}-\d{2})"
    r"(?:\s+at\s+(?:\d{1,2}(?::\d{2})?\s*(?:am|pm)|\d{1,2}:\d{2}|noon|midnight))?)$",
    re.IGNORECASE,
)
_TRAILING_TIME_ONLY_RE = re.compile(
    r"^(?P<head>.+?)\s+at\s+(?P<when>\d{1,2}(?::\d{2})?\s*(?:am|pm)|\d{1,2}:\d{2}|noon|midnight)$",
    re.IGNORECASE,
)

_APP_ALIASES: dict[str, str] = {
    "chrome": "chrome",
    "google chrome": "chrome",
    "browser": "chrome",
    "vscode": "vscode",
    "vs code": "vscode",
    "visual studio code": "vscode",
    "code": "vscode",
    "notepad": "notepad",
    "notebook": "notepad",
    "calculator": "calculator",
    "calc": "calculator",
    "explorer": "explorer",
    "file explorer": "explorer",
    "windows explorer": "explorer",
}


@dataclass(frozen=True, slots=True)
class FastPathMatch:
    """Deterministic classification produced without calling the LLM."""

    intent: str
    arguments: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    clarification_prompt: str | None = None


def _normalize_command(text: str) -> str:
    """Normalize whitespace, polite prefixes, and trailing punctuation."""
    cleaned = " ".join(text.strip().split())
    cleaned = _POLITE_PREFIX_RE.sub("", cleaned).strip()
    cleaned = _TRAILING_PUNCT_RE.sub("", cleaned).strip()
    if re.match(r"^(?:open|launch|start|close|exit|quit)\b", cleaned, re.IGNORECASE):
        cleaned = re.sub(r"\s+for\s+me$", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned


_KNOWN_SITE_URLS: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "google": "https://www.google.com",
    "github": "https://github.com",
    "gmail": "https://mail.google.com",
    "wikipedia": "https://www.wikipedia.org",
    "reddit": "https://www.reddit.com",
}


def _normalize_url_candidate(raw: str) -> str:
    """Convert a domain token or known site keyword into an HTTPS URL."""
    token = raw.strip().strip("\"'<>")
    known = _KNOWN_SITE_URLS.get(token.lower())
    if known is not None:
        return known
    if token.lower().startswith(("http://", "https://")):
        return token
    if _BARE_DOMAIN_RE.match(token):
        return f"https://{token}"
    return token


def _infer_memory_category(text: str) -> str:
    low = text.lower()
    if any(
        w in low for w in ("prefer", "preference", "favorite", "like", "dislike", "love", "hate")
    ):
        return "preference"
    if any(w in low for w in ("every day", "every morning", "every evening", "routine", "habit")):
        return "habit"
    if any(w in low for w in ("project", "repo", "codebase", "working on")):
        return "project"
    if any(w in low for w in ("always respond", "always answer", "always reply", "rule", "format")):
        return "instruction"
    return "fact"


def _split_trailing_datetime(text: str) -> tuple[str, str | None]:
    match = _TRAILING_DATETIME_RE.match(text)
    if match:
        return match.group("head").strip(), match.group("when").strip()
    time_match = _TRAILING_TIME_ONLY_RE.match(text)
    if time_match:
        return time_match.group("head").strip(), f"at {time_match.group('when').strip()}"
    return text.strip(), None


_INTERROGATIVE_PREFIX_RE = re.compile(
    r"^(?:can|could|would|will|do|did|are|is|have|may|might)\s+you\b",
    re.IGNORECASE,
)


def _is_question_form(raw_text: str) -> bool:
    """Return True when raw user text is phrased as an interrogative question."""
    trimmed = " ".join(raw_text.strip().split())
    return trimmed.endswith("?") or bool(_INTERROGATIVE_PREFIX_RE.match(trimmed))


def _parse_phase5_fast_path(
    normalized: str,
    lower: str,
    *,
    is_question: bool = False,
) -> FastPathMatch | None:
    """Parse deterministic Personal Memory, Task Management, and Reminder commands."""
    # --- A. Memory commands ---
    if re.fullmatch(r"forget(?:\s+(?:it|that|this|memory|a\s+memory))?", lower):
        return FastPathMatch(
            intent="forget_memory",
            arguments={},
            confidence=0.5,
            clarification_prompt="Which saved memory or preference would you like me to forget?",
        )

    forget_match = re.match(
        r"^forget\s+(?:about\s+)?(?:that\s+)?(?:the\s+memory\s+(?:of|about)\s+)?(.+)$",
        normalized,
        re.IGNORECASE,
    )
    if forget_match:
        target = forget_match.group(1).strip().strip("\"'")
        if target:
            return FastPathMatch(intent="forget_memory", arguments={"identifier": target})

    if re.fullmatch(
        r"(?:what\s+do\s+you\s+remember(?:\s+about\s+me)?|"
        r"(?:show|list|view)\s+(?:all\s+)?(?:my\s+)?(?:saved\s+)?memories)",
        lower,
    ):
        return FastPathMatch(intent="list_memories", arguments={})

    mem_cat_match = re.fullmatch(
        r"(?:what\s+do\s+you\s+remember\s+about\s+(?:my\s+)?|"
        r"(?:show|list|view)\s+(?:my\s+)?saved\s+|(?:show|list|view)\s+my\s+)"
        r"(preferences?|facts?|projects?|habits?|instructions?)",
        lower,
    )
    if mem_cat_match:
        cat_raw = mem_cat_match.group(1).rstrip("s")
        return FastPathMatch(intent="list_memories", arguments={"category": cat_raw})

    mem_query_match = re.match(
        r"^(?:what\s+do\s+you\s+remember\s+about|"
        r"search\s+(?:my\s+)?memor(?:y|ies)\s+(?:for|about)|"
        r"find\s+(?:my\s+)?memor(?:y|ies)\s+(?:for|about))\s+(.+)$",
        normalized,
        re.IGNORECASE,
    )
    if mem_query_match:
        topic = mem_query_match.group(1).strip().strip("\"'")
        if topic:
            return FastPathMatch(intent="search_memories", arguments={"query": topic})

    remember_match = (
        None
        if is_question
        else re.match(
            r"^(?:remember(?:\s+that)?|save\s+(?:this\s+)?(?:memory|preference|fact|note)\s*:?)\s+(.+)$",
            normalized,
            re.IGNORECASE,
        )
    )
    if remember_match:
        content = remember_match.group(1).strip().strip("\"'")
        if content:
            return FastPathMatch(
                intent="remember_memory",
                arguments={"content": content, "category": _infer_memory_category(content)},
            )

    update_mem_match = (
        None
        if is_question
        else re.match(
            r"^update\s+(?:my\s+)?(?P<target>(?:saved\s+)?(?:memory|preference|preferred\s+[^,]+|"
            r"fact|habit|project|instruction|editor|theme|language|city)(?:\s+for\s+\S+)?)\s+"
            r"(?:to|as)\s+(?P<val>.+)$",
            normalized,
            re.IGNORECASE,
        )
    )
    if update_mem_match:
        target = update_mem_match.group("target").strip()
        val = update_mem_match.group("val").strip().strip("\"'")
        if target and val:
            clean_target = re.sub(
                r"^(?:saved\s+)?memory\s+(?:for|about)\s+", "", target, flags=re.I
            )
            return FastPathMatch(
                intent="update_memory",
                arguments={
                    "identifier": clean_target,
                    "content": f"{clean_target}: {val}",
                    "category": _infer_memory_category(f"{clean_target} {val}"),
                },
            )

    # --- B. Reminder commands ---
    if re.fullmatch(
        r"(?:show|list|view|what\s+are)\s+(?:all\s+)?(?:my\s+)?(?:active|upcoming)\s+reminders?|"
        r"(?:show|list|view)\s+(?:my\s+)?reminders?",
        lower,
    ):
        return FastPathMatch(intent="list_reminders", arguments={"status": "scheduled"})

    rem_status_match = re.fullmatch(
        r"(?:show|list|view|what\s+are)\s+(?:all\s+)?(?:my\s+)?"
        r"(triggered|notified|completed|cancelled|dismissed|snoozed)\s+reminders?",
        lower,
    )
    if rem_status_match:
        return FastPathMatch(
            intent="list_reminders",
            arguments={"status": rem_status_match.group(1)},
        )

    snooze_match = re.fullmatch(
        r"snooze(?:\s+(?:this|the|current))?\s+reminder(?:\s+(.+?))?"
        r"(?:\s+for\s+(\d+)\s*(?:minute|minutes|min|mins))?",
        lower,
    )
    if snooze_match:
        snooze_args: dict[str, Any] = {}
        ident = (snooze_match.group(1) or "").strip()
        if ident and ident not in {"this", "current"}:
            snooze_args["identifier"] = ident
        if snooze_match.group(2):
            snooze_args["minutes"] = int(snooze_match.group(2))
        else:
            snooze_args["minutes"] = 10
        return FastPathMatch(intent="snooze_reminder", arguments=snooze_args)

    complete_rem_match = re.fullmatch(
        r"(?:complete|finish|mark)\s+(?:this\s+|the\s+)?reminder(?:\s+(.+?))?(?:\s+as\s+completed?)?",
        lower,
    )
    if complete_rem_match:
        rem_args: dict[str, Any] = {}
        ident = (complete_rem_match.group(1) or "").strip()
        if ident and ident not in {"this", "current"}:
            rem_args["identifier"] = ident
        return FastPathMatch(intent="complete_reminder", arguments=rem_args)

    dismiss_rem_match = re.fullmatch(
        r"dismiss\s+(?:(?:this|the|current)\s+)?reminder(?:\s+(.+))?",
        lower,
    )
    if dismiss_rem_match:
        dismiss_args: dict[str, Any] = {}
        ident = (dismiss_rem_match.group(1) or "").strip()
        if ident and ident not in {"this", "current"}:
            dismiss_args["identifier"] = ident
        return FastPathMatch(intent="dismiss_reminder", arguments=dismiss_args)

    cancel_rem_match = re.fullmatch(
        r"cancel\s+(?:(?:this|the|current)\s+)?reminder(?:\s+(.+))?",
        lower,
    )
    if cancel_rem_match:
        cancel_args: dict[str, Any] = {}
        ident = (cancel_rem_match.group(1) or "").strip()
        if ident and ident not in {"this", "current"}:
            cancel_args["identifier"] = ident
        return FastPathMatch(intent="cancel_reminder", arguments=cancel_args)

    if re.fullmatch(r"delete\s+(?:this\s+|the\s+|my\s+)?reminder", lower):
        return FastPathMatch(
            intent="delete_reminder",
            arguments={},
            confidence=0.5,
            clarification_prompt="Which reminder ID or title would you like me to delete?",
        )

    del_rem_match = re.match(
        r"^delete\s+(?:the\s+|my\s+)?reminder\s+(?:#)?(.+)$",
        normalized,
        re.IGNORECASE,
    )
    if del_rem_match:
        ident = del_rem_match.group(1).strip().strip("\"'")
        if ident:
            return FastPathMatch(intent="delete_reminder", arguments={"identifier": ident})

    get_rem_match = re.match(
        r"^(?:get|show|view)(?:\s+details\s+(?:for|of))?\s+(?:the\s+|my\s+)?reminder\s+(?:#)?(.+)$",
        normalized,
        re.IGNORECASE,
    )
    if get_rem_match:
        ident = get_rem_match.group(1).strip().strip("\"'")
        if ident:
            return FastPathMatch(intent="get_reminder", arguments={"identifier": ident})

    remind_match = re.match(
        r"^remind\s+me\s+(?:to\s+|about\s+)?(.+)$",
        normalized,
        re.IGNORECASE,
    )
    if remind_match:
        body = remind_match.group(1).strip()
        title_part, when_part = _split_trailing_datetime(body)
        if not when_part or not title_part:
            return FastPathMatch(
                intent="create_reminder",
                arguments={},
                confidence=0.5,
                clarification_prompt=(
                    "What should I remind you about, and when (for example, "
                    "'today at 5 PM' or 'tomorrow at 6 PM')?"
                ),
            )
        return FastPathMatch(
            intent="create_reminder",
            arguments={"title": title_part.strip("\"'"), "remind_at": when_part},
        )

    # --- C. Task commands ---
    if re.fullmatch(
        r"(?:what\s+tasks\s+are\s+overdue|(?:show|list)\s+(?:my\s+)?overdue\s+tasks?)", lower
    ):
        return FastPathMatch(intent="list_tasks", arguments={"overdue_only": True})

    task_list_match = re.fullmatch(
        r"(?:show|list|view|what\s+are)\s+(?:all\s+)?(?:my\s+)?"
        r"(?:(pending|in_progress|completed|cancelled|high|urgent|medium|low)\s+)?tasks?",
        lower,
    )
    if task_list_match:
        filt = task_list_match.group(1)
        args: dict[str, Any] = {}
        if filt in {"pending", "in_progress", "completed", "cancelled"}:
            args["status"] = filt
        elif filt in {"high", "urgent", "medium", "low"}:
            args["priority"] = filt
        return FastPathMatch(intent="list_tasks", arguments=args)

    task_search_match = re.match(
        r"^(?:search|find)\s+(?:my\s+)?tasks?\s+(?:for|about|named|called)\s+(.+)$",
        normalized,
        re.IGNORECASE,
    )
    if task_search_match:
        q = task_search_match.group(1).strip().strip("\"'")
        if q:
            return FastPathMatch(intent="search_tasks", arguments={"query": q})

    complete_task_match = re.match(
        r"^(?:mark\s+(?:my\s+|the\s+)?(?P<a>.+?)(?:\s+task)?\s+(?:as\s+)?(?:completed?|done)|"
        r"(?:complete|finish)\s+(?:my\s+|the\s+)?(?:(?P<b>.+?)\s+task|task\s+(?P<c>.+?)))$",
        normalized,
        re.IGNORECASE,
    )
    if complete_task_match:
        ident = (
            (
                complete_task_match.group("a")
                or complete_task_match.group("b")
                or complete_task_match.group("c")
                or ""
            )
            .strip()
            .strip("\"'")
        )
        if ident:
            return FastPathMatch(intent="complete_task", arguments={"identifier": ident})

    cancel_task_match = re.match(
        r"^cancel\s+(?:my\s+|the\s+)?(?:(?P<a>.+?)\s+task|task\s+(?P<b>.+?))$",
        normalized,
        re.IGNORECASE,
    )
    if cancel_task_match:
        ident = (
            (cancel_task_match.group("a") or cancel_task_match.group("b") or "")
            .strip()
            .strip("\"'")
        )
        if ident:
            return FastPathMatch(intent="cancel_task", arguments={"identifier": ident})

    if re.fullmatch(r"delete\s+(?:this\s+|the\s+|my\s+)?task", lower):
        return FastPathMatch(
            intent="delete_task",
            arguments={},
            confidence=0.5,
            clarification_prompt="Which task ID or title would you like me to delete?",
        )

    del_task_match = re.match(
        r"^delete\s+(?:the\s+|my\s+)?(?:(?P<a>.+?)\s+task|task\s+(?:#)?(?P<b>.+?))$",
        normalized,
        re.IGNORECASE,
    )
    if del_task_match:
        ident = (del_task_match.group("a") or del_task_match.group("b") or "").strip().strip("\"'")
        if ident:
            return FastPathMatch(intent="delete_task", arguments={"identifier": ident})

    get_task_match = re.match(
        r"^(?:get|show|view)(?:\s+details\s+(?:for|of))?\s+(?:the\s+|my\s+)?task\s+(?:#)?(.+)$",
        normalized,
        re.IGNORECASE,
    )
    if get_task_match:
        ident = get_task_match.group(1).strip().strip("\"'")
        if ident:
            return FastPathMatch(intent="get_task", arguments={"identifier": ident})

    bare_update_task_match = re.fullmatch(
        r"update\s+(?:my\s+|the\s+)?(?:(?P<a>.+?)\s+task|task\s+(?:#)?(?P<b>.+?))",
        normalized,
        re.IGNORECASE,
    )
    if bare_update_task_match:
        ident = (
            (bare_update_task_match.group("a") or bare_update_task_match.group("b") or "")
            .strip()
            .strip("\"'")
        )
        return FastPathMatch(
            intent="update_task",
            arguments={},
            confidence=0.5,
            clarification_prompt=(
                f"What would you like to update on your '{ident}' task "
                "(title, priority, or due date)?"
                if ident
                else "Which task would you like to update, and what should change?"
            ),
        )

    create_task_match = re.match(
        r"^(?:create|add|new)\s+(?:an?\s+)?(?:(low|medium|high|urgent)(?:[-\s]+priority)?\s+)?"
        r"task\s*(?:to|:)?\s*(.+)$",
        normalized,
        re.IGNORECASE,
    )
    if create_task_match:
        prio = (create_task_match.group(1) or "medium").lower()
        body = create_task_match.group(2).strip().strip("\"'")
        title_part, due_part = _split_trailing_datetime(body)
        task_args: dict[str, Any] = {"title": title_part or body, "priority": prio}
        if due_part:
            task_args["due_at"] = due_part
        return FastPathMatch(intent="create_task", arguments=task_args)

    schedule_task_match = re.match(
        r"^schedule\s+(?:(?:an?\s+)?(?:(low|medium|high|urgent)(?:[-\s]+priority)?\s+)?task\s+"
        r"(?:to\s+)?)?(?P<body>.+)$",
        normalized,
        re.IGNORECASE,
    )
    if schedule_task_match:
        prio = (schedule_task_match.group(1) or "medium").lower()
        body = schedule_task_match.group("body").strip().strip("\"'")
        title_part, due_part = _split_trailing_datetime(body)
        explicit_task_kw = bool(re.match(r"^schedule\s+(?:an?\s+)?(?:\w+\s+)?task\b", lower))
        if body and (due_part or explicit_task_kw):
            sched_args: dict[str, Any] = {"title": title_part or body, "priority": prio}
            if due_part:
                sched_args["due_at"] = due_part
            return FastPathMatch(intent="create_task", arguments=sched_args)

    return None


_INPUT_TARGET_RE = re.compile(
    r"^(?:notepad|notebook|chrome|google\s+chrome|vscode|vs\s+code|calculator|calc|"
    r"explorer|file\s+explorer|powershell(?:\.exe)?|cmd(?:\.exe)?)$",
    re.IGNORECASE,
)
_NOTEPAD_REF_RE = re.compile(r"\b(?:notepad|notebook)\b", re.IGNORECASE)
_NOTE_WRITE_VERB_RE = re.compile(
    r"\b(?:type|write|note|put|record|enter|explain|describe|summarize|research)\b",
    re.IGNORECASE,
)
_TOPIC_CUE_RE = re.compile(
    r"^(?:(?:open|launch|start)\s+(?:(?:a\s+)?new\s+(?:tab|note)\s+in\s+|the\s+)?"
    r"(?:notepad|notebook)\s*(?:,|then|\band\b)\s*(?:then\s+)?)?"
    r"(?:please\s+)?(?:(?:search(?:\s+online|\s+the\s+web|\s+on\s+internet|"
    r"\s+from\s+(?:the\s+)?internet)?\s*(?:and\s+)?)|"
    r"(?:type|write|explain|describe|note|summarize)\s+)+"
    r"(?:a\s+|an\s+|the\s+)?(?:(?:note|notes|explanation|summary|description|"
    r"overview|details|essay|paragraph|matter)\s+(?:on|about|for|of)\s+|"
    r"about\s+|on\s+|for\s+)?(?P<topic>.+?)"
    r"(?:\s+(?:in|into|on)\s+(?:my\s+|the\s+)?(?:notepad|notebook|it))?$",
    re.IGNORECASE,
)


def _extract_note_items(lower: str) -> list[str]:
    items: list[str] = []
    if re.search(
        r"\b(?:about\s+your\s*self|self[-\s]+intro(?:duction)?|"
        r"about\s+you|who\s+(?:are|r)\s+you|introduce\s+your\s*self)\b",
        lower,
    ):
        items.append("self_intro")
    if re.search(
        r"\b(?:current\s+date|present\s+date|today'?s\s+date|"
        r"what(?:'s|\s+is)\s+(?:the\s+)?date|local\s+date|and\s+date|,\s*date)\b",
        lower,
    ):
        items.append("date")
    if re.search(
        r"\b(?:current\s+time|present\s+time|time\s+now|"
        r"what(?:'s|\s+is)\s+(?:the\s+)?time|local\s+time|and\s+time|,\s*time)\b",
        lower,
    ):
        items.append("time")
    if re.search(r"\b(?:cpu|processor)(?:\s+usage|\s+status)?\b", lower):
        items.append("cpu")
    if re.search(r"\b(?:ram|memory)(?:\s+usage|\s+status)?\b", lower):
        items.append("ram")
    if re.search(r"\b(?:storage|disk\s+space|disk\s+usage)\b", lower):
        items.append("storage")
    if re.search(r"\bbattery(?:\s+status|\s+level|\s+percentage)?\b", lower):
        items.append("battery")
    if re.search(r"\bwi-?fi(?:\s+status|\s+connection)?\b", lower):
        items.append("wifi")
    return items


def _has_topic_generation_cue(lower: str) -> bool:
    return bool(
        re.search(
            r"\b(?:explain|describe|summarize|research)\b|"
            r"\b(?:type|write|note|put)\s+(?:a\s+|an\s+|the\s+)?"
            r"(?:(?:note|notes|explanation|summary|description|overview|details|"
            r"essay|paragraph|matter)\s+(?:on|about|for|of)|about|on)\b|"
            r"\bwrite\s+(?:a\s+|an\s+|my\s+)?project\s+(?:introduction|description|overview|summary)\b|"
            r"\b(?:search\s+(?:online|the\s+web|internet))\b",
            lower,
        )
    )


def _clean_topic_phrase(raw_topic: str) -> str:
    cleaned = _PRONOUN_TARGET_SUFFIX_RE.sub("", raw_topic).strip()
    cleaned = re.sub(
        r"\s+(?:from\s+(?:the\s+)?internet|online|on\s+the\s+web|"
        r"(?:in|into|on)\s+(?:my\s+|the\s+)?(?:notepad|notebook))\s*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    cleaned = re.sub(
        r"\s*(?:,|and|then)\s+(?:type|write|note|put)(?:\s+(?:it|that|all|this))?\s*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    return cleaned.strip("\"'., ")


def _parse_notepad_crud_fast_path(normalized: str, lower: str) -> FastPathMatch | None:
    """Recognize deterministic Read, Append/Update, and Delete/Clear Notepad commands."""
    if any(tok in normalized for tok in ("&&", "||", ";", "|", "`", "$(")):
        return None
    if not _NOTEPAD_REF_RE.search(lower):
        return None
    if re.search(r"\b(?:in|into|on|from)\s+(?:chrome|google\s+chrome|powershell|cmd)\b", lower):
        return None

    # Read Notepad content
    if re.fullmatch(
        r"(?:(?:read|show|display|view|get)\s+(?:all\s+)?(?:the\s+)?"
        r"(?:matter|text|content|notes?|what(?:'s|\s+is)\s+written)\s+"
        r"(?:in|inside|from|on)\s+(?:my\s+|the\s+)?(?:notepad|notebook)|"
        r"what(?:'s|\s+is)\s+(?:in|inside|written\s+in)\s+(?:my\s+|the\s+)?(?:notepad|notebook)|"
        r"(?:read|view)\s+(?:my\s+|the\s+)?(?:notepad|notebook)(?:\s+(?:matter|text|content))?)",
        lower,
    ):
        return FastPathMatch(
            intent="read_notepad",
            arguments={"app_name": "notepad", "open_app_first": True},
        )

    # Clear / Delete Notepad text
    if re.fullmatch(
        r"(?:(?:delete|clear|erase|remove|wipe)\s+(?:all\s+)?(?:the\s+)?"
        r"(?:matter|text|content|notes?|everything|all)\s+"
        r"(?:in|inside|from|on)\s+(?:my\s+|the\s+)?(?:notepad|notebook)|"
        r"(?:clear|empty|erase)\s+(?:my\s+|the\s+)?(?:notepad|notebook)"
        r"(?:\s+(?:matter|text|content))?|"
        r"(?:delete|remove|wipe)\s+(?:all\s+)?(?:my\s+|the\s+)?(?:notepad|notebook)"
        r"\s+(?:matter|text|content))",
        lower,
    ):
        return FastPathMatch(
            intent="clear_notepad",
            arguments={"app_name": "notepad", "open_app_first": True},
        )

    # Append / Update existing Notepad content
    append_match = re.match(
        r"^(?:append|add)\s+(?P<body>.+?)\s+(?:in|into|to|at\s+the\s+end\s+of)\s+"
        r"(?:my\s+|the\s+)?(?:notepad|notebook)(?:\s+(?:matter|note|content))?$",
        normalized,
        re.IGNORECASE,
    )
    if append_match:
        body = append_match.group("body").strip()
        body_lower = body.lower()
        items = _extract_note_items(body_lower)
        web_research = bool(
            re.search(r"\b(?:internet|online|from\s+(?:the\s+)?web|research)\b", body_lower)
        )
        args: dict[str, Any] = {"app_name": "notepad", "open_app_first": True}
        if web_research:
            args["web_research"] = True
        if items:
            args["items"] = ",".join(items)
            return FastPathMatch(intent="append_notepad", arguments=args)
        if _has_topic_generation_cue(body_lower):
            topic_m = _TOPIC_CUE_RE.match(body)
            topic = _clean_topic_phrase(topic_m.group("topic") if topic_m else body)
            if topic:
                args["items"] = "topic"
                args["topic"] = topic
                return FastPathMatch(intent="append_notepad", arguments=args)
        clean_lit = body.strip("\"'")
        if clean_lit:
            args["text"] = clean_lit
            return FastPathMatch(intent="append_notepad", arguments=args)

    return None


def _normalize_calc_words(raw_expr: str) -> str:
    text = " " + raw_expr.strip().lower() + " "
    replacements = (
        (" multiplied by ", " * "),
        (" divided by ", " / "),
        (" times ", " * "),
        (" into ", " * "),
        (" plus ", " + "),
        (" added to ", " + "),
        (" minus ", " - "),
        (" subtracted by ", " - "),
        (" x ", " * "),
    )
    for src, dst in replacements:
        text = text.replace(src, dst)
    return " ".join(text.split())


def _extract_desktop_save_target(text: str) -> tuple[str, str | None]:
    """Split optional '... and save it as file.txt on desktop' suffix cleanly."""
    save_m = re.match(
        r"^(?P<head>.+?)\s*,?\s*(?:and\s+)?save\s+(?:it\s+|the\s+(?:file|note)\s+)?as\s+"
        r"[\"']?(?P<fname>[A-Za-z0-9._-]+)[\"']?(?:\s+(?:on|in|to)\s+(?:my\s+)?"
        r"(?P<root>desktop|documents|downloads))?$",
        text,
        re.IGNORECASE,
    )
    if save_m:
        root = (save_m.group("root") or "Desktop").strip().capitalize()
        fname = save_m.group("fname").strip()
        if "." not in fname:
            fname = f"{fname}.txt"
        return save_m.group("head").strip().rstrip(","), f"{root}/{fname}"
    return text, None


def _parse_notepad_note_fast_path(normalized: str, lower: str) -> FastPathMatch | None:
    """Detect single-prompt self-intro, topic research, or live system/date/time Notepad notes."""
    if any(tok in normalized for tok in ("&&", "||", ";", "|", "`", "$(")):
        return None
    stripped_text, save_path = _extract_desktop_save_target(normalized)
    stripped_lower = stripped_text.lower()
    if not _NOTEPAD_REF_RE.search(stripped_lower) or not _NOTE_WRITE_VERB_RE.search(stripped_lower):
        return None
    # Skip non-Notepad input targets (e.g., Chrome rejections must still go through security check)
    if re.search(r"\b(?:in|into|on)\s+(?:chrome|google\s+chrome|powershell|cmd)\b", stripped_lower):
        return None

    items = _extract_note_items(stripped_lower)
    new_tab = bool(re.search(r"\b(?:new\s+tab|fresh\s+note|new\s+note)\b", stripped_lower))
    web_research = bool(
        re.search(r"\b(?:internet|online|from\s+(?:the\s+)?web|research)\b", stripped_lower)
    )

    if items:
        args: dict[str, Any] = {
            "items": ",".join(items),
            "app_name": "notepad",
            "open_app_first": True,
        }
        if new_tab:
            args["new_tab"] = True
        if web_research:
            args["web_research"] = True
        if save_path:
            args["save_path"] = save_path
        return FastPathMatch(intent="write_notepad_note", arguments=args)

    if _has_topic_generation_cue(stripped_lower):
        topic_match = _TOPIC_CUE_RE.match(stripped_text)
        if topic_match:
            topic = _clean_topic_phrase(topic_match.group("topic"))
            if topic and topic.lower() not in {"something", "text", "anything", "a topic"}:
                topic_args: dict[str, Any] = {
                    "items": "topic",
                    "topic": topic,
                    "app_name": "notepad",
                    "open_app_first": True,
                }
                if new_tab:
                    topic_args["new_tab"] = True
                if web_research:
                    topic_args["web_research"] = True
                if save_path:
                    topic_args["save_path"] = save_path
                return FastPathMatch(intent="write_notepad_note", arguments=topic_args)

    return None


_PRONOUN_TARGET_SUFFIX_RE = re.compile(
    r"\s+(?:in|into|on|inside)\s+(?:it|that|there|this)\s*$",
    re.IGNORECASE,
)
_TRAILING_ENTER_RE = re.compile(
    r"\s+(?:and\s+)?(?:press\s+)?enter(?:\s+it)?\s*$",
    re.IGNORECASE,
)


def _parse_browser_compound_fast_path(normalized: str) -> FastPathMatch | None:
    """Resolve single-prompt Chrome/browser navigation and search commands safely."""
    if any(tok in normalized for tok in ("&&", "||", ";", "|", "`", "$(")):
        return None
    compound = re.match(
        r"^(?:open|launch|start)\s+(?:the\s+)?(?:chrome|google\s+chrome|browser)"
        r"\s*(?:,|then|\band\b)\s*(?:then\s+)?(?P<second>.+)$",
        normalized,
        re.IGNORECASE,
    )
    if not compound:
        return None
    second = compound.group("second").strip()
    sec_lower = second.lower()

    # 1. Explicit website / URL navigation inside Chrome
    site_match = re.match(
        r"^(?:open|launch|visit|browse|go\s+to)\s+(?:the\s+)?"
        r"(?:website|site|webpage|url|page)?\s*(?P<target>.+)$",
        second,
        re.IGNORECASE,
    )
    if site_match:
        target = site_match.group("target").strip().strip("\"'")
        t_low = target.lower()
        if t_low in {"a website", "website", "a site", "site", "webpage", "a webpage"}:
            return FastPathMatch(
                intent="open_website",
                arguments={},
                confidence=0.5,
                clarification_prompt="Which website URL would you like me to open in Chrome?",
            )
        if (
            t_low in _KNOWN_SITE_URLS
            or _EXPLICIT_URL_RE.match(target)
            or _BARE_DOMAIN_RE.match(target)
        ):
            return FastPathMatch(
                intent="open_website",
                arguments={"url": _normalize_url_candidate(target), "preferred_browser": "chrome"},
            )

    # 1b. "search for youtube and click/open youtube (app)" -> open YouTube directly in Chrome
    if re.search(
        r"(?:search\s+(?:for\s+)?youtube\b.*\b(?:click|open|select|launch)\s+(?:the\s+)?"
        r"(?:first\s+)?youtube|(?:click|open)\s+(?:the\s+)?youtube\s+"
        r"(?:button|link|app|application)|search\s+(?:for\s+)?youtube\s*,?\s*(?:and\s+)?open\s+(?:the\s+)?(?:website|site|it))",
        sec_lower,
    ):
        return FastPathMatch(
            intent="open_website",
            arguments={"url": "https://www.youtube.com", "preferred_browser": "chrome"},
        )

    # 2. Search YouTube specifically: "open chrome and search youtube for lofi music"
    yt_search = re.match(
        r"^(?:search\s+youtube\s+for|search\s+for\s+(.+?)\s+on\s+youtube|"
        r"(?:type|write|enter)\s+(.+?)\s+(?:in|into|on)\s+(?:the\s+)?youtube\s+search(?:\s+bar)?)"
        r"(?:\s+for\s+)?(.*)$",
        second,
        re.IGNORECASE,
    )
    if yt_search:
        raw_q = (yt_search.group(1) or yt_search.group(2) or yt_search.group(3) or "").strip()
        raw_q = _TRAILING_ENTER_RE.sub("", raw_q).strip().strip("\"'")
        if raw_q:
            yt_url = f"https://www.youtube.com/results?search_query={quote_plus(raw_q)}"
            return FastPathMatch(
                intent="open_website",
                arguments={"url": yt_url, "preferred_browser": "chrome"},
            )

    # 3. Chrome search-bar / web-search instructions:
    #    "open chrome and type in the search bar youtube and enter it"
    #    "open chrome, search for python tutorials and show me the results"
    second_clean = re.sub(
        r"\s*(?:,?\s*and\s+)?show\s+(?:me\s+)?(?:the\s+)?results$",
        "",
        second,
        flags=re.IGNORECASE,
    ).strip()
    bar_after_match = re.match(
        r"^(?:type|write|enter)\s+(?:in|into|on)\s+(?:the\s+)?(?:chrome\s+|google\s+)?"
        r"search\s+bar\s*(?:for|:)?\s*(?P<q>.+)$",
        second_clean,
        re.IGNORECASE,
    )
    bar_before_match = re.match(
        r"^(?:type|write|enter)\s+(?P<q>.+?)\s+(?:in|into|on)\s+(?:the\s+)?"
        r"(?:chrome\s+|google\s+)?search\s+bar(?P<tail>.*)$",
        second_clean,
        re.IGNORECASE,
    )
    web_search_match = re.match(
        r"^(?:search\s+(?:the\s+)?web\s+for|web\s+search(?:\s+for)?|"
        r"search\s+(?:on\s+)?google(?:\s+for)?|google(?:\s+search)?(?:\s+for)?|"
        r"search(?:\s+for)?)\s+(?P<q>.+)$",
        second_clean,
        re.IGNORECASE,
    )
    if re.fullmatch(
        r"(?:(?:type|write|enter)\s+(?:in|into|on)\s+(?:the\s+)?search\s+bar|"
        r"search(?:\s+the\s+web)?)",
        sec_lower,
    ):
        return FastPathMatch(
            intent="web_search",
            arguments={},
            confidence=0.5,
            clarification_prompt="What would you like me to search for in Chrome?",
        )

    raw_query: str | None = None
    if bar_after_match:
        raw_query = bar_after_match.group("q")
    elif bar_before_match:
        raw_query = bar_before_match.group("q")
    elif web_search_match:
        raw_query = web_search_match.group("q")

    if raw_query is not None:
        cleaned_q = _TRAILING_ENTER_RE.sub("", raw_query).strip().strip("\"'")
        if cleaned_q:
            return FastPathMatch(
                intent="web_search",
                arguments={"query": cleaned_q, "preferred_browser": "chrome"},
            )

    return None


def _parse_phase6_fast_path(
    normalized: str,
    lower: str,
    *,
    allow_compound: bool = True,
    implicit_app: str | None = None,
) -> FastPathMatch | None:
    """Parse deterministic keyboard typing, key/hotkey, and bounded mouse-click commands."""
    # -1. Notepad CRUD (read/append/clear) and composed topic/system note writing
    if allow_compound:
        crud_match = _parse_notepad_crud_fast_path(normalized, lower)
        if crud_match is not None:
            return crud_match
        note_match = _parse_notepad_note_fast_path(normalized, lower)
        if note_match is not None:
            return note_match

    # -2. Calculator computation, Explorer folder, and Notepad literal + desktop save
    if allow_compound and not any(tok in normalized for tok in ("&&", "||", ";", "|", "`", "$(")):
        calc_match = re.match(
            r"^(?:(?:open|launch|start)\s+(?:the\s+)?(?:calculator|calc)\s*(?:,|then|\band\b)\s*)?"
            r"(?:calculate|compute)\s+(?P<expr>.+?)(?:\s+(?:in|using|on)\s+(?:the\s+)?(?:calculator|calc))?$",
            normalized,
            re.IGNORECASE,
        )
        if calc_match and (
            "calculator" in lower or "calc" in lower or re.search(r"\d", calc_match.group("expr"))
        ):
            expr_clean = _normalize_calc_words(calc_match.group("expr"))
            if (
                expr_clean
                and re.fullmatch(r"[0-9.+\-*/() ]+", expr_clean)
                and re.search(r"[+\-*/]", expr_clean)
            ):
                return FastPathMatch(
                    intent="calculate_in_calculator",
                    arguments={"expression": expr_clean},
                )

        explorer_folder_match = re.match(
            r"^(?:(?:open|launch|start)\s+(?:the\s+)?(?:file\s+)?explorer\s*(?:,|then|\band\b)\s*)?"
            r"(?:open\s+(?:my\s+)?|go\s+to\s+(?:my\s+)?)(?P<folder>downloads|desktop|documents|pictures)(?:\s+folder)?$",
            normalized,
            re.IGNORECASE,
        )
        if explorer_folder_match:
            folder_cap = explorer_folder_match.group("folder").strip().capitalize()
            return FastPathMatch(
                intent="open_app",
                arguments={"app_name": "explorer", "path": folder_cap},
            )

        # Notepad write + save on desktop: "open notepad and write X, save it as f.txt"
        base_cmd, save_path = _extract_desktop_save_target(normalized)
        if save_path:
            np_literal = re.match(
                r"^(?:open|launch|start)\s+(?:the\s+)?(?:notepad|notebook)\s*(?:,|then|\band\b)\s*(?:type|write)\s+(?P<body>.+)$",
                base_cmd,
                re.IGNORECASE,
            )
            if np_literal:
                raw_body = np_literal.group("body").strip().strip("\"'")
                if raw_body:
                    return FastPathMatch(
                        intent="type_text",
                        arguments={
                            "text": raw_body,
                            "app_name": "notepad",
                            "open_app_first": True,
                            "save_path": save_path,
                        },
                    )

    # 0. Single-prompt "<open/launch> <app> and <type/press/click ...>"
    if allow_compound and not any(tok in normalized for tok in ("&&", "||", ";", "|", "`", "$(")):
        compound_match = re.match(
            r"^(?:open|launch|start)\s+(?:the\s+)?(?P<app>notepad|notebook|chrome|"
            r"google\s+chrome|vscode|vs\s+code|visual\s+studio\s+code|calculator|calc|"
            r"explorer|file\s+explorer)\s*(?:,|then|\band\b)\s*(?:then\s+)?"
            r"(?P<second>(?:type|write|press|hit|send|click|left[- ]click|"
            r"right[- ]click|double[- ]click)\b.+)$",
            normalized,
            re.IGNORECASE,
        )
        if compound_match:
            raw_app = compound_match.group("app").strip().lower()
            canonical_app = _APP_ALIASES.get(raw_app, raw_app)
            second = compound_match.group("second").strip()
            clean_second = _PRONOUN_TARGET_SUFFIX_RE.sub("", second).strip()
            inner = _parse_phase6_fast_path(
                clean_second,
                clean_second.lower(),
                allow_compound=False,
                implicit_app=canonical_app,
            )
            if inner is not None:
                if inner.clarification_prompt:
                    return inner
                merged_args = dict(inner.arguments)
                merged_args.setdefault("app_name", canonical_app)
                merged_args["open_app_first"] = True
                return FastPathMatch(
                    intent=inner.intent,
                    arguments=merged_args,
                    confidence=inner.confidence,
                )

    # 1. Ambiguous / incomplete desktop input commands -> ask clarification
    if re.fullmatch(
        r"(?:type|write|enter)\s+(?:text|something)(?:\s+(?:in|into|on)\s+\S+)?",
        lower,
    ):
        return FastPathMatch(
            intent="type_text",
            arguments={},
            confidence=0.5,
            clarification_prompt=(
                "What text should I type, and into which approved app (such as Notepad)?"
            ),
        )

    if re.fullmatch(
        r"(?:press|send|use)\s+(?:a\s+)?(?:keyboard\s+)?(?:shortcut|hotkey)"
        r"(?:\s+(?:in|into|on)\s+\S+)?",
        lower,
    ):
        return FastPathMatch(
            intent="send_hotkey",
            arguments={},
            confidence=0.5,
            clarification_prompt=(
                "Which safe editing shortcut (for example, ctrl+s or ctrl+c) should I send?"
            ),
        )

    if re.fullmatch(r"(?:press|hit)\s+(?:a\s+)?key(?:\s+(?:in|into|on)\s+\S+)?", lower):
        return FastPathMatch(
            intent="press_key",
            arguments={},
            confidence=0.5,
            clarification_prompt=(
                "Which approved key (for example, enter, tab, or backspace) should I press?"
            ),
        )

    if re.fullmatch(
        r"(?:click|left[- ]click|right[- ]click|double[- ]click|click\s+(?:the\s+)?mouse)"
        r"(?:\s+(?:in|into|inside|on)\s+\S+)?",
        lower,
    ):
        return FastPathMatch(
            intent="click_mouse",
            arguments={},
            confidence=0.5,
            clarification_prompt=(
                "Please specify coordinates (x, y) and an approved app window, "
                "for example: 'click at 250, 250 in notepad'."
            ),
        )

    # 2. Controlled mouse click with coordinates: "click at 250, 250 in notepad"
    click_match = re.match(
        r"^(?:(left|right|double)[- ]click|click(?:\s+(left|right|double))?)\s+"
        r"(?:the\s+)?(?:mouse\s+)?(?:at\s+)?\(?(-?\d+)\s*[,\s]\s*(-?\d+)\)?"
        r"(?:\s+(?:in|into|inside|on)\s+(.+))?$",
        normalized,
        re.IGNORECASE,
    )
    if click_match:
        button = (click_match.group(1) or click_match.group(2) or "left").strip().lower()
        x_val = int(click_match.group(3))
        y_val = int(click_match.group(4))
        app_raw = (click_match.group(5) or implicit_app or "").strip().strip("\"'")
        if not app_raw:
            return FastPathMatch(
                intent="click_mouse",
                arguments={},
                confidence=0.5,
                clarification_prompt=(
                    f"Which approved app window (such as Notepad) should I click at "
                    f"({x_val}, {y_val})?"
                ),
            )
        return FastPathMatch(
            intent="click_mouse",
            arguments={
                "x": x_val,
                "y": y_val,
                "button": button,
                "app_name": app_raw,
            },
        )

    # 3. Allowlisted keyboard shortcuts (must precede single-key press matching)
    hotkey_kw_match = re.match(
        r"^(?:press|send)\s+(?:the\s+)?(?:shortcut|hotkey)\s+(.+?)"
        r"(?:\s+(?:in|into|on)\s+(.+))?$",
        normalized,
        re.IGNORECASE,
    )
    if hotkey_kw_match:
        combo = hotkey_kw_match.group(1).strip().strip("\"'")
        args_hk: dict[str, Any] = {"keys": combo}
        if hotkey_kw_match.group(2):
            args_hk["app_name"] = hotkey_kw_match.group(2).strip().strip("\"'")
        return FastPathMatch(intent="send_hotkey", arguments=args_hk)

    hotkey_combo_match = re.match(
        r"^(?:press|send)\s+((?:ctrl|control|alt|win|shift)\s*\+\s*[a-z0-9_+ ]+?)"
        r"(?:\s+(?:in|into|on)\s+(.+))?$",
        normalized,
        re.IGNORECASE,
    )
    if hotkey_combo_match:
        combo = hotkey_combo_match.group(1).strip().strip("\"'")
        args_combo: dict[str, Any] = {"keys": combo}
        if hotkey_combo_match.group(2):
            args_combo["app_name"] = hotkey_combo_match.group(2).strip().strip("\"'")
        return FastPathMatch(intent="send_hotkey", arguments=args_combo)

    # 4. Single key press: "press enter", "press tab twice in notepad"
    press_match = re.match(
        r"^(?:press|hit)\s+(?:the\s+)?([a-z0-9_]+)(?:\s+key)?"
        r"(?:\s+(\d+|once|twice)\s*(?:times?)?)?(?:\s+(?:in|into|on)\s+(.+))?$",
        normalized,
        re.IGNORECASE,
    )
    if press_match:
        key_name = press_match.group(1).strip()
        rep_raw = (press_match.group(2) or "").strip().lower()
        key_args: dict[str, Any] = {"key": key_name}
        if rep_raw == "once":
            key_args["repeat"] = 1
        elif rep_raw == "twice":
            key_args["repeat"] = 2
        elif rep_raw.isdigit():
            key_args["repeat"] = int(rep_raw)
        if press_match.group(3):
            key_args["app_name"] = press_match.group(3).strip().strip("\"'")
        return FastPathMatch(intent="press_key", arguments=key_args)

    # 5. Text typing into approved desktop window
    type_target_match = re.match(
        r"^(?:type|write)\s+(.+?)\s+(?:in|into|on)\s+(.+)$",
        normalized,
        re.IGNORECASE,
    )
    if type_target_match:
        raw_text = type_target_match.group(1).strip().strip("\"'")
        raw_app = type_target_match.group(2).strip().strip("\"'")
        is_write = lower.startswith("write ")
        if raw_text and raw_app and (not is_write or _INPUT_TARGET_RE.match(raw_app)):
            return FastPathMatch(
                intent="type_text",
                arguments={"text": raw_text, "app_name": raw_app},
            )

    bare_type_match = re.match(r"^type\s+(?!of\b)(.+)$", normalized, re.IGNORECASE)
    if bare_type_match:
        raw_text = bare_type_match.group(1).strip().strip("\"'")
        if raw_text:
            return FastPathMatch(intent="type_text", arguments={"text": raw_text})

    return None


def parse_fast_path(user_text: str) -> FastPathMatch | None:
    """Attempt deterministic command matching for common Stage 2–6 quick commands.

    Returns None for conversational messages or complex natural-language requests
    so the caller can route to the local LLM classifier or normal chat.
    """
    normalized = _normalize_command(user_text)
    if not normalized:
        return None
    lower = normalized.lower()

    phase5_match = _parse_phase5_fast_path(
        normalized,
        lower,
        is_question=_is_question_form(user_text),
    )
    if phase5_match is not None:
        return phase5_match

    browser_compound = _parse_browser_compound_fast_path(normalized)
    if browser_compound is not None:
        return browser_compound

    phase6_match = _parse_phase6_fast_path(normalized, lower)
    if phase6_match is not None:
        return phase6_match

    # 1. Website / URL opening & YouTube search (must run before generic open_app matching)
    yt_direct_match = re.match(
        r"^(?:open|launch|go\s+to)\s+(?:the\s+)?youtube(?:\s+(?:using|in|with)\s+(?:google\s+)?chrome)?\s*(?:and\s+)?search(?:\s+for)?\s+(?P<q>.+)$",
        normalized,
        re.IGNORECASE,
    )
    if yt_direct_match:
        q_yt = yt_direct_match.group("q").strip().strip("\"'")
        if q_yt:
            yt_url = f"https://www.youtube.com/results?search_query={quote_plus(q_yt)}"
            return FastPathMatch(
                intent="open_website",
                arguments={"url": yt_url, "preferred_browser": "chrome"},
            )

    yt_chrome_match = re.match(
        r"^(?:open|launch|visit|go\s+to)\s+(?:the\s+)?(?P<site>youtube|google|github|gmail|wikipedia|reddit)"
        r"\s+(?:using|in|with|on)\s+(?:google\s+)?chrome$",
        normalized,
        re.IGNORECASE,
    )
    if yt_chrome_match:
        site_key = yt_chrome_match.group("site").strip().lower()
        return FastPathMatch(
            intent="open_website",
            arguments={"url": _normalize_url_candidate(site_key), "preferred_browser": "chrome"},
        )

    website_match = re.match(
        r"^(?:open|launch|visit|browse|go\s+to)\s+(?:the\s+)?(?:website|site|webpage|url|page)?\s*(.+)$",
        normalized,
        re.IGNORECASE,
    )
    if website_match:
        candidate = website_match.group(1).strip()
        cand_lower = candidate.lower()
        if cand_lower in {"a website", "website", "a site", "site", "webpage", "a webpage"}:
            return FastPathMatch(
                intent="open_website",
                arguments={},
                confidence=0.5,
                clarification_prompt="Which website URL would you like me to open?",
            )
        if (
            cand_lower in _KNOWN_SITE_URLS
            or _EXPLICIT_URL_RE.match(candidate)
            or _BARE_DOMAIN_RE.match(candidate)
        ):
            return FastPathMatch(
                intent="open_website",
                arguments={"url": _normalize_url_candidate(candidate)},
            )

    # 1b. Read, summarize, or download from a webpage URL (Stage 5A + 5B)
    if re.fullmatch(r"summarize\s+(?:a\s+)?(?:website|webpage|page|site)", lower):
        return FastPathMatch(
            intent="summarize_webpage",
            arguments={},
            confidence=0.5,
            clarification_prompt="Which HTTPS webpage URL would you like me to summarize?",
        )

    summarize_match = re.match(
        r"^summarize\s+(?:the\s+)?(?:website|webpage|page|site|url)?\s*(.+)$",
        normalized,
        re.IGNORECASE,
    )
    if summarize_match:
        candidate = summarize_match.group(1).strip()
        if _EXPLICIT_URL_RE.match(candidate) or _BARE_DOMAIN_RE.match(candidate):
            return FastPathMatch(
                intent="summarize_webpage",
                arguments={"url": _normalize_url_candidate(candidate)},
            )

    if re.fullmatch(r"(?:read|fetch|extract)\s+(?:a\s+)?(?:webpage|page|website|site)", lower):
        return FastPathMatch(
            intent="read_webpage",
            arguments={},
            confidence=0.5,
            clarification_prompt="Which HTTPS webpage URL would you like me to read?",
        )

    read_web_match = re.match(
        r"^(?:read|fetch|extract)\s+(?:the\s+)?(?:webpage|page|website|site|url)?\s*(.+)$",
        normalized,
        re.IGNORECASE,
    )
    if read_web_match:
        candidate = read_web_match.group(1).strip()
        if _EXPLICIT_URL_RE.match(candidate) or (
            lower.startswith(("read webpage ", "read page ", "fetch ", "extract "))
            and _BARE_DOMAIN_RE.match(candidate)
        ):
            return FastPathMatch(
                intent="read_webpage",
                arguments={"url": _normalize_url_candidate(candidate)},
            )

    if re.fullmatch(r"download(?:\s+(?:a\s+)?(?:text\s+)?file)?", lower):
        return FastPathMatch(
            intent="download_file",
            arguments={},
            confidence=0.5,
            clarification_prompt="Which HTTPS URL would you like me to download?",
        )

    download_match = re.match(
        r"^download\s+(?:the\s+)?(?:file\s+)?(?:from\s+)?(\S+)"
        r"(?:\s+as\s+([^\s]+))?(?:\s+(?:to|into)\s+(.+))?$",
        normalized,
        re.IGNORECASE,
    )
    if download_match:
        raw_url = download_match.group(1).strip()
        if _EXPLICIT_URL_RE.match(raw_url) or _BARE_DOMAIN_RE.match(raw_url):
            dl_args: dict[str, Any] = {"url": _normalize_url_candidate(raw_url)}
            if download_match.group(2):
                dl_args["filename"] = download_match.group(2).strip().strip("\"'")
            if download_match.group(3):
                dl_args["directory"] = download_match.group(3).strip().strip("\"'")
            return FastPathMatch(intent="download_file", arguments=dl_args)

    # 2. File search commands
    if re.fullmatch(
        r"(?:search\s+(?:for\s+)?(?:a\s+)?files?|find\s+(?:a\s+)?file|locate\s+(?:a\s+)?file)",
        lower,
    ):
        return FastPathMatch(
            intent="search_files",
            arguments={},
            confidence=0.5,
            clarification_prompt="What file name or keyword should I search for?",
        )

    file_search_match = re.match(
        r"^(?:search\s+files?\s+for|search\s+for\s+(?:a\s+)?file(?:\s+(?:named|called))?|find\s+(?:my\s+|a\s+)?files?(?:\s+(?:named|called))?|locate\s+(?:a\s+)?file(?:\s+(?:named|called))?)\s+(.+)$",
        normalized,
        re.IGNORECASE,
    )
    if file_search_match:
        query = file_search_match.group(1).strip().strip("\"'")
        if query:
            return FastPathMatch(intent="search_files", arguments={"query": query})

    # 2b. List files/folders, document reading, file metadata, and folder creation (Stage 4)
    if re.fullmatch(
        r"(?:list|show)\s+(?:all\s+)?(?:files|folders|files\s+and\s+folders)",
        lower,
    ):
        return FastPathMatch(intent="list_directory", arguments={})

    list_dir_match = re.match(
        r"^(?:list|show)\s+(?:all\s+)?(?:files|folders|files\s+and\s+folders)\s+"
        r"(?:in|inside|under|from)\s+(?:my\s+)?(.+)$",
        normalized,
        re.IGNORECASE,
    )
    if list_dir_match:
        target_dir = list_dir_match.group(1).strip().strip("\"'")
        if target_dir:
            return FastPathMatch(intent="list_directory", arguments={"directory": target_dir})

    info_match = re.match(
        r"^(?:(?:get|check|show)\s+)?(?:file\s+(?:info|details|metadata|size)|"
        r"size\s+and\s+date\s+of|modification\s+date\s+of)\s+(?:of\s+|for\s+)?(.+)$",
        normalized,
        re.IGNORECASE,
    )
    if info_match:
        target_path = info_match.group(1).strip().strip("\"'")
        if target_path:
            return FastPathMatch(intent="get_file_info", arguments={"path": target_path})

    if re.fullmatch(
        r"summarize\s+(?:a\s+|the\s+)?(?:local\s+)?(?:text\s+)?(?:document|file)",
        lower,
    ):
        return FastPathMatch(
            intent="summarize_document",
            arguments={},
            confidence=0.5,
            clarification_prompt=(
                "Which approved document (.txt, .md, .csv, or .json) would you like summarized?"
            ),
        )

    sum_doc_match = re.match(
        r"^summarize\s+(?:the\s+)?(?:(?:document|file|text\s+file)\s+)?(?P<path>.+?)"
        r"(?:\s+(?:focusing\s+on|about|for)\s+(?P<focus>.+))?$",
        normalized,
        re.IGNORECASE,
    )
    if (
        sum_doc_match
        and not lower.startswith("summarize this ")
        and not lower.startswith("summarize the topic")
    ):
        doc_candidate = sum_doc_match.group("path").strip().strip("\"'")
        has_explicit_doc_kw = lower.startswith(
            (
                "summarize document ",
                "summarize the document ",
                "summarize file ",
                "summarize the file ",
            )
        )
        looks_like_doc_file = (
            "/" in doc_candidate
            or "\\" in doc_candidate
            or doc_candidate.lower().endswith((".txt", ".md", ".csv", ".json"))
        )
        if doc_candidate and (has_explicit_doc_kw or looks_like_doc_file):
            args: dict[str, Any] = {"path": doc_candidate}
            if sum_doc_match.group("focus"):
                args["focus"] = sum_doc_match.group("focus").strip().strip("\"'")
            return FastPathMatch(intent="summarize_document", arguments=args)

    if re.fullmatch(
        r"read\s+(?:a\s+)?(?:text\s+)?(?:document|file)",
        lower,
    ):
        return FastPathMatch(
            intent="read_document",
            arguments={},
            confidence=0.5,
            clarification_prompt="Which approved document path would you like me to read?",
        )

    read_doc_match = re.match(
        r"^(?:read\s+(?:the\s+)?(?:document|file|text\s+file)|read)\s+(.+)$",
        normalized,
        re.IGNORECASE,
    )
    if read_doc_match:
        doc_path = read_doc_match.group(1).strip().strip("\"'")
        # For bare "read <something>", only match if an explicit document path or separator appears.
        is_explicit_keyword = lower.startswith(("read document ", "read file ", "read the "))
        if doc_path and (
            is_explicit_keyword or "/" in doc_path or "\\" in doc_path or "." in Path(doc_path).name
        ):
            return FastPathMatch(intent="read_document", arguments={"path": doc_path})

    if re.fullmatch(r"(?:create|make)\s+(?:a\s+)?(?:new\s+)?folder", lower):
        return FastPathMatch(
            intent="create_folder",
            arguments={},
            confidence=0.5,
            clarification_prompt="What folder name and approved location should I create?",
        )

    if re.fullmatch(r"rename\s+(?:a\s+)?file", lower):
        return FastPathMatch(
            intent="rename_file",
            arguments={},
            confidence=0.5,
            clarification_prompt="Which file path should I rename, and what is the new filename?",
        )

    if re.fullmatch(
        r"(?:export|save)\s+(?:this\s+|current\s+|the\s+)?(?:chat|conversation)"
        r"(?:\s+(?:history|transcript))?(?:\s+as\s+(?:markdown|md|text|txt))?",
        lower,
    ):
        return FastPathMatch(
            intent="export_chat",
            arguments={},
            confidence=0.5,
            clarification_prompt=(
                "Where should I save the exported chat (.md or .txt inside an approved folder)?"
            ),
        )

    export_match = re.match(
        r"^(?:export|save)\s+(?:(?:this|current|the)\s+)?(?:chat|conversation)"
        r"(?:\s+#?(?P<conv_id>\d+))?"
        r"(?:\s+(?:history|transcript))?"
        r"(?:\s+as\s+(?P<fmt>markdown|md|plain\s+text|text|txt))?"
        r"\s+(?:to|at|into|as)\s+(?P<path>.+)$",
        normalized,
        re.IGNORECASE,
    )
    if export_match:
        raw_dest = export_match.group("path").strip().strip("\"'")
        if raw_dest:
            exp_args: dict[str, Any] = {"path": raw_dest}
            if export_match.group("conv_id"):
                exp_args["conversation_id"] = int(export_match.group("conv_id"))
            if export_match.group("fmt"):
                fmt_raw = export_match.group("fmt").strip().lower()
                exp_args["format"] = "md" if fmt_raw in {"md", "markdown"} else "txt"
            return FastPathMatch(intent="export_chat", arguments=exp_args)

    named_folder_match = re.match(
        r"^(?:create|make)\s+(?:a\s+)?(?:new\s+)?folder\s+(?:named|called)\s+[\"']?(.+?)[\"']?"
        r"\s+(?:on|in)\s+(?:my\s+)?(desktop|documents|downloads|pictures)$",
        normalized,
        re.IGNORECASE,
    )
    if named_folder_match:
        folder_name = named_folder_match.group(1).strip()
        root_name = named_folder_match.group(2).strip().capitalize()
        if folder_name:
            return FastPathMatch(
                intent="create_folder",
                arguments={"path": f"{root_name}/{folder_name}"},
            )

    folder_match = re.match(
        r"^(?:create|make)\s+(?:a\s+)?(?:new\s+)?folder\s+(?:at\s+|in\s+)?(.+)$",
        normalized,
        re.IGNORECASE,
    )
    if folder_match:
        folder_path = folder_match.group(1).strip().strip("\"'")
        fp_lower = folder_path.lower()
        looks_like_path = (
            "/" in folder_path
            or "\\" in folder_path
            or ":" in folder_path
            or folder_path.startswith("~")
            or fp_lower.startswith(("desktop", "documents", "downloads", "pictures"))
        )
        if folder_path and looks_like_path:
            return FastPathMatch(intent="create_folder", arguments={"path": folder_path})

    # 3. Web search commands
    if re.fullmatch(r"(?:search\s+(?:the\s+)?web|web\s+search|search\s+online)", lower):
        return FastPathMatch(
            intent="web_search",
            arguments={},
            confidence=0.5,
            clarification_prompt="What would you like me to search the web for?",
        )

    web_search_match = re.match(
        r"^(?:search\s+(?:the\s+)?web\s+for|web\s+search(?:\s+for)?|search\s+google\s+for|google\s+search(?:\s+for)?|google|search\s+online\s+for|search\s+for)\s+(.+)$",
        normalized,
        re.IGNORECASE,
    )
    if web_search_match:
        query = web_search_match.group(1).strip().strip("\"'")
        if query:
            return FastPathMatch(intent="web_search", arguments={"query": query})

    # 4. System status checks: RAM, CPU, battery, disk, Wi-Fi
    if re.fullmatch(
        r"(?:(?:check|show|get|tell\s+me)\s+(?:my\s+)?)?(?:ram|memory)(?:\s+usage|\s+status)?|(?:what(?:'s|\s+is)|how\s+much)\s+(?:my\s+)?(?:ram|memory)(?:\s+usage|\s+am\s+i\s+using)?",
        lower,
    ):
        return FastPathMatch(intent="get_system_stats", arguments={"metric": "ram"})

    if re.fullmatch(
        r"(?:(?:check|show|get|tell\s+me)\s+(?:my\s+)?)?(?:cpu|processor)(?:\s+usage|\s+status)?|(?:what(?:'s|\s+is)|how\s+much)\s+(?:my\s+)?(?:cpu|processor)(?:\s+usage|\s+am\s+i\s+using)?",
        lower,
    ):
        return FastPathMatch(intent="get_system_stats", arguments={"metric": "cpu"})

    if re.fullmatch(
        r"(?:(?:check|show|get|tell\s+me)\s+(?:my\s+)?)?(?:system\s+stats|system\s+usage|cpu\s+and\s+ram(?:\s+usage)?|ram\s+and\s+cpu(?:\s+usage)?)",
        lower,
    ):
        return FastPathMatch(intent="get_system_stats", arguments={"metric": "all"})

    if re.fullmatch(
        r"(?:(?:check|show|get|tell\s+me)\s+(?:my\s+)?)?battery(?:\s+status|\s+level|\s+percentage)?|(?:what(?:'s|\s+is)|how\s+much)\s+(?:my\s+)?battery(?:\s+status|\s+level|\s+left|\s+is\s+left)?",
        lower,
    ):
        return FastPathMatch(intent="get_battery_status", arguments={})

    disk_match = re.fullmatch(
        r"(?:(?:check|show|get|tell\s+me)\s+(?:my\s+)?)?(?:(?:([a-z]):?\s+drive)\s+)?(?:free\s+)?(?:disk\s+space|disk\s+usage|storage\s+space|storage)(?:\s+on\s+([a-z]):?)?|(?:how\s+much|what(?:'s|\s+is))\s+(?:free\s+)?(?:disk\s+space|storage)(?:\s+(?:do\s+i\s+have|is\s+left))?(?:\s+on\s+([a-z]):?)?",
        lower,
    )
    if disk_match:
        drive_letter = next((grp for grp in disk_match.groups() if grp), None)
        args = {"drive": f"{drive_letter.upper()}:"} if drive_letter else {}
        return FastPathMatch(intent="get_disk_space", arguments=args)

    if re.fullmatch(
        r"(?:(?:check|show|get|tell\s+me)\s+(?:my\s+)?)?wi-?fi(?:\s+status|\s+connection|\s+signal(?:\s+strength)?)?|"
        r"(?:am\s+i\s+connected\s+to\s+wi-?fi|is\s+(?:my\s+)?wi-?fi\s+connected|"
        r"what\s+is\s+(?:my\s+)?wi-?fi\s+signal(?:\s+strength)?|check\s+(?:the\s+)?wi-?fi\s+signal)",
        lower,
    ):
        return FastPathMatch(intent="get_wifi_status", arguments={})

    if re.fullmatch(
        r"(?:(?:check|show|get|tell\s+me)\s+(?:whether\s+(?:my\s+)?)?)?(?:internet(?:\s+connection|\s+status|\s+is\s+working)?)|"
        r"(?:am\s+i\s+(?:connected\s+to\s+(?:the\s+)?internet|online)|"
        r"is\s+(?:my\s+)?internet\s+(?:working|connected|on|up)|"
        r"tell\s+me\s+(?:whether|if)\s+(?:my\s+)?internet\s+is\s+working)",
        lower,
    ):
        return FastPathMatch(intent="get_internet_status", arguments={})

    if re.fullmatch(
        r"(?:what\s+is\s+(?:my\s+)?(?:operating\s+system|os|windows\s+version)|"
        r"(?:check|show|get)\s+(?:my\s+)?(?:operating\s+system|os(?:\s+info|\s+version)?))",
        lower,
    ):
        return FastPathMatch(intent="get_os_info", arguments={})

    if re.fullmatch(
        r"(?:(?:list|show|discover|find)\s+(?:all\s+)?(?:installed\s+|available\s+)?(?:apps|applications|programs)|"
        r"what\s+(?:apps|applications|programs)\s+are\s+installed(?:\s+on\s+my\s+pc)?)",
        lower,
    ):
        return FastPathMatch(intent="discover_apps", arguments={})

    if re.fullmatch(
        r"(?:which|what)\s+(?:apps|applications|programs)\s+are\s+(?:currently\s+)?running|"
        r"(?:list|show)\s+(?:currently\s+)?running\s+(?:apps|applications|windows)",
        lower,
    ):
        return FastPathMatch(intent="list_running_apps", arguments={})

    close_app_match = re.match(
        r"^(?:close|exit|quit)\s+(?:the\s+|my\s+)?(?P<app>.+)$",
        normalized,
        re.IGNORECASE,
    )
    if close_app_match:
        close_target = close_app_match.group("app").strip().strip("\"'")
        if close_target and not any(
            w in close_target.lower() for w in ("nexa", "companion", "popup", "window", "tab")
        ):
            canonical_close = _APP_ALIASES.get(close_target.lower(), close_target)
            return FastPathMatch(intent="close_app", arguments={"app_name": canonical_close})

    # 4b. Level 2 system control commands (all still require Level 2 confirmation)
    if re.fullmatch(
        r"(?:(?:take|capture|grab)\s+(?:a\s+|the\s+)?)?(?:desktop\s+|screen\s+)?screenshot",
        lower,
    ):
        return FastPathMatch(intent="take_screenshot", arguments={})

    vol_match = re.fullmatch(
        r"(?:(?:set|change|adjust|turn)\s+(?:the\s+|my\s+)?(?:system\s+|master\s+)?volume"
        r"(?:\s+level)?\s+(?:to\s+)?|volume\s+(?:to\s+)?)(-?\d+)%?",
        lower,
    )
    if vol_match:
        return FastPathMatch(intent="set_volume", arguments={"level": int(vol_match.group(1))})

    if re.fullmatch(
        r"lock\s+(?:my\s+|the\s+)?(?:computer|pc|laptop|workstation|screen)",
        lower,
    ):
        return FastPathMatch(intent="lock_computer", arguments={})

    # 5. Open approved desktop applications
    if re.fullmatch(
        r"(?:open|launch|start)\s+(?:the\s+)?(?:chrome|google\s+chrome)"
        r"(?:\s+(?:only|cleanly|with\s*out\s+(?:opening\s+)?any\s+tabs?))?",
        lower,
    ):
        return FastPathMatch(intent="open_app", arguments={"app_name": "chrome"})

    app_match = re.match(
        r"^(?P<verb>open|launch|start|run|i\s+need)\s+(?:the\s+|my\s+)?(?P<target>.+)$",
        normalized,
        re.IGNORECASE,
    )
    if app_match:
        verb = app_match.group("verb").strip().lower()
        raw_target = app_match.group("target").strip()
        raw_lower = raw_target.lower()
        canonical_app = _APP_ALIASES.get(raw_lower)
        if canonical_app is not None:
            return FastPathMatch(intent="open_app", arguments={"app_name": canonical_app})
        has_shell_tokens = any(
            tok in raw_target for tok in ("&&", "||", ";", "|", "`", "$(", ".exe")
        )
        if verb == "run" and not has_shell_tokens:
            return None
        looks_ambiguous_or_chat = bool(
            re.match(
                r"^(?:teaching|learning|explaining|helping|writing|coding|"
                r"that\b|this\b|something\b|anything\b|it\b|them\b|those\b)",
                raw_lower,
            )
            or "_" in raw_target
        )
        looks_like_file_or_url = bool(
            "/" in raw_target
            or "\\" in raw_target
            or "://" in raw_target
            or ("." in Path(raw_target).name and not raw_lower.endswith(".exe"))
        )
        if has_shell_tokens or (
            not looks_ambiguous_or_chat
            and not looks_like_file_or_url
            and len(raw_target.split()) <= 5
        ):
            return FastPathMatch(intent="open_app", arguments={"app_name": raw_target})

    return None
