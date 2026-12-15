"""Safe HTML text extractor stripping scripts, styles, comments, and hidden nodes."""

from __future__ import annotations

import re
from dataclasses import dataclass
from html.parser import HTMLParser

_SKIP_CONTENT_TAGS = frozenset(
    {"script", "style", "noscript", "template", "svg", "iframe", "object", "embed"}
)
_VOID_TAGS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)
_BLOCK_TAGS = frozenset(
    {
        "p",
        "div",
        "section",
        "article",
        "header",
        "footer",
        "main",
        "aside",
        "li",
        "tr",
        "blockquote",
        "pre",
        "br",
        "hr",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
    }
)
_HEADING_TAGS = frozenset({"h1", "h2", "h3"})
_HIDDEN_STYLE_RE = re.compile(
    r"(?:display\s*:\s*none|visibility\s*:\s*hidden|"
    r"(?:^|;)\s*opacity\s*:\s*0(?:\.0+)?\s*(?:;|$)|"
    r"font-size\s*:\s*0(?:px|em|rem|%)?\s*(?:;|$))",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ExtractedWebpage:
    """Structured visible text extracted from an untrusted HTML document."""

    url: str
    title: str
    headings: tuple[str, ...]
    text: str
    truncated: bool


def _is_hidden_attrs(attrs: list[tuple[str, str | None]]) -> bool:
    """Return True if HTML attributes mark an element as hidden from users."""
    for key, val in attrs:
        attr_name = key.lower()
        if attr_name == "hidden":
            return True
        if attr_name == "aria-hidden" and (val or "").strip().lower() == "true":
            return True
        if attr_name == "style" and val and _HIDDEN_STYLE_RE.search(val):
            return True
    return False


class _VisibleTextParser(HTMLParser):
    """Streaming HTMLParser keeping visible content and dropping executable/hidden blocks."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_stack: list[str] = []
        self._in_title = False
        self._in_head = False
        self._active_heading: str | None = None
        self._title_parts: list[str] = []
        self._heading_buf: list[str] = []
        self._headings: list[str] = []
        self._text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        if tag_l == "head":
            self._in_head = True
        if tag_l == "title" and not self._skip_stack:
            self._in_title = True

        if tag_l in _VOID_TAGS:
            if tag_l in {"br", "hr"} and not self._is_skipping():
                self._text_parts.append("\n")
            return

        if self._skip_stack:
            self._skip_stack.append(tag_l)
            return

        if tag_l in _SKIP_CONTENT_TAGS or _is_hidden_attrs(attrs):
            self._skip_stack.append(tag_l)
            return

        if tag_l in _HEADING_TAGS:
            self._active_heading = tag_l
            self._heading_buf.clear()

        if tag_l in _BLOCK_TAGS:
            self._text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l in _VOID_TAGS:
            return

        if self._skip_stack:
            if self._skip_stack[-1] == tag_l:
                self._skip_stack.pop()
            elif tag_l in self._skip_stack:
                while self._skip_stack:
                    popped = self._skip_stack.pop()
                    if popped == tag_l:
                        break
            return

        if tag_l == "head":
            self._in_head = False
        elif tag_l == "title":
            self._in_title = False
        elif tag_l == self._active_heading:
            heading_text = " ".join("".join(self._heading_buf).split())
            if heading_text and len(self._headings) < 20:
                self._headings.append(heading_text)
            self._heading_buf.clear()
            self._active_heading = None

        if tag_l in _BLOCK_TAGS:
            self._text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_stack or not data:
            return
        if self._in_title:
            self._title_parts.append(data)
            return
        if self._in_head:
            return
        if self._active_heading is not None:
            self._heading_buf.append(data)
        self._text_parts.append(data)

    def handle_comment(self, _data: str) -> None:
        """Discard HTML comments so hidden injection text is never extracted."""

    def _is_skipping(self) -> bool:
        return bool(self._skip_stack) or self._in_head

    def finalize(self, url: str, max_chars: int) -> ExtractedWebpage:
        """Normalize extracted title, headings, and bounded visible text."""
        title = " ".join("".join(self._title_parts).split())
        raw_text = "".join(self._text_parts)
        lines = [" ".join(line.split()) for line in raw_text.splitlines()]
        clean_text = "\n".join(line for line in lines if line)

        truncated = len(clean_text) > max_chars
        if truncated:
            clean_text = clean_text[:max_chars].rstrip() + "\n... [truncated]"

        return ExtractedWebpage(
            url=url,
            title=title,
            headings=tuple(self._headings),
            text=clean_text,
            truncated=truncated,
        )


def extract_visible_webpage(
    html_text: str,
    *,
    url: str,
    max_chars: int = 5000,
) -> ExtractedWebpage:
    """Parse HTML into clean, bounded visible webpage fields."""
    parser = _VisibleTextParser()
    parser.feed(html_text)
    parser.close()
    return parser.finalize(url=url, max_chars=max(200, int(max_chars)))
